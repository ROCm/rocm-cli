// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Chat model providers: the request and response types, the `ProviderAdapter`
//! dispatch to `LocalProvider` and `RemoteProvider`, and the remote HTTP transport.
//!
//! All three chat entry points — `provider_chat`, `provider_stream_chat_with_callback`
//! and `provider_stream_chat_to_service_with_callback` — pass their error through
//! `explain_chat_error`, which applies `rocm_dash_core::chat_error`'s
//! plain-language rewrite of a context-overflow refusal.

mod local_http;
mod tool_schema;
mod wire;

#[cfg(test)]
use self::local_http::LOCAL_STREAM_TRUNCATED;
use self::local_http::{post_json_to_local_endpoint, stream_json_from_local_endpoint};
use self::wire::{
    AnthropicSseEmitter, OpenAiSseEmitter, anthropic_chat_request_body,
    anthropic_stream_chat_request_body, openai_chat_request_body, openai_local_chat_request_body,
    openai_local_stream_chat_request_body, openai_stream_chat_request_body,
    parse_anthropic_chat_message, parse_openai_chat_message,
};
use anyhow::{Context, Result, bail};
use rocm_core::{
    AppPaths, AuditEventRecord, EndpointReadiness, EndpointReadinessOutcome, ManagedServiceRecord,
    RocmCliConfig, append_audit_event, managed_service_endpoint_readiness, unix_time_millis,
};
use std::fs;
use std::io::Read;
use std::time::Duration;

pub(crate) const ROCM_TOOL_SCHEMA_ID: &str = "rocm-tools-v0";
pub(crate) const BUILTIN_ASSISTANT_MODEL_ALIAS: &str = "qwen";
pub(crate) const LEMONADE_ASSISTANT_MODEL_ID: &str = "Qwen3-4B-Instruct-2507-GGUF";
pub(crate) const BUILTIN_ASSISTANT_MODEL_ID: &str = LEMONADE_ASSISTANT_MODEL_ID;
const LOCAL_PROVIDER_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const LOCAL_SERVICE_READY_TIMEOUT: Duration = Duration::from_secs(2);
const REMOTE_PROVIDER_HTTP_TIMEOUT: Duration = Duration::from_mins(1);

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ProviderStatus {
    pub provider: String,
    pub auth_status: String,
    pub models: Vec<String>,
    pub tool_call_schema: String,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub rocm_tools: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ChatToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ChatResponse {
    pub provider: String,
    pub model: String,
    pub content: String,
    pub tool_calls: Vec<ChatToolCall>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ChatStreamSummary {
    pub provider: String,
    pub model: String,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ProviderStreamEvent {
    pub content: String,
    pub done: bool,
}

pub(crate) trait ProviderAdapter {
    fn status(&self) -> Result<ProviderStatus>;
    fn chat(&self, request: &ChatRequest) -> Result<ChatResponse>;
    fn stream_chat_with_callback(
        &self,
        request: &ChatRequest,
        on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<()>,
    ) -> Result<ChatStreamSummary>;

    #[allow(dead_code)]
    fn stream_chat(&self, request: &ChatRequest) -> Result<Vec<ProviderStreamEvent>> {
        let mut events = Vec::new();
        self.stream_chat_with_callback(request, &mut |event| {
            events.push(event);
            Ok(())
        })?;
        Ok(events)
    }

    #[allow(dead_code)]
    fn models(&self) -> Result<Vec<String>> {
        Ok(self.status()?.models)
    }

    #[allow(dead_code)]
    fn tool_call_schema(&self) -> Result<String> {
        Ok(self.status()?.tool_call_schema)
    }

    #[allow(dead_code)]
    fn auth_status(&self) -> Result<String> {
        Ok(self.status()?.auth_status)
    }
}

struct LocalProvider<'a> {
    paths: &'a AppPaths,
}

struct RemoteProvider {
    provider: &'static str,
    credential_env: &'static str,
    model_env: &'static str,
    endpoint_env: &'static str,
    default_endpoint: &'static str,
}

pub(crate) fn provider_status(paths: &AppPaths, provider: &str) -> Result<ProviderStatus> {
    if remote_provider(provider) && !provider_prompt_enabled(paths, provider)? {
        return Ok(ProviderStatus {
            provider: provider.to_owned(),
            auth_status: format!(
                "disabled: run `rocm config enable-provider {provider}` before sending prompts"
            ),
            models: remote_provider_models(provider),
            tool_call_schema: ROCM_TOOL_SCHEMA_ID.to_owned(),
        });
    }
    let status = provider_adapter(paths, provider)?.status()?;
    Ok(status)
}

pub(crate) fn provider_key_status_text(provider: &str) -> Result<String> {
    let (provider, env_name) = match provider {
        "local" => return Ok("not needed".to_owned()),
        "openai" => ("openai", "OPENAI_API_KEY"),
        "anthropic" => ("anthropic", "ANTHROPIC_API_KEY"),
        other => bail!("unsupported provider: {other}"),
    };
    let status = crate::provider_keys::provider_key_status(provider, env_name);
    Ok(crate::provider_keys::provider_key_status_label(&status))
}

pub(crate) fn provider_chat(
    paths: &AppPaths,
    provider: &str,
    request: &ChatRequest,
) -> Result<ChatResponse> {
    ensure_provider_prompt_enabled(paths, provider)?;
    // No `.context(...)` between the adapter and this: `explain_chat_error`
    // reads `Display`, which is anyhow's outermost message only, so a wrap
    // added here would silently stop the overflow rewrite firing without
    // failing anything. See `explain_chat_error`'s own note on the tradeoff.
    let response = provider_adapter(paths, provider)?
        .chat(request)
        .map_err(explain_chat_error)?;
    append_provider_audit_event(
        paths,
        provider,
        "chat",
        format!(
            "provider chat completed model={} messages={}",
            response.model,
            request.messages.len()
        ),
    )?;
    Ok(response)
}

#[allow(dead_code)]
pub(crate) fn provider_stream_chat(
    paths: &AppPaths,
    provider: &str,
    request: &ChatRequest,
) -> Result<Vec<ProviderStreamEvent>> {
    let mut events = Vec::new();
    provider_stream_chat_with_callback(paths, provider, request, &mut |event| {
        events.push(event);
        Ok(())
    })?;
    Ok(events)
}

pub(crate) fn provider_stream_chat_with_callback(
    paths: &AppPaths,
    provider: &str,
    request: &ChatRequest,
    on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<()>,
) -> Result<()> {
    ensure_provider_prompt_enabled(paths, provider)?;
    // No `.context(...)` between the adapter and this, for the reason given
    // at the buffered funnel above: the rewrite reads only anyhow's outermost
    // message, so a wrap here would disable it silently.
    let summary = provider_adapter(paths, provider)?
        .stream_chat_with_callback(request, on_event)
        .map_err(explain_chat_error)?;
    append_provider_audit_event(
        paths,
        provider,
        "stream_chat",
        format!(
            "provider stream chat completed model={} messages={}",
            summary.model,
            request.messages.len()
        ),
    )
}

/// Stream a chat request against one specific local service, identified by its
/// own `service_id`/`endpoint_url`, instead of `provider_stream_chat_with_callback`'s
/// `select_local_chat_service` re-lookup by model name.
///
/// `rocm serve`'s post-launch smoke test is the reason this exists: a
/// model-name lookup can resolve to a different, older ready service than the
/// one just launched (an engine's own model can stay listed as ready for a
/// moment after that engine's process has died), which would smoke-test the
/// wrong server and report a false pass on a dead launch. Calling the service
/// the launch itself reported makes that impossible: there is no second
/// candidate to fall back to, so a dead endpoint fails the request instead of
/// silently finding a substitute.
///
/// Otherwise identical to `LocalProvider::stream_chat_with_callback`: same
/// low-level transport (`stream_json_from_local_endpoint`), same endpoint-key
/// lookup, same error rewrite and audit trail as the dispatcher above. `model`
/// comes from `request.model` rather than a freshly looked-up
/// `ManagedServiceRecord::served_model_name`, since the caller already knows
/// which service it means and so already knows the name it serves. That is a
/// caller-trusted invariant rather than one this function checks: nothing
/// here verifies that `request.model` actually names what `service_id`/
/// `endpoint_url` serves, so a caller that passes a mismatched trio sends the
/// wrong `model` field to the right endpoint without this function noticing.
pub(crate) fn provider_stream_chat_to_service_with_callback(
    paths: &AppPaths,
    service_id: &str,
    endpoint_url: &str,
    request: &ChatRequest,
    on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<()>,
) -> Result<()> {
    let model = request
        .model
        .as_deref()
        .context("chat request requires a model to stream against a specific local service")?;
    let body = openai_local_stream_chat_request_body(model, request);
    let endpoint_api_key = crate::endpoint_keys::endpoint_api_key(paths, service_id);
    // No `.context(...)` between the transport and `map_err(explain_chat_error)`
    // below, for the same reason the dispatcher above avoids one: the rewrite
    // reads only anyhow's outermost message, so a wrap here would disable it
    // silently.
    stream_json_from_local_endpoint(
        endpoint_url,
        "/v1/chat/completions",
        &body,
        endpoint_api_key.as_deref(),
        LOCAL_PROVIDER_HTTP_TIMEOUT,
        on_event,
    )
    .map_err(explain_chat_error)?;
    append_provider_audit_event(
        paths,
        "local",
        "stream_chat",
        format!(
            "provider stream chat completed model={model} messages={}",
            request.messages.len()
        ),
    )
}

/// Rewrite a provider's context-overflow refusal into plain language, and
/// leave every other error exactly as the transport reported it.
///
/// The rewrite belongs here, not in the transport: `local_http.rs` and
/// `post_json_with_headers` report what the server said, the way
/// `rocm-core`'s `net.rs` states as its policy for `http_post_json_with_auth`,
/// and these two funnels are the one seam every CLI chat caller passes through
/// (`chat/turn.rs`, `serve_summary.rs`, `freeform_planner.rs`). One rewrite
/// here therefore covers them all, and reaches the remote providers for free,
/// since `post_json_with_headers` already includes the body (ROCMAI-1407).
/// Reaching them is not the same as rewriting them: `context_overflow_message`
/// keys on the refusal body's own `"type"` *being* `exceed_context_size_error`,
/// which is the local engine's error type — the name loose in the text is not
/// enough — and OpenAI and Anthropic word their context-length errors
/// differently, so today only a locally served overflow is rewritten. What the
/// remote providers gain is that their refusal arrives here at all, ready for
/// a rule that recognises their shape.
///
/// The `warn!` mirrors `chat_error_message` in the dashboard's
/// `app/chat_runtime.rs`, so on both front ends the raw body still reaches
/// `rocm-cli.log` even though the user no longer sees it.
///
/// **The tradeoff the two call sites point at: this matches on
/// `error.to_string()`, which is anyhow's OUTERMOST message only, not the
/// error chain.** It is deliberate — the dashboard's `chat_error_message`
/// receives a plain `&str` too, so one string rule serves both front ends and
/// `context_overflow_message` stays a leaf function with no `anyhow` in its
/// signature. The cost is that a `.context(...)` added between the provider
/// adapter and either `map_err(explain_chat_error)` above replaces the
/// `Display` this reads, the rewrite silently stops firing, and nothing in
/// this module notices: every test here constructs the adapter's own message
/// and so is blind to a wrap added above it.
///
/// How well each call site is guarded against that differs, and it is worth
/// knowing which is which:
///
/// - `provider_chat` is guarded end to end. chat-39 runs the real `rocm chat
///   --prompt` against `MockServer::start_refusing_as_context_overflow` and
///   asserts the plain-language sentence, so a `.context(...)` added there
///   turns it red. Verified by making that exact edit (ROCMAI-1407).
/// - `provider_stream_chat_with_callback` and
///   `provider_stream_chat_to_service_with_callback` are **not** guarded by any
///   Gherkin scenario. The latter's only production caller is `rocm serve`'s
///   post-launch smoke test in `serve_summary.rs`, and no e2e scenario drives
///   that path to a context overflow. Each has its own unit test driving a
///   mocked overflow refusal through its own call site and asserting the
///   rewritten sentence, so a `.context(...)` wrap added at either turns its
///   own test red, not reach CI silently:
///   `a_streamed_refusal_carries_the_engines_body_and_an_overflow_is_explained`
///   below calls `provider_stream_chat_with_callback` directly, and
///   `serve_smoke_test_explains_a_context_overflow_refusal_from_the_launched_service`
///   drives `provider_stream_chat_to_service_with_callback`'s own call site
///   through `run_smoke_test`, exactly as the smoke test reaches it in
///   production.
///
/// chat-24 is no help to either: it drives the dashboard, which reaches
/// `context_overflow_message` through `chat_runtime.rs`'s own
/// `chat_error_message` and never passes through here.
fn explain_chat_error(error: anyhow::Error) -> anyhow::Error {
    match rocm_dash_core::chat_error::context_overflow_message(&error.to_string()) {
        Some(message) => {
            tracing::warn!(error = %error, "chat request exceeded the model's context");
            anyhow::anyhow!("{message}")
        }
        None => error,
    }
}

fn ensure_provider_prompt_enabled(paths: &AppPaths, provider: &str) -> Result<()> {
    if remote_provider(provider) && !provider_prompt_enabled(paths, provider)? {
        bail!(
            "cloud provider `{provider}` is disabled; run `rocm config enable-provider {provider}` before sending prompts"
        );
    }
    Ok(())
}

fn provider_prompt_enabled(paths: &AppPaths, provider: &str) -> Result<bool> {
    Ok(RocmCliConfig::load(paths)?.provider_enabled(provider))
}

fn remote_provider(provider: &str) -> bool {
    matches!(provider, "openai" | "anthropic")
}

fn remote_provider_models(provider: &str) -> Vec<String> {
    let model_env = match provider {
        "openai" => "ROCM_CLI_OPENAI_MODEL",
        "anthropic" => "ROCM_CLI_ANTHROPIC_MODEL",
        _ => return Vec::new(),
    };
    std::env::var(model_env)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .into_iter()
        .collect()
}

fn append_provider_audit_event(
    paths: &AppPaths,
    provider: &str,
    action: &str,
    message: String,
) -> Result<()> {
    append_audit_event(
        paths,
        &AuditEventRecord {
            at_unix_ms: unix_time_millis(),
            source: "rocm".to_owned(),
            category: "provider".to_owned(),
            actor: format!("provider:{provider}"),
            level: "info".to_owned(),
            action: action.to_owned(),
            message,
            watcher_id: None,
            service_id: None,
        },
    )
}

fn provider_adapter<'a>(
    paths: &'a AppPaths,
    provider: &str,
) -> Result<Box<dyn ProviderAdapter + 'a>> {
    Ok(match provider {
        "local" => Box::new(LocalProvider { paths }),
        "openai" => Box::new(RemoteProvider {
            provider: "openai",
            credential_env: "OPENAI_API_KEY",
            model_env: "ROCM_CLI_OPENAI_MODEL",
            endpoint_env: "OPENAI_BASE_URL",
            default_endpoint: "https://api.openai.com/v1/chat/completions",
        }),
        "anthropic" => Box::new(RemoteProvider {
            provider: "anthropic",
            credential_env: "ANTHROPIC_API_KEY",
            model_env: "ROCM_CLI_ANTHROPIC_MODEL",
            endpoint_env: "ANTHROPIC_BASE_URL",
            default_endpoint: "https://api.anthropic.com/v1/messages",
        }),
        other => bail!("unsupported provider: {other}"),
    })
}

impl ProviderAdapter for LocalProvider<'_> {
    fn status(&self) -> Result<ProviderStatus> {
        let services = ready_local_services(self.paths)?;
        let builtin_ready = services.iter().any(local_service_is_builtin_assistant);
        let mut models = services
            .into_iter()
            .map(|record| record.served_model_name().to_owned())
            .collect::<Vec<_>>();
        models.sort();
        models.dedup();
        Ok(ProviderStatus {
            provider: "local".to_owned(),
            auth_status: if builtin_ready {
                "ready".to_owned()
            } else if models.is_empty() {
                "no_ready_local_service".to_owned()
            } else {
                "no_ready_builtin_assistant_service".to_owned()
            },
            models,
            tool_call_schema: ROCM_TOOL_SCHEMA_ID.to_owned(),
        })
    }

    fn chat(&self, request: &ChatRequest) -> Result<ChatResponse> {
        let service = select_local_chat_service(self.paths, request.model.as_deref())?;
        let body = openai_local_chat_request_body(service.served_model_name(), request);
        let endpoint_api_key =
            crate::endpoint_keys::endpoint_api_key(self.paths, &service.service_id);
        let response = post_json_to_local_endpoint(
            &service.endpoint_url,
            "/v1/chat/completions",
            &body,
            endpoint_api_key.as_deref(),
            LOCAL_PROVIDER_HTTP_TIMEOUT,
        )?;
        let (content, tool_calls) = parse_openai_chat_message(&response)?;
        Ok(ChatResponse {
            provider: "local".to_owned(),
            model: service.canonical_model_id,
            content,
            tool_calls,
        })
    }

    fn stream_chat_with_callback(
        &self,
        request: &ChatRequest,
        on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<()>,
    ) -> Result<ChatStreamSummary> {
        let service = select_local_chat_service(self.paths, request.model.as_deref())?;
        let model = service.served_model_name().to_owned();
        let body = openai_local_stream_chat_request_body(service.served_model_name(), request);
        let endpoint_api_key =
            crate::endpoint_keys::endpoint_api_key(self.paths, &service.service_id);
        stream_json_from_local_endpoint(
            &service.endpoint_url,
            "/v1/chat/completions",
            &body,
            endpoint_api_key.as_deref(),
            LOCAL_PROVIDER_HTTP_TIMEOUT,
            on_event,
        )?;
        Ok(ChatStreamSummary {
            provider: "local".to_owned(),
            model,
        })
    }
}

impl ProviderAdapter for RemoteProvider {
    fn status(&self) -> Result<ProviderStatus> {
        let models = std::env::var(self.model_env)
            .ok()
            .filter(|value| !value.trim().is_empty())
            .into_iter()
            .collect::<Vec<_>>();
        let key_status =
            crate::provider_keys::provider_key_status(self.provider, self.credential_env);
        Ok(ProviderStatus {
            provider: self.provider.to_owned(),
            auth_status: crate::provider_keys::provider_key_status_label(&key_status),
            models,
            tool_call_schema: ROCM_TOOL_SCHEMA_ID.to_owned(),
        })
    }

    fn chat(&self, request: &ChatRequest) -> Result<ChatResponse> {
        let credential =
            crate::provider_keys::provider_credential(self.provider, self.credential_env)?;
        let model = resolve_remote_model(self.provider, self.model_env, request.model.as_deref())?;
        let endpoint = remote_endpoint(self.endpoint_env, self.default_endpoint);
        let (content, tool_calls) = match self.provider {
            "openai" => {
                let body = openai_chat_request_body(&model, request);
                let json = post_json_with_headers(
                    &endpoint,
                    &[
                        ("Authorization", format!("Bearer {}", credential.as_str())),
                        ("Content-Type", "application/json".to_owned()),
                    ],
                    &body,
                )?;
                parse_openai_chat_message(&json)?
            }
            "anthropic" => {
                let body = anthropic_chat_request_body(&model, request);
                let json = post_json_with_headers(
                    &endpoint,
                    &[
                        ("x-api-key", credential.into_value()),
                        ("anthropic-version", "2023-06-01".to_owned()),
                        ("Content-Type", "application/json".to_owned()),
                    ],
                    &body,
                )?;
                parse_anthropic_chat_message(&json)?
            }
            other => bail!("unsupported remote provider: {other}"),
        };
        Ok(ChatResponse {
            provider: self.provider.to_owned(),
            model,
            content,
            tool_calls,
        })
    }

    fn stream_chat_with_callback(
        &self,
        request: &ChatRequest,
        on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<()>,
    ) -> Result<ChatStreamSummary> {
        let credential =
            crate::provider_keys::provider_credential(self.provider, self.credential_env)?;
        let model = resolve_remote_model(self.provider, self.model_env, request.model.as_deref())?;
        let endpoint = remote_endpoint(self.endpoint_env, self.default_endpoint);
        match self.provider {
            "openai" => {
                let body = openai_stream_chat_request_body(&model, request);
                let mut emitter = OpenAiSseEmitter::new(on_event);
                stream_json_with_headers(
                    &endpoint,
                    &[
                        ("Authorization", format!("Bearer {}", credential.as_str())),
                        ("Content-Type", "application/json".to_owned()),
                        ("Accept", "text/event-stream".to_owned()),
                    ],
                    &body,
                    &mut emitter,
                )?;
                emitter.finish()?;
            }
            "anthropic" => {
                let body = anthropic_stream_chat_request_body(&model, request);
                let mut emitter = AnthropicSseEmitter::new(on_event);
                stream_json_with_headers(
                    &endpoint,
                    &[
                        ("x-api-key", credential.into_value()),
                        ("anthropic-version", "2023-06-01".to_owned()),
                        ("Content-Type", "application/json".to_owned()),
                        ("Accept", "text/event-stream".to_owned()),
                    ],
                    &body,
                    &mut emitter,
                )?;
                emitter.finish()?;
            }
            other => bail!("unsupported remote provider: {other}"),
        }
        Ok(ChatStreamSummary {
            provider: self.provider.to_owned(),
            model,
        })
    }
}

/// No ready local service matches a chat request. It carries the names of the
/// services that are ready, taken from the scan that found no match, so
/// `chat::turn::render_chat_prompt_result_unsanitized` can list them without
/// scanning again. A scan that fails is a different error and never this one:
/// it propagates as itself.
///
/// The consumer finds this error by downcasting, so every layer between
/// `select_local_chat_service` and that function must keep the error chain:
/// no `advise`, and no re-wrapping as text.
#[derive(Debug)]
pub(crate) struct NoReadyLocalService {
    message: String,
    /// The name `--model` accepts for each ready local service, newest first
    /// and without repeats. Empty when no local service is ready at all.
    pub(crate) ready_model_names: Vec<String>,
}

impl std::fmt::Display for NoReadyLocalService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for NoReadyLocalService {}

fn select_local_chat_service(
    paths: &AppPaths,
    model: Option<&str>,
) -> Result<ManagedServiceRecord> {
    let mut services = ready_local_services(paths)?;
    let ready_model_names = local_service_model_names(&services);
    if let Some(model) = model {
        services.retain(|service| {
            service.canonical_model_id.eq_ignore_ascii_case(model)
                || service.model_ref.eq_ignore_ascii_case(model)
                || service
                    .served_model_id
                    .as_deref()
                    .is_some_and(|served| served.eq_ignore_ascii_case(model))
        });
        return services.into_iter().next().ok_or_else(|| {
            NoReadyLocalService {
                message: "local provider has no ready managed service for this request".to_owned(),
                ready_model_names,
            }
            .into()
        });
    }
    services.retain(local_service_is_builtin_assistant);
    services.sort_by_key(local_service_priority);
    services.into_iter().next().ok_or_else(|| {
        NoReadyLocalService {
            message: format!(
                "local provider has no ready managed service for the built-in assistant model {BUILTIN_ASSISTANT_MODEL_ID}; start `{BUILTIN_ASSISTANT_MODEL_ALIAS}` or pass --model for a custom/manual local service"
            ),
            ready_model_names,
        }
        .into()
    })
}

/// The name `--model` accepts for each service, in the order given (newest
/// first, from `ready_local_services`) and without repeats.
/// `select_local_chat_service` matches the name a service serves
/// (`served_model_name`) among others, so a listed name selects the newest
/// ready service that matches it.
fn local_service_model_names(services: &[ManagedServiceRecord]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for service in services {
        let name = service.served_model_name();
        if !names.iter().any(|known| known.eq_ignore_ascii_case(name)) {
            names.push(name.to_owned());
        }
    }
    names
}

const fn local_service_is_builtin_assistant(service: &ManagedServiceRecord) -> bool {
    local_service_priority(service) != usize::MAX
}

const fn local_service_priority(service: &ManagedServiceRecord) -> usize {
    let model = service.canonical_model_id.as_str();
    if model.eq_ignore_ascii_case(LEMONADE_ASSISTANT_MODEL_ID) {
        0
    } else {
        usize::MAX
    }
}

fn ready_local_services(paths: &AppPaths) -> Result<Vec<ManagedServiceRecord>> {
    let services_dir = paths.services_dir();
    if !services_dir.is_dir() {
        return Ok(Vec::new());
    }

    let mut services = Vec::new();
    for entry in fs::read_dir(&services_dir)
        .with_context(|| format!("failed to read {}", services_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        let bytes =
            fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let Ok(mut record) = serde_json::from_slice::<ManagedServiceRecord>(&bytes) else {
            continue;
        };
        record.normalize_paths_for_host();
        if record.refresh_from_engine_state().unwrap_or(false) {
            let _ = record.write();
        }
        // Probe with the service's key so a protected public service is not
        // filtered out here (an anonymous /v1/models would 401) before
        // `LocalProvider` can send the bearer token.
        let endpoint_api_key = crate::endpoint_keys::endpoint_api_key(paths, &record.service_id);
        let outcome = if matches!(record.status.as_str(), "ready" | "running") {
            managed_service_endpoint_readiness(
                &mut record,
                endpoint_api_key.as_deref(),
                LOCAL_SERVICE_READY_TIMEOUT,
                rocm_core::INFERENCE_PROBE_TIMEOUT,
            )
        } else {
            EndpointReadinessOutcome {
                readiness: EndpointReadiness::Unreachable,
                record_changed: false,
            }
        };
        let serving = outcome.readiness == EndpointReadiness::Serving;
        let status_changed = serving && record.status != "ready";
        if status_changed {
            record.status = "ready".to_owned();
        }
        // Persist the probe bookkeeping even for a service that is not ready:
        // the retry throttle is stored on the record, and each CLI invocation is
        // a fresh process, so an unwritten attempt throttles nothing.
        if status_changed || outcome.record_changed {
            let _ = record.write();
        }
        if serving {
            services.push(record);
        }
    }
    services.sort_by_key(|service| std::cmp::Reverse(service.created_at_unix_ms));
    Ok(services)
}

fn resolve_remote_model(
    provider: &str,
    model_env: &str,
    request_model: Option<&str>,
) -> Result<String> {
    request_model
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            std::env::var(model_env)
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        })
        .with_context(|| format!("{provider} provider requires a model via --model or {model_env}"))
}

fn remote_endpoint(endpoint_env: &str, default_endpoint: &str) -> String {
    std::env::var(endpoint_env)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| default_endpoint.to_owned())
}

fn post_json_with_headers(
    endpoint: &str,
    headers: &[(&str, String)],
    body: &serde_json::Value,
) -> Result<serde_json::Value> {
    let body = serde_json::to_string(body).context("failed to serialize provider chat request")?;
    let mut request = ureq::post(endpoint).timeout(REMOTE_PROVIDER_HTTP_TIMEOUT);
    for (name, value) in headers {
        request = request.set(name, value);
    }
    let response = match request.send_string(&body) {
        Ok(response) => response,
        Err(ureq::Error::Status(code, response)) => {
            let detail = response.into_string().unwrap_or_default();
            if detail.trim().is_empty() {
                bail!("provider chat request failed with HTTP {code}");
            }
            bail!(
                "provider chat request failed with HTTP {code}: {}",
                detail.trim()
            );
        }
        Err(ureq::Error::Transport(error)) => {
            bail!("provider chat request failed: {error}");
        }
    };
    let text = response
        .into_string()
        .context("failed to read provider chat response")?;
    serde_json::from_str(text.trim()).context("failed to parse provider chat JSON")
}

trait SseBytesEmitter {
    fn push_bytes(&mut self, bytes: &[u8]) -> Result<()>;
}

fn stream_json_with_headers<E: SseBytesEmitter>(
    endpoint: &str,
    headers: &[(&str, String)],
    body: &serde_json::Value,
    emitter: &mut E,
) -> Result<()> {
    let body =
        serde_json::to_string(body).context("failed to serialize provider stream request")?;
    let mut request = ureq::post(endpoint).timeout(REMOTE_PROVIDER_HTTP_TIMEOUT);
    for (name, value) in headers {
        request = request.set(name, value);
    }
    let response = match request.send_string(&body) {
        Ok(response) => response,
        Err(ureq::Error::Status(code, response)) => {
            let detail = response.into_string().unwrap_or_default();
            if detail.trim().is_empty() {
                bail!("provider stream request failed with HTTP {code}");
            }
            bail!(
                "provider stream request failed with HTTP {code}: {}",
                detail.trim()
            );
        }
        Err(ureq::Error::Transport(error)) => {
            bail!("provider stream request failed: {error}");
        }
    };
    let mut reader = response.into_reader();
    let mut buffer = [0_u8; 1024];
    loop {
        let read = reader
            .read(&mut buffer)
            .context("failed to read provider stream response")?;
        if read == 0 {
            break;
        }
        emitter.push_bytes(&buffer[..read])?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rocm_core::{AppPaths, ManagedServiceRecord, RocmCliConfig};
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    use std::sync::mpsc;
    use std::thread;

    // The black-box e2e harness repeats this id as `BUILTIN_ASSISTANT_MODEL_ID` in
    // `tests/e2e-cucumber/tests/e2e/planner_steps.rs`; the planted service must carry
    // it or the CLI reports no ready service instead of calling the mock.
    #[test]
    fn builtin_assistant_model_id_matches_the_e2e_harness() {
        assert_eq!(BUILTIN_ASSISTANT_MODEL_ID, "Qwen3-4B-Instruct-2507-GGUF");
    }

    #[test]
    fn local_provider_reports_ready_managed_models() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-models");
        paths.ensure()?;
        let ready_server = spawn_models_only_server(BUILTIN_ASSISTANT_MODEL_ID)?;
        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            BUILTIN_ASSISTANT_MODEL_ID,
            "127.0.0.1",
            ready_server.port(),
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "running".to_owned();
        ready.write()?;

        let mut stopped = ManagedServiceRecord::new(
            &paths,
            "svc-stopped",
            "vllm",
            "llama",
            "meta-llama/Llama",
            "127.0.0.1",
            11436,
            "managed",
            124,
            None,
            None,
            None,
        );
        stopped.status = "stopped".to_owned();
        stopped.write()?;

        let status = provider_status(&paths, "local")?;
        let served = ready_server.stop()?;
        fs::remove_dir_all(root).ok();

        assert_eq!(status.provider, "local");
        assert_eq!(status.auth_status, "ready");
        assert_eq!(status.models, vec![BUILTIN_ASSISTANT_MODEL_ID.to_owned()]);
        assert_eq!(status.tool_call_schema, ROCM_TOOL_SCHEMA_ID);
        assert!(served > 0);
        Ok(())
    }

    #[test]
    fn local_provider_refreshes_starting_service_from_ready_engine_state() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-engine-state-ready");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        // Three requests: the first readiness check lists the model and then
        // confirms inference, latching the verdict; the second check reads the
        // latch and only re-lists.
        let server = thread::spawn(move || -> Result<Vec<String>> {
            let mut requests = Vec::new();
            for _ in 0..3 {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut request_bytes = Vec::new();
                let mut buffer = [0_u8; 1024];
                loop {
                    let read = stream.read(&mut buffer)?;
                    if read == 0 {
                        break;
                    }
                    request_bytes.extend_from_slice(&buffer[..read]);
                    let request = String::from_utf8_lossy(&request_bytes);
                    if request.contains("\r\n\r\n") {
                        break;
                    }
                }
                let request = String::from_utf8_lossy(&request_bytes).into_owned();
                let body = if request.starts_with("POST /v1/chat/completions ") {
                    r#"{"choices":[{"message":{"content":"ok"}}]}"#.to_owned()
                } else {
                    format!(r#"{{"data":[{{"id":"{LEMONADE_ASSISTANT_MODEL_ID}"}}]}}"#)
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                requests.push(request);
            }
            Ok(requests)
        });
        let mut service = ManagedServiceRecord::new(
            &paths,
            "svc-lemonade-ready",
            "lemonade",
            "qwen",
            LEMONADE_ASSISTANT_MODEL_ID,
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        service.status = "starting".to_owned();
        service.write()?;
        fs::create_dir_all(service.engine_state_path.parent().expect("state parent"))?;
        fs::write(
            &service.engine_state_path,
            serde_json::to_vec_pretty(&serde_json::json!({
                "status": "ready",
                "endpoint_url": format!("http://127.0.0.1:{port}/v1"),
                "server_pid": 456,
                "runtime_id": "release-pip-gfx120x-all-7-13-0a20260511",
                "env_id": "lemonade-embeddable-10.6.0"
            }))?,
        )?;

        let selected = select_local_chat_service(&paths, None)?;
        let status = provider_status(&paths, "local")?;
        let requests = server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        let request_lines: Vec<&str> = requests
            .iter()
            .filter_map(|request| request.lines().next())
            .collect();
        assert_eq!(
            request_lines,
            vec![
                "GET /v1/models HTTP/1.1",
                "POST /v1/chat/completions HTTP/1.1",
                "GET /v1/models HTTP/1.1",
            ],
            "readiness confirms inference once, then reads the latch"
        );
        assert_eq!(selected.service_id, "svc-lemonade-ready");
        assert_eq!(selected.status, "ready");
        assert_eq!(selected.engine_pid, Some(456));
        assert_eq!(status.auth_status, "ready");
        assert_eq!(status.models, vec![LEMONADE_ASSISTANT_MODEL_ID.to_owned()]);
        Ok(())
    }

    #[test]
    fn local_provider_reports_no_ready_service_without_manifests() -> Result<()> {
        let (_root, paths) = temp_app_paths("local-provider-empty");
        let status = provider_status(&paths, "local")?;
        assert_eq!(status.auth_status, "no_ready_local_service");
        assert!(status.models.is_empty());
        Ok(())
    }

    #[test]
    fn remote_provider_status_reports_disabled_until_opt_in() -> Result<()> {
        let (_root, paths) = temp_app_paths("remote-provider-status-disabled");

        let status = provider_status(&paths, "openai")?;

        assert_eq!(status.provider, "openai");
        assert_eq!(
            status.auth_status,
            "disabled: run `rocm config enable-provider openai` before sending prompts"
        );
        Ok(())
    }

    // A cloud provider stays off until `rocm config enable-provider`, and a
    // prompt to it fails before any API-key lookup or network access. Once on,
    // its requests go through ureq in this process (`post_json_with_headers` and
    // its streaming sibling), never through `curl`, so a key never appears in a
    // child's command line; no test pins that.
    #[test]
    fn remote_provider_chat_requires_config_opt_in_before_env_or_network() {
        let (_root, paths) = temp_app_paths("remote-provider-chat-disabled");

        let error = provider_chat(
            &paths,
            "openai",
            &ChatRequest {
                model: Some("test-model".to_owned()),
                messages: vec![ChatMessage {
                    role: "user".to_owned(),
                    content: "hello".to_owned(),
                }],
                max_tokens: Some(1),
                rocm_tools: false,
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("cloud provider `openai` is disabled"));
        assert!(error.contains("rocm config enable-provider openai"));
    }

    #[test]
    fn remote_provider_status_uses_env_auth_after_opt_in() -> Result<()> {
        let (root, paths) = temp_app_paths("remote-provider-status-enabled");
        let mut config = RocmCliConfig::default();
        config.provider_config_mut("openai").enabled = true;
        config.save(&paths)?;

        let status = provider_status(&paths, "openai")?;
        fs::remove_dir_all(root).ok();

        assert_eq!(status.provider, "openai");
        assert!(!status.auth_status.starts_with("disabled:"));
        Ok(())
    }

    #[test]
    fn remote_model_prefers_request_model() -> Result<()> {
        assert_eq!(
            resolve_remote_model("openai", "ROCM_CLI_TEST_MODEL", Some("gpt-test"))?,
            "gpt-test"
        );
        Ok(())
    }

    #[test]
    fn local_provider_chat_posts_to_ready_service() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-chat");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = spawn_local_provider_test_server(
            listener,
            "Qwen/Qwen3.5",
            move |stream, _request| {
                let body = r#"{"choices":[{"message":{"content":"ready response"}}]}"#;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                Ok(())
            },
        );

        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        // Already served inference, so readiness checks read the latch
        // instead of probing this stub for a completion.
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;

        let response = provider_chat(
            &paths,
            "local",
            &ChatRequest {
                model: Some("Qwen/Qwen3.5".to_owned()),
                messages: vec![
                    ChatMessage {
                        role: "system".to_owned(),
                        content: "Keep answers focused on AMD ROCm.".to_owned(),
                    },
                    ChatMessage {
                        role: "user".to_owned(),
                        content: "hello".to_owned(),
                    },
                ],
                max_tokens: Some(16),
                rocm_tools: false,
                ..Default::default()
            },
        )?;
        let request = server.join().expect("server thread should not panic")?;
        let audit_text = fs::read_to_string(paths.audit_events_path())?;
        let audit = serde_json::from_str::<AuditEventRecord>(audit_text.trim())?;
        fs::remove_dir_all(root).ok();

        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(request.contains("ROCm CLI guidance"));
        assert!(request.contains("Keep answers focused on AMD ROCm."));
        assert!(request.contains("User message:\\nhello"));
        assert!(!request.contains("\"role\":\"system\""));
        assert!(!request.contains("\"tools\""));
        assert_eq!(response.provider, "local");
        assert_eq!(response.model, "Qwen/Qwen3.5");
        assert_eq!(response.content, "ready response");
        assert!(response.tool_calls.is_empty());
        assert_eq!(audit.category, "provider");
        assert_eq!(audit.actor, "provider:local");
        assert_eq!(audit.action, "chat");
        Ok(())
    }

    /// The refusal a llama.cpp-backed server sends when a request does not fit
    /// the window it was served with. Every place this body literal is served
    /// or asserted must stay in step with it — today this one, the mock's
    /// `start_refusing_as_context_overflow` in
    /// `tests/e2e-cucumber/src/mock_server.rs`, and the `CONTEXT_OVERFLOW_ERROR`
    /// the unit tests fabricate in `crates/rocm-dash-core/src/chat_error.rs`
    /// and `crates/rocm-dash-tui/src/app/chat_runtime.rs`. Grep for
    /// `exceed_context_size_error` rather than trusting that list to be
    /// complete.
    const LOCAL_CONTEXT_OVERFLOW_BODY: &str = r#"{"error":{"code":400,"message":"request (53820 tokens) exceeds the available context size (32768 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":53820,"n_ctx":32768}}"#;

    /// A refusal the user can act on reaches the one-shot CLI as a sentence,
    /// not as the status line the transport saw. `rocm chat --prompt` used to
    /// print `local provider returned HTTP/1.1 400 Bad Request` and drop the
    /// body that said why, while the dashboard's Chat tab explained the same
    /// refusal properly (ROCMAI-1407).
    ///
    /// The buffered `provider_chat` this drives is the funnel a `rocm chat`
    /// invocation reaches when it resolves a prompt — from `--prompt` or from
    /// piped stdin, both rendered through `chat::render_chat_prompt_text`. That
    /// is one of the three ways `run_chat_command` (`apps/rocm/src/chat_cmd.rs`)
    /// can branch, and the other two reach neither funnel: with `--prompt`
    /// absent and stdin and stdout both terminals it hands off to the dashboard
    /// chat, which sends through a backend of its own and explains an overflow
    /// with its own `chat_error_message`; and where no prompt is resolved at all
    /// it prints the status screen through `chat::render_chat_text`, which asks
    /// `providers::provider_status` and sends no chat request for an overflow to
    /// arise from. Outside `rocm chat` the freeform planner
    /// (`apps/rocm/src/freeform_planner.rs`) reaches this same buffered funnel.
    #[test]
    fn a_local_context_overflow_is_explained_in_plain_language_not_as_a_status_line() -> Result<()>
    {
        let (root, paths) = temp_app_paths("local-provider-context-overflow");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = spawn_local_provider_test_server(
            listener,
            "Qwen/Qwen3.5",
            move |stream, _request| {
                let body = LOCAL_CONTEXT_OVERFLOW_BODY;
                write!(
                    stream,
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                Ok(())
            },
        );

        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        // Without the latch the readiness check sends its own completion,
        // which this stub would answer with the refusal meant for the turn.
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;

        let error = provider_chat(
            &paths,
            "local",
            &ChatRequest {
                model: Some("Qwen/Qwen3.5".to_owned()),
                messages: vec![ChatMessage {
                    role: "user".to_owned(),
                    content: "hello".to_owned(),
                }],
                max_tokens: Some(16),
                rocm_tools: false,
                ..Default::default()
            },
        )
        .expect_err("a 400 must fail the turn");
        server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        // The whole error, not a prefix of it: the plain-language sentence is
        // all the user gets, so anything else here would be a second copy of
        // the wire detail the rewrite exists to remove.
        assert_eq!(
            error.to_string(),
            "This request is larger than the model's context window (53,820 of 32,768 tokens). \
             The assistant's built-in instructions and any long ROCm check result both count \
             toward it. Try a more specific question, or use a model served with a larger context."
        );
        for noise in ["HTTP/1.1", "400", "exceed_context_size_error", "n_ctx"] {
            assert!(
                !error.to_string().contains(noise),
                "`{noise}` leaked: {error}"
            );
        }
        Ok(())
    }

    /// The generic half of the same contract: a refusal with no cause the user
    /// can act on is not rewritten, and the engine's own words now travel with
    /// the status line instead of being discarded (ROCMAI-1407).
    #[test]
    fn a_local_refusal_that_is_not_a_context_overflow_still_shows_the_engines_own_words()
    -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-plain-refusal");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = spawn_local_provider_test_server(
            listener,
            "Qwen/Qwen3.5",
            move |stream, _request| {
                let body = r#"{"error":{"message":"model not loaded"}}"#;
                write!(
                    stream,
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                Ok(())
            },
        );

        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;

        let error = provider_chat(
            &paths,
            "local",
            &ChatRequest {
                model: Some("Qwen/Qwen3.5".to_owned()),
                messages: vec![ChatMessage {
                    role: "user".to_owned(),
                    content: "hello".to_owned(),
                }],
                max_tokens: Some(16),
                rocm_tools: false,
                ..Default::default()
            },
        )
        .expect_err("a 400 must fail the turn");
        server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        let error = error.to_string();
        assert!(
            error.contains("local provider returned HTTP/1.1 400 Bad Request"),
            "the status line must survive: {error}"
        );
        assert!(
            error.contains("model not loaded"),
            "the engine's own body must survive: {error}"
        );
        Ok(())
    }

    /// The streamed path (`rocm serve`'s post-launch smoke test, its only
    /// caller outside tests — no `rocm chat` invocation reaches it) reads its
    /// refusal body straight off the socket, where the buffered path above
    /// hands an already-read body to the same `read_refusal_body`.
    /// A refusal there must carry the same words: the overflow is explained,
    /// any other refusal keeps the engine's own body (ROCMAI-1407). An engine
    /// that refuses with a body of only whitespace has said nothing, so the
    /// refusal is the bare status line: a trailing `:` or space would read as
    /// though a reason had been cut off. A body larger than the cap the reader
    /// bounds itself with is cut there, so a non-200 answered with an
    /// unbounded body cannot hold the error open.
    #[test]
    fn a_streamed_refusal_carries_the_engines_body_and_an_overflow_is_explained() -> Result<()> {
        let streamed_refusal = |reply_body: String| -> Result<String> {
            let (root, paths) = temp_app_paths("local-provider-streamed-refusal");
            paths.ensure()?;
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let port = listener.local_addr()?.port();
            let server = spawn_local_provider_test_server(
                listener,
                "Qwen/Qwen3.5",
                move |stream, _request| {
                    write!(
                        stream,
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        reply_body.len(),
                        reply_body
                    )?;
                    Ok(())
                },
            );
            let mut ready = ManagedServiceRecord::new(
                &paths,
                "svc-ready",
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                port,
                "managed",
                123,
                None,
                None,
                None,
            );
            ready.status = "ready".to_owned();
            ready.inference_verified_at_unix_ms = Some(1);
            ready.write()?;

            let error = provider_stream_chat_with_callback(
                &paths,
                "local",
                &ChatRequest {
                    model: Some("Qwen/Qwen3.5".to_owned()),
                    messages: vec![ChatMessage {
                        role: "user".to_owned(),
                        content: "hello".to_owned(),
                    }],
                    max_tokens: Some(16),
                    rocm_tools: false,
                    ..Default::default()
                },
                &mut |_event| Ok(()),
            )
            .expect_err("a 400 must fail the turn");
            server.join().expect("server thread should not panic")?;
            fs::remove_dir_all(root).ok();
            Ok(error.to_string())
        };

        let overflow = streamed_refusal(LOCAL_CONTEXT_OVERFLOW_BODY.to_owned())?;
        assert!(
            overflow.starts_with("This request is larger than the model's context window"),
            "an overflow must be explained, not reported as a status line: {overflow}"
        );
        for noise in ["HTTP/1.1", "400", "exceed_context_size_error", "n_ctx"] {
            assert!(!overflow.contains(noise), "`{noise}` leaked: {overflow}");
        }

        let plain = streamed_refusal(r#"{"error":{"message":"model not loaded"}}"#.to_owned())?;
        assert!(
            plain.contains("local provider returned HTTP/1.1 400 Bad Request"),
            "the status line must survive: {plain}"
        );
        assert!(
            plain.contains("model not loaded"),
            "the engine's own body must survive: {plain}"
        );

        let blank = streamed_refusal("  \n".to_owned())?;
        assert_eq!(blank, "local provider returned HTTP/1.1 400 Bad Request");

        // 4096 bytes of body and not one more. The number is written out here
        // rather than read from the constant so that widening the cap has to
        // be a deliberate edit to this expectation too, and the marker sits
        // past it so a reader that took the whole body would be caught by
        // something other than the length.
        let marker = "PAST-THE-CAP";
        let oversized = streamed_refusal(format!(
            r#"{{"error":{{"message":"{}{marker}"}}}}"#,
            "o".repeat(5000)
        ))?;
        let capped_body = oversized
            .strip_prefix("local provider returned HTTP/1.1 400 Bad Request: ")
            .unwrap_or_else(|| panic!("the status line must introduce the body: {oversized}"));
        assert_eq!(
            capped_body.len(),
            4096,
            "an unbounded refusal body must be cut at the cap: {} bytes",
            capped_body.len()
        );
        assert!(
            !oversized.contains(marker),
            "nothing past the cap may reach the message: {oversized}"
        );
        Ok(())
    }

    /// The buffered funnel — the one `rocm chat --prompt` takes — must handle a
    /// `Transfer-Encoding: chunked` refusal exactly as the streamed one does.
    /// `read_http_response_bounded_bytes` judges such a response complete by
    /// its terminal chunk marker and returns the accumulated bytes verbatim, so
    /// before this was routed through `read_refusal_body` the chunk-size lines
    /// reached the user inside the sentence, uncapped. Worse than cosmetic: a
    /// size line between `"type":` and its value splits the key/value pair the
    /// overflow match is anchored on, so the refusal this PR exists to explain
    /// would arrive as raw wire detail instead. Both halves are pinned here.
    #[test]
    fn a_chunked_buffered_refusal_is_de_framed_and_capped_like_the_streamed_one() -> Result<()> {
        let buffered_refusal = |wire: String| -> Result<String> {
            let (root, paths) = temp_app_paths("local-provider-chunked-refusal");
            paths.ensure()?;
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let port = listener.local_addr()?.port();
            let server = spawn_local_provider_test_server(
                listener,
                "Qwen/Qwen3.5",
                move |stream, _request| {
                    stream.write_all(wire.as_bytes())?;
                    Ok(())
                },
            );
            let mut ready = ManagedServiceRecord::new(
                &paths,
                "svc-ready",
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                port,
                "managed",
                123,
                None,
                None,
                None,
            );
            ready.status = "ready".to_owned();
            ready.inference_verified_at_unix_ms = Some(1);
            ready.write()?;

            let error = provider_chat(
                &paths,
                "local",
                &ChatRequest {
                    model: Some("Qwen/Qwen3.5".to_owned()),
                    messages: vec![ChatMessage {
                        role: "user".to_owned(),
                        content: "hello".to_owned(),
                    }],
                    max_tokens: Some(16),
                    rocm_tools: false,
                    ..Default::default()
                },
            )
            .expect_err("a 400 must fail the turn");
            server.join().expect("server thread should not panic")?;
            fs::remove_dir_all(root).ok();
            Ok(error.to_string())
        };

        let chunked_response = |chunks: Vec<String>| -> String {
            let framed = chunks
                .iter()
                .map(|chunk| format!("{:x}\r\n{chunk}\r\n", chunk.len()))
                .collect::<Vec<_>>()
                .concat();
            format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\
                 Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n{framed}0\r\n\r\n"
            )
        };

        // The split point is chosen inside the key/value pair the match is
        // anchored on, so neither chunk carries it whole. Located rather than
        // hard-coded because it is an offset into the fixture, not the value
        // under test — and asserted to be a genuine split, so the test cannot
        // quietly stop discriminating if the fixture body is ever reworded.
        let anchor = r#""type":"exceed_context_size_error""#;
        let anchor_at = LOCAL_CONTEXT_OVERFLOW_BODY
            .find(anchor)
            .expect("the fixture must carry the anchored key/value the overflow match looks for");
        let split = anchor_at + anchor.len() / 2;
        let (first, second) = LOCAL_CONTEXT_OVERFLOW_BODY.split_at(split);
        assert!(
            !first.contains(anchor) && !second.contains(anchor),
            "the split must fall inside the anchored pair or this test pins nothing"
        );

        let overflow =
            buffered_refusal(chunked_response(vec![first.to_owned(), second.to_owned()]))?;
        assert_eq!(
            overflow,
            "This request is larger than the model's context window (53,820 of 32,768 tokens). \
             The assistant's built-in instructions and any long ROCm check result both count \
             toward it. Try a more specific question, or use a model served with a larger context."
        );
        for noise in ["HTTP/1.1", "400", "exceed_context_size_error", "\r\n"] {
            assert!(
                !overflow.contains(noise),
                "`{noise:?}` leaked through the chunked framing: {overflow}"
            );
        }

        // 4096 bytes of de-framed body and not one more, written out here
        // rather than read from `LOCAL_REFUSAL_BODY_CAP` so widening the cap
        // has to be a deliberate edit to this expectation too. Five chunks of
        // 1,000 bytes: over the cap, with no single chunk reaching it.
        let marker = "PAST-THE-CAP";
        let chunk = "o".repeat(1000);
        assert!(
            5 * chunk.len() > 4096,
            "the five chunks must together exceed the cap, or this test pins nothing"
        );
        let mut chunks = vec![chunk; 5];
        chunks.push(marker.to_owned());
        let oversized = buffered_refusal(chunked_response(chunks))?;
        let capped_body = oversized
            .strip_prefix("local provider returned HTTP/1.1 400 Bad Request: ")
            .unwrap_or_else(|| panic!("the status line must introduce the body: {oversized}"));
        assert_eq!(
            capped_body.len(),
            4096,
            "an unbounded chunked refusal body must be cut at the cap: {} bytes",
            capped_body.len()
        );
        assert!(
            !oversized.contains(marker),
            "nothing past the cap may reach the message: {oversized}"
        );
        Ok(())
    }

    /// A multi-byte character the chunk framing interrupts must reach the user
    /// whole on the buffered funnel, as it already does on the streamed one.
    ///
    /// The hazard is a layer below `read_refusal_body`'s own boundary-safe cut,
    /// which is why that reader's tests cannot see it: the buffered path used
    /// to take `read_http_response_bounded`, whose string is
    /// `from_utf8_lossy` over the *entire* wire buffer — headers, chunk-size
    /// lines and body still interleaved. A character split across a chunk
    /// boundary has ASCII framing sitting between its lead byte and its
    /// continuation bytes, so that one pass decodes each side as its own
    /// invalid sequence and replaces both with U+FFFD before any de-framing
    /// happens. `read_refusal_body` then gets corruption rather than bytes and
    /// has nothing left to protect. Reading raw bytes and converting only
    /// after de-framing is what makes the guarantee the reader is tested for
    /// ("never a replacement character ... whatever the framing") true of this
    /// funnel too (ROCMAI-1407).
    ///
    /// Non-ASCII refusal text is the ordinary case this protects, not an
    /// exotic one: an engine reports in whatever language it was built to
    /// report in, and a proxy is free to re-chunk a body at any byte.
    #[test]
    fn a_multi_byte_character_split_across_chunks_reaches_the_user_whole() -> Result<()> {
        let buffered_refusal = |wire: Vec<u8>| -> Result<String> {
            let (root, paths) = temp_app_paths("local-provider-split-character-refusal");
            paths.ensure()?;
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let port = listener.local_addr()?.port();
            let server = spawn_local_provider_test_server(
                listener,
                "Qwen/Qwen3.5",
                move |stream, _request| {
                    stream.write_all(&wire)?;
                    Ok(())
                },
            );
            let mut ready = ManagedServiceRecord::new(
                &paths,
                "svc-ready",
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                port,
                "managed",
                123,
                None,
                None,
                None,
            );
            ready.status = "ready".to_owned();
            ready.inference_verified_at_unix_ms = Some(1);
            ready.write()?;

            let error = provider_chat(
                &paths,
                "local",
                &ChatRequest {
                    model: Some("Qwen/Qwen3.5".to_owned()),
                    messages: vec![ChatMessage {
                        role: "user".to_owned(),
                        content: "hello".to_owned(),
                    }],
                    max_tokens: Some(16),
                    rocm_tools: false,
                    ..Default::default()
                },
            )
            .expect_err("a 400 must fail the turn");
            server.join().expect("server thread should not panic")?;
            fs::remove_dir_all(root).ok();
            Ok(error.to_string())
        };

        // An engine refusing in its own language, which is what makes this the
        // ordinary case rather than a contrived one.
        let body = r#"{"error":{"message":"モデルが読み込まれていません"}}"#;
        // One byte into the first multi-byte character, so the chunk framing
        // falls between its lead byte and its continuation bytes. Located
        // rather than hard-coded because it is an offset into the fixture, and
        // then asserted to be a genuine mid-character split so the test cannot
        // quietly stop discriminating if the fixture is ever reworded.
        let split = body
            .char_indices()
            .find(|(_, character)| character.len_utf8() > 1)
            .map(|(at, _)| at + 1)
            .expect("the fixture must carry a multi-byte character");
        assert!(
            !body.is_char_boundary(split),
            "the split must fall inside a character or this test pins nothing"
        );
        let raw = body.as_bytes();
        let mut wire = b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\
             Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            .to_vec();
        for chunk in [&raw[..split], &raw[split..]] {
            wire.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            wire.extend_from_slice(chunk);
            wire.extend_from_slice(b"\r\n");
        }
        wire.extend_from_slice(b"0\r\n\r\n");

        let refusal = buffered_refusal(wire)?;
        assert_eq!(
            refusal,
            format!("local provider returned HTTP/1.1 400 Bad Request: {body}"),
            "the engine's own body must arrive byte for byte, not re-encoded"
        );
        // Written as the literal replacement character rather than read back
        // from the message: this is the symptom the whole-buffer lossy decode
        // produced, and naming it directly is what makes a regression here
        // readable rather than just a failed string comparison.
        assert!(
            !refusal.contains('\u{FFFD}'),
            "a character the framing split must not reach the user as U+FFFD: {refusal}"
        );
        Ok(())
    }

    /// Serves one chat response per entry in `bodies`, in order, answering
    /// `GET /v1/models` the same way [`spawn_local_provider_test_server`] does
    /// so the local-provider readiness probe (which lists models before ever
    /// posting a chat request) is satisfied without consuming a response.
    /// Exits once every response has been served, so the returned count
    /// proves exactly how many `/v1/chat/completions` requests landed --
    /// which is what the ROCMAI-725 regression tests below check.
    fn spawn_sequenced_local_provider_test_server(
        listener: TcpListener,
        model_id: impl Into<String>,
        bodies: Vec<String>,
    ) -> thread::JoinHandle<Result<usize>> {
        let model_id = model_id.into();
        thread::spawn(move || -> Result<usize> {
            let mut served = 0;
            while served < bodies.len() {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let request = read_http_request(&mut stream)?;
                if request.starts_with("GET /v1/models ") {
                    write_models_response(&mut stream, &model_id)?;
                    continue;
                }
                let body = &bodies[served];
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                served += 1;
            }
            Ok(served)
        })
    }

    fn planner_chat_completion_body(content: &str) -> String {
        serde_json::json!({
            "choices": [{"message": {"content": content}}]
        })
        .to_string()
    }

    /// A completion whose message asks for `calls`, each `(tool, arguments)`.
    fn tool_call_completion_body(calls: &[(&str, serde_json::Value)]) -> String {
        let tool_calls = calls
            .iter()
            .enumerate()
            .map(|(index, (name, arguments))| {
                serde_json::json!({
                    "id": format!("call-{index}"),
                    "type": "function",
                    "function": { "name": name, "arguments": arguments.to_string() },
                })
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "choices": [{"message": {"content": "", "tool_calls": tool_calls}}]
        })
        .to_string()
    }

    /// A question none of the chat's own shortcuts answers, so the model is
    /// asked and its tool calls are the ones that run.
    const OPEN_CHAT_QUESTION: &str = "I would like some help figuring out what to do with my GPU";

    /// What a one-shot chat turn left behind: what `rocm chat --prompt` would
    /// print (it prints only an `Ok`), and the state the refusal message says
    /// the turn did not change.
    struct OneShotTurn {
        rendered: Result<String>,
        /// The install folder the model asked for, or its parent, exists
        /// after the turn.
        prefix_created: bool,
        /// The managed services after the turn, by id; the planted assistant
        /// is the only one before it.
        service_ids: Vec<String>,
        /// Runtimes registered after the turn; there are none before it.
        registered_runtimes: usize,
    }

    /// Ask the one-shot chat, with ROCm tools, against a local model that
    /// answers once with the body `make_body` builds from the folder the
    /// model's calls name (inside this test's own root, so whether it was
    /// created can be checked).
    fn one_shot_chat_against(
        name: &str,
        make_body: impl FnOnce(&str) -> String,
    ) -> Result<OneShotTurn> {
        let (root, paths) = temp_app_paths(name);
        paths.ensure()?;
        let prefix = root.join("R&D").join("rocm");
        let body = make_body(&prefix.to_string_lossy());
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = spawn_sequenced_local_provider_test_server(
            listener,
            LEMONADE_ASSISTANT_MODEL_ID,
            vec![body],
        );
        ready_builtin_planner_service(&paths, port)?;
        let rendered = crate::chat::render_chat_prompt_text(
            &paths,
            "local",
            None,
            OPEN_CHAT_QUESTION,
            true,
            crate::ChatInferenceParams::default(),
        );
        assert_eq!(
            server.join().expect("server thread")?,
            1,
            "the model is asked once"
        );
        let registry = crate::runtime_registry::runtime_registry_dir(&paths);
        let turn = OneShotTurn {
            rendered,
            prefix_created: prefix.exists() || prefix.parent().is_some_and(std::path::Path::exists),
            service_ids: crate::managed_service_status::load_managed_services(&paths)?
                .into_iter()
                .map(|record| record.service_id)
                .collect(),
            registered_runtimes: fs::read_dir(&registry).map_or(0, Iterator::count),
        };
        let _ = fs::remove_dir_all(root);
        Ok(turn)
    }

    /// The state a refused turn must leave: nothing printed (so no
    /// `advanced manual command:` line and no approval reaches the user), no
    /// folder created, no server started, no runtime registered.
    fn assert_nothing_changed_and_nothing_offered(turn: &OneShotTurn) {
        assert!(turn.rendered.is_err(), "a refused turn prints nothing");
        assert!(!turn.prefix_created, "the folder must not be created");
        assert_eq!(
            turn.service_ids,
            ["svc-qwen-planner"],
            "no server may start"
        );
        assert_eq!(turn.registered_runtimes, 0, "no runtime may be registered");
    }

    fn install_into(prefix: &str) -> serde_json::Value {
        serde_json::json!({ "channel": "release", "format": "wheel", "prefix": prefix })
    }

    /// The calls in the provider's reply are the model's, so the model-only
    /// rules apply to them through the real turn: a folder with `&` is refused,
    /// and the message's claim (nothing changed, nothing offered to paste) is
    /// checked against the state the turn left. The same folder from the
    /// user's own prompt is accepted:
    /// `a_folder_the_user_typed_is_rendered_whatever_it_holds`.
    #[test]
    fn a_model_reply_asking_for_an_unsafe_folder_is_refused_through_the_chat_turn() -> Result<()> {
        let turn = one_shot_chat_against("chat-model-unsafe-folder", |prefix| {
            tool_call_completion_body(&[("install_sdk", install_into(prefix))])
        })?;
        assert_nothing_changed_and_nothing_offered(&turn);
        let error = turn.rendered.expect_err("refused").to_string();
        assert!(
            error.contains("'&'")
                && error.contains("supply it yourself by running `rocm install sdk`"),
            "{error}"
        );
        Ok(())
    }

    /// A refusal after a read-only check and an approvable call the same reply
    /// asked for: the check ran, and the approvable call's command line is not
    /// printed either, so "nothing was changed, and no command was offered"
    /// holds for the whole turn, not only for the refused call.
    #[test]
    fn a_refusal_after_earlier_calls_says_and_leaves_nothing_changed() -> Result<()> {
        let turn = one_shot_chat_against("chat-model-refusal-after-check", |prefix| {
            tool_call_completion_body(&[
                ("path_exists", serde_json::json!({ "path": "/" })),
                ("install_sdk", install_into(&prefix.replace("R&D", "plain"))),
                ("install_sdk", install_into(prefix)),
            ])
        })?;
        assert_nothing_changed_and_nothing_offered(&turn);
        let error = turn
            .rendered
            .expect_err("the third call is refused")
            .to_string();
        assert!(
            error.contains(
                "Nothing was changed, and no command was offered to paste for this call."
            ) && !error.contains("Nothing was run"),
            "{error}"
        );
        Ok(())
    }

    /// A model's request handed to the planner comes back with the values it
    /// chose on the plan's `tool_call:` lines; those are held to the same
    /// rules before the plan is shown.
    #[test]
    fn a_plan_for_a_model_request_with_an_unsafe_folder_is_refused() -> Result<()> {
        let turn = one_shot_chat_against("chat-model-unsafe-plan", |prefix| {
            tool_call_completion_body(&[(
                "natural_language_plan",
                serde_json::json!({ "request": format!("install therock into {prefix}") }),
            )])
        })?;
        assert_nothing_changed_and_nothing_offered(&turn);
        let error = turn
            .rendered
            .expect_err("the plan's folder must be refused")
            .to_string();
        assert!(
            error.starts_with("the plan for the local assistant's request")
                && error.contains("'&'"),
            "{error}"
        );
        Ok(())
    }

    fn ready_builtin_planner_service(paths: &AppPaths, port: u16) -> Result<()> {
        let mut qwen = ManagedServiceRecord::new(
            paths,
            "svc-qwen-planner",
            "lemonade",
            BUILTIN_ASSISTANT_MODEL_ALIAS,
            LEMONADE_ASSISTANT_MODEL_ID,
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        qwen.status = "ready".to_owned();
        // Already served inference, so readiness checks read the latch instead
        // of probing this stub for a completion.
        qwen.inference_verified_at_unix_ms = Some(1);
        qwen.write()
    }

    // ROCMAI-725: `build_freeform_plan_with_context` can call out to a
    // configured cloud `planner_provider` when a request is ambiguous, and
    // that call is not guaranteed deterministic. Both freeform call sites used
    // to build the plan twice per invocation -- once to render it, once to
    // derive the next action -- so the plan shown to the operator and the
    // plan actually reported as "next"/dispatched could silently describe two
    // different commands. These two tests prove the fix: a single build is
    // reused for both, at both call sites.

    #[test]
    fn freeform_plan_dedup_prevents_provider_assisted_divergence() -> Result<()> {
        // Regression for the `chat/mcp_bridge.rs` `natural_language_plan` call site,
        // which used to call `render_freeform_plan` and the now-removed
        // `freeform_plan_next_action_with_context` independently -- each
        // calling `build_freeform_plan_with_context` on its own.
        let (root, paths) = temp_app_paths("freeform-plan-dedup");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        // Three responses: two for the "old pattern" demonstration below
        // (which deliberately calls the planner twice, the way the pre-fix
        // code did), one for the single-build helper the fix uses. A real
        // cloud LLM is exactly this unreliable across calls -- nothing here
        // is contrived beyond "the provider's two answers differ".
        let bodies = vec![
            planner_chat_completion_body(
                r#"{"intent":"inspect","tool_call":{"tool":"rocm","args":["examine"]}}"#,
            ),
            planner_chat_completion_body(
                r#"{"intent":"inspect","tool_call":{"tool":"rocm","args":["engines","list"]}}"#,
            ),
            planner_chat_completion_body(
                r#"{"intent":"inspect","tool_call":{"tool":"rocm","args":["examine"]}}"#,
            ),
        ];
        let server = spawn_sequenced_local_provider_test_server(
            listener,
            LEMONADE_ASSISTANT_MODEL_ID,
            bodies,
        );
        ready_builtin_planner_service(&paths, port)?;

        let config = RocmCliConfig {
            planner_provider: Some("local".to_owned()),
            ..Default::default()
        };

        // "serve" alone has no model, so confidence stays `medium` and the
        // request is routed through the configured planner provider -- the
        // same ambiguity trigger `freeform_execution_validation_rejects_placeholder_tool_calls`
        // (freeform_execution.rs) uses for the deterministic case.
        //
        // The pre-fix shape: two independent builds.
        let shown_plan =
            crate::freeform_planner::build_freeform_plan_with_context("serve", &paths, &config);
        let executed_plan =
            crate::freeform_planner::build_freeform_plan_with_context("serve", &paths, &config);
        let shown_text =
            crate::freeform_planner::render_structured_request_plan(&shown_plan, &paths);
        let executed_action = crate::freeform_planner::plan_next_action(executed_plan)
            .expect("provider-resolved plan should produce a next action");
        let executed_tool_call =
            crate::freeform_planner::format_structured_tool_call("rocm", &executed_action.args);
        assert!(
            !shown_text.contains(&executed_tool_call),
            "two independent builds against a non-deterministic provider should \
             diverge -- if they don't, this test's mock isn't exercising the bug \
             it's meant to catch: shown={shown_text:?} executed={executed_tool_call:?}"
        );

        // The fix: one build, reused for both the rendered text and the next
        // action. This is exactly what `plan_freeform_request_with_context`
        // (what `natural_language_plan` calls today) does.
        let (text, action, _) =
            crate::freeform_planner::plan_freeform_request_with_context("serve", &paths, &config);
        let action = action.expect("provider-resolved plan should produce a next action");
        assert!(
            action.provider_assisted,
            "request should have been resolved via the configured provider"
        );
        let tool_call = crate::freeform_planner::format_structured_tool_call("rocm", &action.args);
        assert!(
            text.contains(&tool_call),
            "the rendered plan and the next action must describe the same \
             command: text={text:?} tool_call={tool_call:?}"
        );

        let served = server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        assert_eq!(
            served, 3,
            "exactly three provider chat calls expected: two for the old-pattern \
             demonstration above, one for the single-build helper"
        );
        Ok(())
    }

    #[test]
    fn freeform_execution_reuses_the_rendered_plan_without_rebuilding() -> Result<()> {
        // Regression for the `main.rs` `run_freeform` call site, which used
        // to call `execute_freeform_next_action(request, paths, config)` --
        // rebuilding the plan from scratch via the now-removed
        // `freeform_plan_next_action_with_context` instead of reusing the
        // plan `run_freeform` already built and rendered.
        let (root, paths) = temp_app_paths("freeform-execution-no-rebuild");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        // Only one response: the server's accept loop exits and drops the
        // listener as soon as it has served that one request, so if
        // `prepare_freeform_execution` rebuilt the plan, that second
        // `build_freeform_plan_with_context` call would hit a closed port and
        // fail fast with a connection error -- surfacing as a different
        // error than the "reviewed interactively" one asserted below, not as
        // a hang.
        let bodies = vec![planner_chat_completion_body(
            r#"{"intent":"inspect","tool_call":{"tool":"rocm","args":["examine"]}}"#,
        )];
        let server = spawn_sequenced_local_provider_test_server(
            listener,
            LEMONADE_ASSISTANT_MODEL_ID,
            bodies,
        );
        ready_builtin_planner_service(&paths, port)?;

        let config = RocmCliConfig {
            planner_provider: Some("local".to_owned()),
            ..Default::default()
        };

        let plan =
            crate::freeform_planner::build_freeform_plan_with_context("serve", &paths, &config);
        let provider_assisted = crate::freeform_planner::plan_next_action(plan.clone())
            .expect("provider-resolved plan should produce a next action")
            .provider_assisted;
        assert!(
            provider_assisted,
            "request should have been resolved via the configured provider"
        );

        // Provider-assisted plans still can't auto-execute (reviewed
        // interactively only) -- that validation is unrelated to this fix and
        // must still fire. What this proves is that reaching it took no
        // second provider call.
        let error = crate::prepare_freeform_execution(plan)
            .expect_err("provider-assisted plans must still be refused for unattended execution")
            .to_string();
        assert!(error.contains("reviewed interactively"));

        let served = server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        assert_eq!(
            served, 1,
            "prepare_freeform_execution must not rebuild the plan -- only the \
             initial build above may call the provider"
        );
        Ok(())
    }

    #[test]
    fn local_provider_selects_a_service_by_its_served_model_id() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-served-id");
        paths.ensure()?;
        let server = spawn_models_only_server("Org/Served")?;
        let mut aim = ManagedServiceRecord::new(
            &paths,
            "svc-aim",
            "aim",
            "aim-qwen3.5-9b",
            "docker.io/org/aim-image:1",
            "127.0.0.1",
            server.port(),
            "managed",
            123,
            None,
            None,
            None,
        );
        aim.status = "ready".to_owned();
        aim.served_model_id = Some("Org/Served".to_owned());
        aim.write()?;
        let selected = select_local_chat_service(&paths, Some("org/served"))?;
        let status = provider_status(&paths, "local")?;
        fs::remove_dir_all(root).ok();
        assert_eq!(selected.service_id, "svc-aim");
        // Chat sends `served_model_name()`, so `status` must list that name too.
        assert_eq!(status.models, vec!["Org/Served".to_owned()]);
        assert_eq!(selected.served_model_name(), "Org/Served");
        Ok(())
    }

    #[test]
    fn local_provider_default_chat_requires_builtin_qwen_assistant() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-default-qwen");
        paths.ensure()?;
        let custom_server = spawn_models_only_server("sshleifer/tiny-gpt2")?;

        let mut custom = ManagedServiceRecord::new(
            &paths,
            "svc-custom",
            "vllm",
            "tiny-gpt2",
            "sshleifer/tiny-gpt2",
            "127.0.0.1",
            custom_server.port(),
            "managed",
            123,
            None,
            None,
            None,
        );
        custom.status = "ready".to_owned();
        custom.write()?;

        let error = select_local_chat_service(&paths, None)
            .expect_err("default local assistant should not pick unvalidated services");
        assert!(error.to_string().contains(BUILTIN_ASSISTANT_MODEL_ID));
        let status = provider_status(&paths, "local")?;
        assert_eq!(status.auth_status, "no_ready_builtin_assistant_service");
        assert_eq!(status.models, vec!["sshleifer/tiny-gpt2".to_owned()]);
        // Each name listed for the user selects that service when passed as --model.
        let names = error
            .downcast_ref::<NoReadyLocalService>()
            .expect("no match carries the ready names")
            .ready_model_names
            .clone();
        assert_eq!(names, vec!["sshleifer/tiny-gpt2".to_owned()]);
        assert_eq!(
            select_local_chat_service(&paths, Some(&names[0]))?.service_id,
            "svc-custom"
        );
        assert_eq!(
            select_local_chat_service(&paths, Some("tiny-gpt2"))?.service_id,
            "svc-custom"
        );

        let qwen_server = spawn_models_only_server(BUILTIN_ASSISTANT_MODEL_ID)?;
        let mut qwen = ManagedServiceRecord::new(
            &paths,
            "svc-qwen",
            "vllm",
            BUILTIN_ASSISTANT_MODEL_ALIAS,
            BUILTIN_ASSISTANT_MODEL_ID,
            "127.0.0.1",
            qwen_server.port(),
            "managed",
            124,
            None,
            None,
            None,
        );
        qwen.status = "ready".to_owned();
        qwen.write()?;

        let selected = select_local_chat_service(&paths, None)?;
        let status = provider_status(&paths, "local")?;
        let custom_served = custom_server.stop()?;
        let qwen_served = qwen_server.stop()?;
        fs::remove_dir_all(root).ok();

        assert_eq!(selected.service_id, "svc-qwen");
        assert_eq!(selected.canonical_model_id, BUILTIN_ASSISTANT_MODEL_ID);
        assert_eq!(status.auth_status, "ready");
        assert!(custom_served > 0);
        assert!(qwen_served > 0);
        Ok(())
    }

    #[test]
    fn local_provider_no_match_lists_ready_names_newest_first_without_repeats() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-ready-names");
        paths.ensure()?;
        // The oldest repeats the newest's name in another case, so it must
        // drop out; the order must follow `created_at_unix_ms`, newest first.
        let planted = [
            ("svc-oldest", "ORG/NEWER", 100),
            ("svc-newest", "org/newer", 300),
            ("svc-middle", "org/older", 200),
        ];
        let mut servers = Vec::new();
        for (service_id, model, created_at) in planted {
            let server = spawn_models_only_server(model)?;
            let mut record = ManagedServiceRecord::new(
                &paths,
                service_id,
                "vllm",
                model,
                model,
                "127.0.0.1",
                server.port(),
                "managed",
                123,
                None,
                None,
                None,
            );
            record.status = "ready".to_owned();
            record.created_at_unix_ms = created_at;
            record.write()?;
            servers.push(server);
        }

        let error = select_local_chat_service(&paths, Some("nobody/serves-this"))
            .expect_err("no ready service serves that model");
        for server in servers {
            server.stop()?;
        }
        fs::remove_dir_all(root).ok();

        let missing = error
            .downcast_ref::<NoReadyLocalService>()
            .expect("no match carries the ready names");
        assert_eq!(
            missing.ready_model_names,
            vec!["org/newer".to_owned(), "org/older".to_owned()]
        );
        Ok(())
    }

    #[test]
    fn local_provider_accepts_lemonade_qwen_assistant() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-lemonade-qwen");
        paths.ensure()?;
        let lemonade_server = spawn_models_only_server(LEMONADE_ASSISTANT_MODEL_ID)?;

        let mut lemonade = ManagedServiceRecord::new(
            &paths,
            "svc-lemonade-qwen",
            "lemonade",
            "lemonade-qwen",
            LEMONADE_ASSISTANT_MODEL_ID,
            "127.0.0.1",
            lemonade_server.port(),
            "managed",
            124,
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        lemonade.status = "ready".to_owned();
        lemonade.write()?;

        let selected = select_local_chat_service(&paths, None)?;
        let status = provider_status(&paths, "local")?;
        let served = lemonade_server.stop()?;
        fs::remove_dir_all(root).ok();

        assert_eq!(selected.service_id, "svc-lemonade-qwen");
        assert_eq!(selected.canonical_model_id, LEMONADE_ASSISTANT_MODEL_ID);
        assert_eq!(status.auth_status, "ready");
        assert!(served > 0);
        Ok(())
    }

    #[test]
    fn local_provider_prefers_lemonade_over_stale_builtin_services() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-prefers-lemonade");
        paths.ensure()?;
        let stale_custom_server = spawn_models_only_server("not-the-built-in-model")?;
        let lemonade_server = spawn_models_only_server(LEMONADE_ASSISTANT_MODEL_ID)?;

        let mut custom = ManagedServiceRecord::new(
            &paths,
            "svc-custom-qwen",
            "vllm",
            "Qwen/Qwen3.5-4B",
            "Qwen/Qwen3.5-4B",
            "127.0.0.1",
            stale_custom_server.port(),
            "managed",
            124,
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        custom.status = "ready".to_owned();
        custom.write()?;

        let mut lemonade = ManagedServiceRecord::new(
            &paths,
            "svc-lemonade-qwen",
            "lemonade",
            "lemonade-qwen",
            LEMONADE_ASSISTANT_MODEL_ID,
            "127.0.0.1",
            lemonade_server.port(),
            "managed",
            125,
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        lemonade.status = "ready".to_owned();
        lemonade.write()?;

        let selected = select_local_chat_service(&paths, None)?;
        let stale_served = stale_custom_server.stop()?;
        let lemonade_served = lemonade_server.stop()?;
        fs::remove_dir_all(root).ok();

        assert_eq!(selected.service_id, "svc-lemonade-qwen");
        assert_eq!(selected.engine, "lemonade");
        assert_eq!(selected.canonical_model_id, LEMONADE_ASSISTANT_MODEL_ID);
        assert!(stale_served > 0);
        assert!(lemonade_served > 0);
        Ok(())
    }

    #[test]
    fn local_provider_chat_posts_rocm_tools_and_preserves_tool_call() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-chat-tools");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = spawn_local_provider_test_server(
            listener,
            "tiny.gguf",
            move |stream, _request| {
                let body = r#"{"choices":[{"message":{"content":"I will check first.","tool_calls":[{"id":"call-1","type":"function","function":{"name":"examine","arguments":"{}"}}]}}]}"#;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                Ok(())
            },
        );

        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "tiny.gguf",
            "tiny.gguf",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        // Already served inference, so readiness checks read the latch
        // instead of probing this stub for a completion.
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;

        let response = provider_chat(
            &paths,
            "local",
            &ChatRequest {
                model: Some("tiny.gguf".to_owned()),
                messages: vec![ChatMessage {
                    role: "user".to_owned(),
                    content: "check this host".to_owned(),
                }],
                max_tokens: Some(16),
                rocm_tools: true,
                ..Default::default()
            },
        )?;
        let request = server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        assert!(request.contains("\"tools\""));
        assert!(request.contains("\"tool_choice\":\"auto\""));
        assert!(request.contains("\"name\":\"examine\""));
        assert_eq!(response.content, "I will check first.");
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(response.tool_calls[0].name, "examine");
        Ok(())
    }

    #[test]
    fn local_provider_stream_chat_posts_sse_request() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-stream");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = spawn_local_provider_test_server(
            listener,
            "Qwen/Qwen3.5",
            move |stream, _request| {
                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n";
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                Ok(())
            },
        );

        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        // Already served inference, so readiness checks read the latch
        // instead of probing this stub for a completion.
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;

        let events = provider_stream_chat(
            &paths,
            "local",
            &ChatRequest {
                model: Some("Qwen/Qwen3.5".to_owned()),
                messages: vec![
                    ChatMessage {
                        role: "system".to_owned(),
                        content: "Keep answers focused on AMD ROCm.".to_owned(),
                    },
                    ChatMessage {
                        role: "user".to_owned(),
                        content: "hello".to_owned(),
                    },
                ],
                max_tokens: Some(16),
                rocm_tools: false,
                ..Default::default()
            },
        )?;
        let request = server.join().expect("server thread should not panic")?;
        let audit_text = fs::read_to_string(paths.audit_events_path())?;
        let audit = serde_json::from_str::<AuditEventRecord>(audit_text.trim())?;
        fs::remove_dir_all(root).ok();

        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(request.contains("\"stream\":true"));
        assert!(request.contains("ROCm CLI guidance"));
        assert!(request.contains("Keep answers focused on AMD ROCm."));
        assert!(!request.contains("\"role\":\"system\""));
        assert_eq!(audit.category, "provider");
        assert_eq!(audit.actor, "provider:local");
        assert_eq!(audit.action, "stream_chat");
        assert!(audit.message.contains("model=Qwen/Qwen3.5"));
        assert!(audit.message.contains("messages=2"));
        assert_eq!(
            events,
            vec![
                ProviderStreamEvent {
                    content: "hel".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: "lo".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: String::new(),
                    done: true
                }
            ]
        );
        Ok(())
    }

    #[test]
    fn local_provider_stream_callback_receives_event_before_connection_closes() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-live-stream");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let (first_seen_tx, first_seen_rx) = mpsc::channel();
        let server = spawn_local_provider_test_server(
            listener,
            "Qwen/Qwen3.5",
            move |stream, _request| {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                )?;
                write!(
                    stream,
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hel\"}}}}]}}\n\n"
                )?;
                stream.flush()?;
                first_seen_rx
                    .recv_timeout(Duration::from_secs(2))
                    .context("first SSE event was not observed before connection close")?;
                write!(
                    stream,
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"lo\"}}}}]}}\n\ndata: [DONE]\n\n"
                )?;
                stream.flush()?;
                Ok(())
            },
        );

        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        // Already served inference, so readiness checks read the latch
        // instead of probing this stub for a completion.
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;
        let mut events = Vec::new();

        provider_stream_chat_with_callback(
            &paths,
            "local",
            &ChatRequest {
                model: Some("Qwen/Qwen3.5".to_owned()),
                messages: vec![ChatMessage {
                    role: "user".to_owned(),
                    content: "hello".to_owned(),
                }],
                max_tokens: Some(16),
                rocm_tools: false,
                ..Default::default()
            },
            &mut |event| {
                if event.content == "hel" {
                    let _ = first_seen_tx.send(());
                }
                events.push(event);
                Ok(())
            },
        )?;
        let request = server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert_eq!(
            events,
            vec![
                ProviderStreamEvent {
                    content: "hel".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: "lo".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: String::new(),
                    done: true
                }
            ]
        );
        Ok(())
    }

    #[test]
    fn local_provider_stream_chat_decodes_chunked_sse() -> Result<()> {
        let (root, paths) = temp_app_paths("local-provider-chunked-stream");
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server =
            spawn_local_provider_test_server(listener, "Qwen/Qwen3.5", move |stream, _request| {
                write_chunked_sse_head(stream)?;
                let chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"chunk\"}}]}\n\n";
                write!(stream, "{:X}\r\n{}\r\n", chunk.len(), chunk)?;
                let done = "data: [DONE]\n\n";
                write!(stream, "{:X}\r\n{}\r\n0\r\n\r\n", done.len(), done)?;
                stream.flush()?;
                Ok(())
            });

        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        // Already served inference, so readiness checks read the latch
        // instead of probing this stub for a completion.
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;

        let events = provider_stream_chat(
            &paths,
            "local",
            &ChatRequest {
                model: Some("Qwen/Qwen3.5".to_owned()),
                messages: vec![ChatMessage {
                    role: "user".to_owned(),
                    content: "hello".to_owned(),
                }],
                max_tokens: Some(16),
                rocm_tools: false,
                ..Default::default()
            },
        )?;
        let request = server.join().expect("server thread should not panic")?;
        fs::remove_dir_all(root).ok();

        assert!(request.contains("\"stream\":true"));
        assert_eq!(
            events,
            vec![
                ProviderStreamEvent {
                    content: "chunk".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: String::new(),
                    done: true
                }
            ]
        );
        Ok(())
    }

    /// A ready local service whose engine sends one complete chunk of a chunked
    /// streaming chat response and then closes the connection without the
    /// terminating zero chunk — what a crashed, OOM-killed or stopped engine
    /// leaves behind.
    fn ready_service_that_dies_mid_chunked_stream(
        name: &str,
    ) -> Result<(
        crate::test_support::TestRoot,
        AppPaths,
        ManagedServiceRecord,
        thread::JoinHandle<Result<String>>,
    )> {
        ready_service_answering_chat_with(name, answer_then_die_on_a_chunk_boundary)
    }

    /// Sends the chunked SSE head and one content chunk, then returns, which
    /// drops the stream: the client sees EOF on a chunk boundary.
    fn answer_then_die_on_a_chunk_boundary(stream: &mut TcpStream) -> Result<()> {
        write_chunked_sse_head(stream)?;
        let chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"chunk\"}}]}\n\n";
        write!(stream, "{:X}\r\n{}\r\n", chunk.len(), chunk)?;
        stream.flush()?;
        Ok(())
    }

    fn write_chunked_sse_head(stream: &mut TcpStream) -> Result<()> {
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        )?;
        Ok(())
    }

    /// A ready local service whose engine answers the chat request with
    /// `respond` (after answering any `/v1/models` listing itself). Returns the
    /// written record alongside the paths and server thread so a caller can
    /// smoke-test it by its own `service_id`/`endpoint_url` rather than a
    /// fresh model-name lookup.
    fn ready_service_answering_chat_with(
        name: &str,
        mut respond: impl FnMut(&mut TcpStream) -> Result<()> + Send + 'static,
    ) -> Result<(
        crate::test_support::TestRoot,
        AppPaths,
        ManagedServiceRecord,
        thread::JoinHandle<Result<String>>,
    )> {
        let (root, paths) = temp_app_paths(name);
        paths.ensure()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server =
            spawn_local_provider_test_server(listener, "Qwen/Qwen3.5", move |stream, _request| {
                respond(stream)
            });
        let mut ready = ManagedServiceRecord::new(
            &paths,
            "svc-ready",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            123,
            None,
            None,
            None,
        );
        ready.status = "ready".to_owned();
        ready.inference_verified_at_unix_ms = Some(1);
        ready.write()?;
        Ok((root, paths, ready, server))
    }

    /// How long a client may take to notice the closed connection. A spinning
    /// reader never returns, so the bound keeps a regression from hanging the
    /// test run; a fixed reader returns as soon as it reads EOF.
    const TRUNCATED_STREAM_BOUND: Duration = Duration::from_secs(10);

    /// The test server's result, waiting at most `TRUNCATED_STREAM_BOUND` for
    /// it. The server blocks in `accept` with no timeout, so a plain `join`
    /// hangs whenever the client returned without connecting (say, it no
    /// longer resolved the ready service); this turns that into a failure
    /// that names it. The bound only bites in that case: the server returns
    /// as soon as it has written its response, before the client reads EOF.
    fn served_request_within_bound(server: thread::JoinHandle<Result<String>>) -> Result<String> {
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let _ = sender.send(server.join());
        });
        match receiver.recv_timeout(TRUNCATED_STREAM_BOUND) {
            Ok(Ok(served)) => served,
            Ok(Err(_)) => bail!("the test server thread panicked"),
            Err(_) => bail!("the client returned without ever sending the chat request"),
        }
    }

    /// The client thread's result, waiting at most `TRUNCATED_STREAM_BOUND`
    /// for it, and then the server's through [`served_request_within_bound`],
    /// but only when the client returned. A client that never returned
    /// already fails the test, so this does not spend a second bound waiting
    /// on a server it may never have reached.
    fn client_then_server<T>(
        client: &mpsc::Receiver<T>,
        server: thread::JoinHandle<Result<String>>,
    ) -> (Result<T, mpsc::RecvTimeoutError>, Option<Result<String>>) {
        let outcome = client.recv_timeout(TRUNCATED_STREAM_BOUND);
        let served = outcome.is_ok().then(|| served_request_within_bound(server));
        (outcome, served)
    }

    #[test]
    fn local_provider_stream_chat_fails_when_engine_dies_mid_chunked_stream() -> Result<()> {
        let (root, paths, _ready, server) =
            ready_service_that_dies_mid_chunked_stream("local-provider-chunked-truncated")?;
        let client_paths = paths.clone();
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let mut received = Vec::new();
            let result = provider_stream_chat_with_callback(
                &client_paths,
                "local",
                &ChatRequest {
                    model: Some("Qwen/Qwen3.5".to_owned()),
                    messages: vec![ChatMessage {
                        role: "user".to_owned(),
                        content: "hello".to_owned(),
                    }],
                    max_tokens: Some(16),
                    rocm_tools: false,
                    ..Default::default()
                },
                &mut |event| {
                    received.push(event);
                    Ok(())
                },
            );
            let _ = sender.send((result.map_err(|error| format!("{error:#}")), received));
        });
        let (outcome, served) = client_then_server(&receiver, server);
        let audit_text = fs::read_to_string(paths.audit_events_path()).unwrap_or_default();
        fs::remove_dir_all(root).ok();

        // A regressed (spinning) client thread cannot be stopped from here; it
        // keeps spinning until the test binary exits. Under nextest, which CI
        // uses on Linux, that is this test's own process.
        let (result, received) = outcome.map_err(|_| {
            anyhow::anyhow!("chat stream never returned after the engine closed the connection")
        })?;
        served.transpose()?;
        let error = result.expect_err("a stream cut off before its final chunk is not a success");
        assert!(
            error.contains(LOCAL_STREAM_TRUNCATED),
            "unexpected error: {error}"
        );
        // The text that did arrive was delivered, but the stream was never
        // reported finished and no "completed" audit record was written.
        assert_eq!(
            received,
            vec![ProviderStreamEvent {
                content: "chunk".to_owned(),
                done: false
            }]
        );
        assert!(
            !audit_text.contains("stream chat completed"),
            "a truncated stream was audited as completed: {audit_text}"
        );
        Ok(())
    }

    // The `serve_smoke_test` tests below run the real smoke test against a
    // local mock engine over a socket;
    // `serve_smoke_test_fails_and_summary_says_so_when_engine_dies_mid_chunked_stream`
    // also renders the summary from the outcome. What the smoke test detects
    // and what it does not is stated in the docs of `run_smoke_test` and
    // `SmokeOutcome` in serve_summary.rs.
    // `serve_smoke_test_fails_a_dead_launch_even_when_an_older_service_answers_the_same_model`
    // below is the ROCMAI-2055 regression test: routing to the launched
    // service's own `service_id`/`endpoint_url`, rather than a fresh model-name
    // lookup, is what keeps an older ready service sharing that model from
    // masking a dead launch as a pass.

    /// `rocm serve`'s post-launch smoke test is the CLI's streaming consumer. An
    /// engine that dies mid-answer must make the smoke test fail, and the
    /// deployment summary built from that outcome must say so (heading, status
    /// and reason, metrics `n/a`) instead of hanging the command, presenting the
    /// service as ready, or reporting throughput for an answer that never
    /// finished.
    #[test]
    fn serve_smoke_test_fails_and_summary_says_so_when_engine_dies_mid_chunked_stream() -> Result<()>
    {
        // `smoke_outcome_against` also checks the engine side served its
        // request: a failed outcome is also what a smoke test that never reached
        // the engine returns, so that is what makes the assertion below mean
        // "the engine died mid-answer" rather than "nothing happened".
        let smoke = smoke_outcome_against(
            "serve-smoke-chunked-truncated",
            answer_then_die_on_a_chunk_boundary,
        )?;
        // The asserts below do not interpolate the outcome or the rendered
        // summary: `DeploymentSummary` carries an API key field, and echoing it
        // trips CodeQL's `rust/cleartext-logging`.
        let crate::serve_summary::SmokeOutcome::Failed(reason) = smoke.clone() else {
            anyhow::bail!("a stream that died mid-answer was reported as measured");
        };
        // The reason is the provider's own truncation message, not just any text.
        assert!(reason.contains(LOCAL_STREAM_TRUNCATED));
        let (metrics, smoke_failure) = smoke.into_parts();
        let rendered =
            crate::serve_summary::render_summary(&crate::serve_summary::DeploymentSummary {
                engine: "vllm".to_owned(),
                requested_model: "Qwen/Qwen3.5".to_owned(),
                api_model: "Qwen/Qwen3.5".to_owned(),
                chat_endpoint: "http://127.0.0.1:8000/v1/chat/completions".to_owned(),
                anthropic_endpoint: None,
                service_id: "svc-ready".to_owned(),
                status: "ready".to_owned(),
                device: None,
                backend_rocm_version: None,
                already_running: false,
                metrics,
                smoke_failure,
                api_key: None,
                notes: Vec::new(),
                ended_launch: None,
            });
        assert!(rendered.starts_with("Deployment summary (smoke test failed)\n"));
        assert!(rendered.contains("started, smoke test failed"));
        assert!(!rendered.contains("  ready\n"));
        assert!(rendered.contains("time to first token  n/a"));
        assert!(rendered.contains("throughput (approx)  n/a"));
        assert!(rendered.contains(&reason));
        assert!(rendered.contains("`rocm logs --service svc-ready`"));
        Ok(())
    }

    /// Runs the smoke test against a ready service whose engine answers the chat
    /// request with `respond`, and returns the outcome.
    fn smoke_outcome_against(
        name: &str,
        respond: impl FnMut(&mut TcpStream) -> Result<()> + Send + 'static,
    ) -> Result<crate::serve_summary::SmokeOutcome> {
        let (root, paths, ready, server) = ready_service_answering_chat_with(name, respond)?;
        let (sender, receiver) = mpsc::channel();
        let service_id = ready.service_id.clone();
        let endpoint_url = ready.endpoint_url;
        thread::spawn(move || {
            let _ = sender.send(crate::serve_summary::run_smoke_test(
                &paths,
                &service_id,
                &endpoint_url,
                "Qwen/Qwen3.5",
            ));
        });
        let (outcome, served) = client_then_server(&receiver, server);
        fs::remove_dir_all(root).ok();
        let smoke = outcome.map_err(|_| anyhow::anyhow!("the smoke test never returned"))?;
        served.transpose()?;
        Ok(smoke)
    }

    /// ROCMAI-2055 regression: the false pass this guards against needs two
    /// services, both ready and both serving the same model — an older one
    /// with a live engine behind it, and the service the launch just reported,
    /// whose port nothing answers on (the engine died the moment after it
    /// confirmed ready, before this smoke test ran). `run_smoke_test` is given
    /// the *new* service's own `service_id`/`endpoint_url`, exactly as
    /// `serve_cmd.rs` passes `report.service_id`/`report.endpoint_url`, and
    /// must fail rather than quietly answer from the older service that
    /// happens to share its model name.
    ///
    /// Before this fix, `run_smoke_test` took only a model name and resolved
    /// the server to hit via `select_local_chat_service`'s scan of every
    /// managed service (`ready_local_services`, which probes each and drops
    /// any that does not answer). The dead new service fails that probe and is
    /// dropped from the scan entirely, leaving the older live one as the only
    /// remaining candidate with a matching model — so the old routing would
    /// resolve to it and report `Measured`, a false pass on the dead launch.
    /// Routing straight to the launched service's own endpoint, as the fixed
    /// `run_smoke_test` does, never considers the older service at all: the
    /// dead port refuses the connection and the outcome is `Failed`.
    #[test]
    fn serve_smoke_test_fails_a_dead_launch_even_when_an_older_service_answers_the_same_model()
    -> Result<()> {
        let (root, paths) =
            temp_app_paths("serve-smoke-dead-launch-shadowed-by-older-ready-service");
        paths.ensure()?;

        // The older, still-live service: answers its own `/v1/models` listing
        // and has already latched inference-verified, so `ready_local_services`
        // counts it as `Serving` without needing a real completion from it.
        let older_listener = TcpListener::bind("127.0.0.1:0")?;
        let older_port = older_listener.local_addr()?.port();
        let _older_server = spawn_local_provider_test_server(
            older_listener,
            "Qwen/Qwen3.5",
            |stream, _request| {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                )?;
                write!(
                    stream,
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi\"}}}}]}}\n\ndata: [DONE]\n\n"
                )?;
                stream.flush()?;
                Ok(())
            },
        );
        let mut older = ManagedServiceRecord::new(
            &paths,
            "svc-older",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            older_port,
            "managed",
            100,
            None,
            None,
            None,
        );
        older.status = "ready".to_owned();
        older.inference_verified_at_unix_ms = Some(1);
        older.write()?;

        // The just-launched service: a port nothing listens on (bound, then
        // immediately dropped), so any connection to it is refused the way a
        // died-right-after-ready engine's would be.
        let dead_listener = TcpListener::bind("127.0.0.1:0")?;
        let dead_port = dead_listener.local_addr()?.port();
        drop(dead_listener);
        let mut launched = ManagedServiceRecord::new(
            &paths,
            "svc-just-launched",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            dead_port,
            "managed",
            200,
            None,
            None,
            None,
        );
        launched.status = "ready".to_owned();
        launched.write()?;

        let outcome = crate::serve_summary::run_smoke_test(
            &paths,
            &launched.service_id,
            &launched.endpoint_url,
            "Qwen/Qwen3.5",
        );
        fs::remove_dir_all(root).ok();

        assert!(
            matches!(outcome, crate::serve_summary::SmokeOutcome::Failed(_)),
            "a dead just-launched service was smoke-tested as ready, via the \
             older service sharing its model: {outcome:?}"
        );
        Ok(())
    }

    /// Guards `provider_stream_chat_to_service_with_callback`'s own
    /// `.context(...)`-free path to `explain_chat_error` (see the doc comment
    /// above that function): routed through `run_smoke_test`, exactly as `rocm
    /// serve`'s post-launch smoke test calls it, a context-overflow refusal
    /// from the just-launched service must still come back as the
    /// plain-language sentence rather than the raw status line, so the user
    /// reads a `smoke test failed` note they can act on instead of an opaque
    /// `400 Bad Request`.
    #[test]
    fn serve_smoke_test_explains_a_context_overflow_refusal_from_the_launched_service() -> Result<()>
    {
        let smoke = smoke_outcome_against(
            "serve-smoke-context-overflow",
            |stream: &mut TcpStream| {
                write!(
                    stream,
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    LOCAL_CONTEXT_OVERFLOW_BODY.len(),
                    LOCAL_CONTEXT_OVERFLOW_BODY
                )?;
                Ok(())
            },
        )?;
        let crate::serve_summary::SmokeOutcome::Failed(reason) = smoke else {
            anyhow::bail!(
                "a context-overflow refusal from the launched service was reported as measured"
            );
        };
        assert!(
            reason.starts_with("This request is larger than the model's context window"),
            "the smoke test's own call site must still explain an overflow refusal, not report \
             its status line: {reason}"
        );
        Ok(())
    }

    /// A chat request that completes without error is not a failed smoke test
    /// just because no `content` token arrived: a reasoning model can spend its
    /// small token budget on `reasoning_content` first, and the readiness probe
    /// (`openai_chat_completion_probe`) already treats such a server as serving.
    /// The metrics stay empty (`n/a`) and no failure is recorded.
    #[test]
    fn serve_smoke_test_is_not_a_failure_when_a_complete_stream_carries_no_content() -> Result<()> {
        for (name, body) in [
            (
                "serve-smoke-reasoning-only",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\ndata: [DONE]\n\n",
            ),
            ("serve-smoke-done-only", "data: [DONE]\n\n"),
        ] {
            let smoke = smoke_outcome_against(name, move |stream| {
                write_chunked_sse_head(stream)?;
                write!(stream, "{:X}\r\n{}\r\n0\r\n\r\n", body.len(), body)?;
                stream.flush()?;
                Ok(())
            })?;
            assert!(
                smoke
                    == crate::serve_summary::SmokeOutcome::Measured(
                        crate::serve_summary::SmokeMetrics::default()
                    ),
                "a complete stream with no content token was not a measured, empty outcome"
            );
            let (metrics, smoke_failure) = smoke.into_parts();
            assert!(smoke_failure.is_none());
            assert!(metrics == crate::serve_summary::SmokeMetrics::default());
        }
        Ok(())
    }

    /// The reason in the summary is built from the engine's own words (here its
    /// HTTP status line), so it must reach the terminal as one clean line: no
    /// escape sequence, no control or format character, but still the status.
    #[test]
    fn serve_smoke_test_failure_reason_carries_no_terminal_control_sequences() -> Result<()> {
        let smoke = smoke_outcome_against("serve-smoke-hostile-status", |stream| {
            write!(
                stream,
                "HTTP/1.1 500 \u{1b}[31mBoom\u{7}\u{202e}x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )?;
            stream.flush()?;
            Ok(())
        })?;
        let crate::serve_summary::SmokeOutcome::Failed(reason) = smoke else {
            anyhow::bail!("an HTTP 500 was not reported as a failure");
        };
        assert!(reason.contains("500"));
        assert!(reason.contains("Boom"));
        assert!(
            !reason
                .chars()
                .any(rocm_core::terminal::is_control_or_format),
            "the failure reason still carries a control or format character"
        );
        Ok(())
    }

    /// An engine that dies *inside* a chunk leaves an error with a cause chain
    /// (the truncation message wrapping the failed read). The summary's reason
    /// must keep the cause, not just the outermost message.
    #[test]
    fn serve_smoke_test_failure_reason_keeps_the_cause_chain() -> Result<()> {
        let smoke = smoke_outcome_against("serve-smoke-dies-inside-chunk", |stream| {
            write_chunked_sse_head(stream)?;
            // Promise 0x64 bytes, send three, close.
            write!(stream, "64\r\nabc")?;
            stream.flush()?;
            Ok(())
        })?;
        let crate::serve_summary::SmokeOutcome::Failed(reason) = smoke else {
            anyhow::bail!("an engine that died inside a chunk was not reported as a failure");
        };
        assert!(reason.contains(LOCAL_STREAM_TRUNCATED));
        assert!(
            reason.contains("failed to read local provider SSE body"),
            "the reason lost the cause behind the truncation message"
        );
        Ok(())
    }

    /// Any HTTP error status from the engine is a failed smoke test, with the
    /// status in the reason: the check is stricter than the readiness probe's
    /// "anything below 500", so a 4xx fails here too.
    #[test]
    fn serve_smoke_test_fails_on_any_non_200_status() -> Result<()> {
        for (name, status_line, code) in [
            ("serve-smoke-http-500", "500 Internal Server Error", "500"),
            ("serve-smoke-http-401", "401 Unauthorized", "401"),
            ("serve-smoke-http-404", "404 Not Found", "404"),
        ] {
            let smoke = smoke_outcome_against(name, move |stream| {
                write!(
                    stream,
                    "HTTP/1.1 {status_line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )?;
                stream.flush()?;
                Ok(())
            })?;
            let crate::serve_summary::SmokeOutcome::Failed(reason) = smoke else {
                anyhow::bail!("an HTTP error status was not reported as a failure");
            };
            assert!(reason.contains(code), "the reason lost the status code");
        }
        Ok(())
    }

    /// An engine that reports a failure in-band, as a `data:` error payload in a
    /// 200 stream followed by `[DONE]`, must fail the smoke test with the
    /// engine's own message, whether it comes before or after content tokens.
    /// Pins `run_smoke_test`'s doc comment and `parse_openai_sse_line`.
    #[test]
    fn serve_smoke_test_fails_on_an_in_band_error_payload_in_a_200_stream() -> Result<()> {
        for (name, body) in [
            (
                "serve-smoke-in-band-error",
                "data: {\"error\":{\"message\":\"CUDA out of memory\",\"type\":\"InternalServerError\"}}\n\ndata: [DONE]\n\n",
            ),
            (
                "serve-smoke-in-band-error-after-content",
                "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"object\":\"error\",\"message\":\"CUDA out of memory\"}\n\ndata: [DONE]\n\n",
            ),
        ] {
            let smoke = smoke_outcome_against(name, move |stream| {
                write_chunked_sse_head(stream)?;
                write!(stream, "{:X}\r\n{}\r\n0\r\n\r\n", body.len(), body)?;
                stream.flush()?;
                Ok(())
            })?;
            let crate::serve_summary::SmokeOutcome::Failed(reason) = smoke else {
                anyhow::bail!("{name}: an in-band error payload was reported as measured");
            };
            assert!(
                reason.contains("CUDA out of memory"),
                "{name}: the reason dropped the engine's message"
            );
        }
        Ok(())
    }

    /// A close-delimited stream (no chunking, no `Content-Length`) that ends
    /// after some tokens is deliberately `Measured`: it has no framing to cut
    /// short, so a clean close is indistinguishable from completion (see
    /// `read_close_delimited_sse_body`). Pins `run_smoke_test`'s doc comment.
    #[test]
    fn serve_smoke_test_measures_a_close_delimited_stream_cut_after_a_token() -> Result<()> {
        let smoke = smoke_outcome_against("serve-smoke-close-delimited", |stream| {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )?;
            write!(
                stream,
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi\"}}}}]}}\n\n"
            )?;
            stream.flush()?;
            Ok(())
        })?;
        let crate::serve_summary::SmokeOutcome::Measured(metrics) = smoke else {
            anyhow::bail!("a close-delimited stream cut after a token was reported as failed");
        };
        assert!(metrics.ttft.is_some());
        Ok(())
    }

    #[test]
    fn remote_openai_stream_chat_uses_live_sse() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let (first_seen_tx, first_seen_rx) = mpsc::channel();
        let server = thread::spawn(move || -> Result<String> {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
            let mut request_bytes = Vec::new();
            let mut buffer = [0_u8; 1024];
            loop {
                let read = stream.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                request_bytes.extend_from_slice(&buffer[..read]);
                let request = String::from_utf8_lossy(&request_bytes);
                if request_complete(&request) {
                    break;
                }
            }
            let request = String::from_utf8_lossy(&request_bytes).into_owned();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )?;
            write!(
                stream,
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hel\"}}}}]}}\n\n"
            )?;
            stream.flush()?;
            first_seen_rx
                .recv_timeout(Duration::from_secs(2))
                .context("first remote OpenAI SSE event was not observed before close")?;
            write!(
                stream,
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"lo\"}}}}]}}\n\ndata: [DONE]\n\n"
            )?;
            stream.flush()?;
            Ok(request)
        });

        let endpoint = format!("http://127.0.0.1:{port}/openai-stream");
        let chat_request = ChatRequest {
            model: None,
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            }],
            max_tokens: Some(16),
            rocm_tools: false,
            ..Default::default()
        };
        let body = openai_stream_chat_request_body("gpt-test", &chat_request);
        let mut events = Vec::new();

        {
            let mut on_event = |event: ProviderStreamEvent| {
                if event.content == "hel" {
                    let _ = first_seen_tx.send(());
                }
                events.push(event);
                Ok(())
            };
            let mut emitter = OpenAiSseEmitter::new(&mut on_event);
            stream_json_with_headers(
                &endpoint,
                &[
                    ("Authorization", "Bearer test-openai-key".to_owned()),
                    ("Content-Type", "application/json".to_owned()),
                    ("Accept", "text/event-stream".to_owned()),
                ],
                &body,
                &mut emitter,
            )?;
            emitter.finish()?;
        }
        let request = server.join().expect("server thread should not panic")?;

        assert!(request.starts_with("POST /openai-stream HTTP/1.1"));
        assert!(request.contains("\"stream\":true"));
        assert!(request.contains("\"model\":\"gpt-test\""));
        assert_eq!(
            events,
            vec![
                ProviderStreamEvent {
                    content: "hel".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: "lo".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: String::new(),
                    done: true
                }
            ]
        );
        Ok(())
    }

    #[test]
    fn remote_anthropic_stream_chat_uses_live_sse() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let (first_seen_tx, first_seen_rx) = mpsc::channel();
        let server = thread::spawn(move || -> Result<String> {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
            let mut request_bytes = Vec::new();
            let mut buffer = [0_u8; 1024];
            loop {
                let read = stream.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                request_bytes.extend_from_slice(&buffer[..read]);
                let request = String::from_utf8_lossy(&request_bytes);
                if request_complete(&request) {
                    break;
                }
            }
            let request = String::from_utf8_lossy(&request_bytes).into_owned();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )?;
            write!(
                stream,
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"hel\"}}}}\n\n"
            )?;
            stream.flush()?;
            first_seen_rx
                .recv_timeout(Duration::from_secs(2))
                .context("first remote Anthropic SSE event was not observed before close")?;
            write!(
                stream,
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"lo\"}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
            )?;
            stream.flush()?;
            Ok(request)
        });

        let endpoint = format!("http://127.0.0.1:{port}/anthropic-stream");
        let chat_request = ChatRequest {
            model: None,
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            }],
            max_tokens: Some(16),
            rocm_tools: false,
            ..Default::default()
        };
        let body = anthropic_stream_chat_request_body("claude-test", &chat_request);
        let mut events = Vec::new();

        {
            let mut on_event = |event: ProviderStreamEvent| {
                if event.content == "hel" {
                    let _ = first_seen_tx.send(());
                }
                events.push(event);
                Ok(())
            };
            let mut emitter = AnthropicSseEmitter::new(&mut on_event);
            stream_json_with_headers(
                &endpoint,
                &[
                    ("x-api-key", "test-anthropic-key".to_owned()),
                    ("anthropic-version", "2023-06-01".to_owned()),
                    ("Content-Type", "application/json".to_owned()),
                    ("Accept", "text/event-stream".to_owned()),
                ],
                &body,
                &mut emitter,
            )?;
            emitter.finish()?;
        }
        let request = server.join().expect("server thread should not panic")?;

        assert!(request.starts_with("POST /anthropic-stream HTTP/1.1"));
        assert!(request.contains("\"stream\":true"));
        assert!(request.contains("\"model\":\"claude-test\""));
        assert!(request.contains("anthropic-version: 2023-06-01"));
        assert_eq!(
            events,
            vec![
                ProviderStreamEvent {
                    content: "hel".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: "lo".to_owned(),
                    done: false
                },
                ProviderStreamEvent {
                    content: String::new(),
                    done: true
                }
            ]
        );
        Ok(())
    }

    pub(crate) struct ModelsOnlyServer {
        port: u16,
        stop_tx: mpsc::Sender<()>,
        handle: thread::JoinHandle<Result<usize>>,
    }

    impl ModelsOnlyServer {
        pub(crate) fn port(&self) -> u16 {
            self.port
        }

        pub(crate) fn stop(self) -> Result<usize> {
            let _ = self.stop_tx.send(());
            match self.handle.join() {
                Ok(result) => result,
                Err(_) => bail!("models server thread panicked"),
            }
        }
    }

    fn spawn_models_only_server(model_id: impl Into<String>) -> Result<ModelsOnlyServer> {
        spawn_models_server_answering(model_id, usize::MAX)
    }

    /// A server that lists `model_id` on `GET /v1/models` the first
    /// `models_answers` times and answers 404 after that, so a service backed
    /// by it is ready to one readiness scan and gone for the next.
    ///
    /// One answer per scan holds because
    /// `rocm_core::endpoint_readiness::managed_service_endpoint_readiness`
    /// sends one listing `GET` per service per scan, and its chat probe
    /// (`openai_chat_completion_probe`) counts this server's 404 on the `POST`
    /// as serving (any status below 500). That is the count for a chat without
    /// `--tools`; with `--tools`, `chat::turn::local_assistant_service_ready_for_chat`
    /// probes once more first.
    pub(crate) fn spawn_models_server_answering(
        model_id: impl Into<String>,
        models_answers: usize,
    ) -> Result<ModelsOnlyServer> {
        let model_id = model_id.into();
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        let (stop_tx, stop_rx) = mpsc::channel();
        let handle = thread::spawn(move || -> Result<usize> {
            let mut served = 0;
            let mut models_answered = 0;
            loop {
                if stop_rx.try_recv().is_ok() {
                    return Ok(served);
                }
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        // The listener is non-blocking so the accept loop can
                        // poll for the stop signal, but on Windows the accepted
                        // socket inherits that mode and the read below then
                        // fails with WSAEWOULDBLOCK instead of waiting for the
                        // request. Put the connection back into blocking mode;
                        // the read timeout is what bounds it.
                        stream.set_nonblocking(false)?;
                        stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                        let request = read_http_request(&mut stream)?;
                        if request.starts_with("GET /v1/models ")
                            && models_answered < models_answers
                        {
                            models_answered += 1;
                            write_models_response(&mut stream, &model_id)?;
                        } else {
                            write_not_found_response(&mut stream)?;
                        }
                        served += 1;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => return Err(error).context("models server accept failed"),
                }
            }
        });
        Ok(ModelsOnlyServer {
            port,
            stop_tx,
            handle,
        })
    }

    fn spawn_local_provider_test_server<F>(
        listener: TcpListener,
        model_id: impl Into<String>,
        mut responder: F,
    ) -> thread::JoinHandle<Result<String>>
    where
        F: FnMut(&mut TcpStream, &str) -> Result<()> + Send + 'static,
    {
        let model_id = model_id.into();
        thread::spawn(move || -> Result<String> {
            loop {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let request = read_http_request(&mut stream)?;
                if request.starts_with("GET /v1/models ") {
                    write_models_response(&mut stream, &model_id)?;
                    continue;
                }
                responder(&mut stream, &request)?;
                return Ok(request);
            }
        })
    }

    fn read_http_request(stream: &mut TcpStream) -> Result<String> {
        let mut request_bytes = Vec::new();
        let mut buffer = [0_u8; 1024];
        loop {
            let read = stream.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            request_bytes.extend_from_slice(&buffer[..read]);
            let request = String::from_utf8_lossy(&request_bytes);
            if request_complete(&request) {
                break;
            }
        }
        Ok(String::from_utf8_lossy(&request_bytes).into_owned())
    }

    fn write_models_response(stream: &mut TcpStream, model_id: &str) -> Result<()> {
        let body = serde_json::json!({ "data": [{ "id": model_id }] }).to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )?;
        Ok(())
    }

    fn write_not_found_response(stream: &mut TcpStream) -> Result<()> {
        let body = r#"{"error":"not found"}"#;
        write!(
            stream,
            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )?;
        Ok(())
    }

    fn request_complete(request: &str) -> bool {
        let Some((headers, body)) = request.split_once("\r\n\r\n") else {
            return false;
        };
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (key, value) = line.split_once(':')?;
                key.eq_ignore_ascii_case("Content-Length")
                    .then(|| value.trim())
            })
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        body.len() >= content_length
    }

    fn temp_app_paths(name: &str) -> (crate::test_support::TestRoot, AppPaths) {
        let root = crate::test_support::TestRoot::new(&format!("rocm-provider-{name}"));
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        (root, paths)
    }

    #[test]
    fn temp_app_paths_gives_each_call_its_own_root_even_for_one_label() {
        crate::test_support::assert_each_call_gets_its_own_root(|| temp_app_paths("same-label").0);
    }
}
