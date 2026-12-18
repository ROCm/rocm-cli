// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Chat-backend construction, detection, and persistence.
//!
//! The provider→agent factory ([`build_chat_agent`]), the local-engine probe
//! ([`detect_local_chat`] + [`fetch_first_model`]), the liveness question asked
//! of an endpoint already in use ([`endpoint_answers`]), and the config
//! persistence for an accepted endpoint ([`persist_chat_endpoint`] +
//! [`config_with_chat`]).
//!
//! The `/v1/models` request behind both the liveness question and the model
//! discovery never follows redirects: a 3xx is an answer like any other, and following one is
//! the one way a request aimed at loopback could leave this machine.
//!
//! The one reducer method here, [`AppState::set_chat_config`], lives with the
//! rest of the chat-backend resolution group it configures.

use tokio::sync::mpsc;

use super::{AppState, ChatConsent, ChatProvider, ResolvedArgs};
use crate::client::ClientMsg;

/// OpenAI default base URL when the `Openai` provider is selected.
const OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
/// Default OpenAI model when none is configured via `chat_model`.
const OPENAI_DEFAULT_MODEL: &str = "gpt-5";

impl AppState {
    /// Install the resolved chat endpoint and set the initial consent state.
    /// `None` → `Unavailable`; `Some` → `Accepted` when pre-consented (e.g.
    /// `--chat-yes`), otherwise `Pending` (the one-time in-TUI prompt).
    pub fn set_chat_config(&mut self, llm: Option<crate::llm::LlmConfig>, pre_consent: bool) {
        self.chat_consent = match (&llm, pre_consent) {
            (None, _) => ChatConsent::Unavailable,
            (Some(_), true) => ChatConsent::Accepted,
            (Some(_), false) => ChatConsent::Pending,
        };
        self.chat_llm = llm;
        // A new endpoint has its own liveness history; carrying the old latch
        // over would report the new one stopped before it is seen. The
        // registry's last *opinion* goes with the latch: it was about the old
        // port, and `refresh_chat_endpoint_health` compares the new port's live
        // state against it to decide whether the registry changed its mind.
        self.chat_endpoint_managed = false;
        self.chat_endpoint_registered = None;
        self.forget_chat_probe();
    }
}

/// Construct the chat backend for an explicitly-selected provider (Phase 8).
///
/// Construction only — NO network I/O happens here (rig clients defer the
/// request to `complete()`). Handles ONLY `Openai` and `Anthropic`; `Local`
/// returns `None` because its build (auto-detect probe → Rig/ChatGPT) is owned
/// by `event_loop`'s inline path and can't be reproduced from `ResolvedArgs`
/// alone. Keys come from `ResolvedArgs` (in-process seam), never argv. `None`
/// signals "couldn't build" (e.g. a missing key) so the caller surfaces an
/// actionable error turn instead of switching to a dead backend.
pub(super) fn build_chat_agent(
    provider: ChatProvider,
    args: &ResolvedArgs,
    executor: Option<crate::tool_exec::SharedRocmToolExecutor>,
    approval_tx: mpsc::UnboundedSender<ClientMsg>,
) -> Option<std::sync::Arc<dyn crate::agent::AgentClient>> {
    match provider {
        // Local is rebuilt by the caller's inline path (it needs the live probe).
        ChatProvider::Local => None,
        ChatProvider::Openai => {
            // Require a real key. Without this, `RigAgentClient::new` falls back to
            // a dummy `sk-no-key` bearer and still builds, so the switch reports
            // success and then 401s at request time. Returning `None` here makes
            // the caller surface an actionable error and stay on the current
            // backend instead of switching to a dead one.
            let api_key = args.chat_api_key.clone().filter(|k| !k.trim().is_empty())?;
            let cfg = crate::llm::LlmConfig {
                base_url: OPENAI_BASE_URL.to_string(),
                model: args
                    .chat_model
                    .clone()
                    .filter(|m| !m.is_empty())
                    .unwrap_or_else(|| OPENAI_DEFAULT_MODEL.to_string()),
                // Configured, or OpenAI's own real default — never a stand-in.
                model_named: true,
                api_key: Some(api_key),
                auth_header: None,
            };
            crate::agent::RigAgentClient::new(
                cfg,
                args.inference_params(),
                executor,
                Some(approval_tx),
            )
            .ok()
            .map(|c| c.with_preamble(args.chat_system_prompt.clone()))
            .map(|c| std::sync::Arc::new(c) as std::sync::Arc<dyn crate::agent::AgentClient>)
        }
        ChatProvider::Anthropic => {
            // Leave base_url empty → the Anthropic backend uses rig's default
            // host. model "" → CLAUDE_SONNET_4_6 (resolved inside the backend).
            let cfg = crate::llm::LlmConfig {
                base_url: String::new(),
                model: args.chat_model.clone().unwrap_or_default(),
                // Inert on this path: the Anthropic backend reads neither this
                // nor `model`'s emptiness, resolving its own default and
                // reporting it as named. Set truthfully anyway, so a future
                // refactor that does read it does not inherit a wrong value.
                model_named: true,
                api_key: args.anthropic_api_key.clone(),
                auth_header: None,
            };
            crate::agent::AnthropicAgentClient::new(
                cfg,
                args.inference_params(),
                executor,
                Some(approval_tx),
            )
            .ok()
            .map(|c| c.with_preamble(args.chat_system_prompt.clone()))
            .map(|c| std::sync::Arc::new(c) as std::sync::Arc<dyn crate::agent::AgentClient>)
        }
    }
}

/// Build the live agent for a `Local` (inline-detected) `LlmConfig`.
///
/// The single construction path for the local backend, shared by the event
/// loop's startup build and its endpoint-rebuild drain so any change to how a
/// local agent is constructed lives in exactly one place. Construction only —
/// no network I/O. Returns the [`AgentError`](crate::agent::AgentError) so the
/// caller can either discard it (`.ok()` at startup) or surface it as an error
/// turn (the rebuild drain).
///
/// `system_prompt` is the bin-composed, host-grounded prompt from
/// `ResolvedArgs`; `None` (demo/replay/mock) keeps the agent's default preamble.
/// Both call sites must pass it — the rebuild drain included, or accepting the
/// detected local endpoint would silently drop the grounding mid-session.
pub(super) fn build_local_agent(
    cfg: crate::llm::LlmConfig,
    params: crate::agent::InferenceParams,
    executor: Option<crate::tool_exec::SharedRocmToolExecutor>,
    approval_tx: mpsc::UnboundedSender<ClientMsg>,
    system_prompt: Option<String>,
) -> Result<std::sync::Arc<dyn crate::agent::AgentClient>, crate::agent::AgentError> {
    crate::agent::RigAgentClient::new(cfg, params, executor, Some(approval_tx))
        .map(|c| c.with_preamble(system_prompt))
        .map(|c| std::sync::Arc::new(c) as std::sync::Arc<dyn crate::agent::AgentClient>)
}

/// Local engines that expose an OpenAI-compatible `/v1` surface the dash chat
/// can talk to directly. A managed service running one of these is a valid
/// auto-detected chat endpoint regardless of which port it bound.
const OPENAI_COMPATIBLE_ENGINES: &[&str] = &["vllm", "lemonade", "aim"];

/// A managed-service endpoint the dash chat can route to, picked from the
/// read-only `services` tool payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ManagedChatEndpoint {
    /// `endpoint_url` from the registry — already includes the `/v1` suffix.
    pub base_url: String,
    /// The service's model id (`canonical_model_id`, then `model_ref`), if any.
    pub model: Option<String>,
}

/// Pick the best **ready**, OpenAI-compatible managed-service endpoint from the
/// `services` tool's JSON envelope (`structuredContent.services`).
///
/// "Ready" mirrors the bin's own HTTP readiness check (what `rocm services`
/// reports), so a selected endpoint has been verified to actually serve. Among
/// ready candidates the most recently created wins. Pure — no I/O; the anchor
/// for the port-detection unit tests.
pub(crate) fn pick_managed_chat_endpoint(
    services_result: &serde_json::Value,
) -> Option<ManagedChatEndpoint> {
    let services = services_result
        .get("structuredContent")
        .and_then(|s| s.get("services"))
        .and_then(serde_json::Value::as_array)?;

    let mut best: Option<(&serde_json::Value, u64)> = None;
    for record in services {
        let engine = record
            .get("engine")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        if !OPENAI_COMPATIBLE_ENGINES
            .iter()
            .any(|known| engine.eq_ignore_ascii_case(known))
        {
            continue;
        }
        let ready = record
            .get("status")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("ready"));
        if !ready {
            continue;
        }
        let endpoint_present = record
            .get("endpoint_url")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|e| !e.is_empty());
        if !endpoint_present {
            continue;
        }
        let created = record
            .get("created_at_unix_ms")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        if best
            .as_ref()
            .is_none_or(|(_, best_created)| created >= *best_created)
        {
            best = Some((record, created));
        }
    }

    let (record, _) = best?;
    let base_url = record
        .get("endpoint_url")
        .and_then(serde_json::Value::as_str)?
        .to_string();
    let model = record
        .get("canonical_model_id")
        .and_then(serde_json::Value::as_str)
        .filter(|m| !m.is_empty())
        .or_else(|| {
            record
                .get("model_ref")
                .and_then(serde_json::Value::as_str)
                .filter(|m| !m.is_empty())
        })
        .map(str::to_string);
    Some(ManagedChatEndpoint { base_url, model })
}

/// Query the bin's read-only `services` tool and, if a ready OpenAI-compatible
/// managed service exists, return its endpoint as an [`LlmConfig`].
///
/// This is how the dash learns the *actual* port it launched an engine on (e.g.
/// a tool-launched vLLM on a non-default port) instead of guessing the
/// well-known defaults. The seam call is blocking, so it runs off the reactor.
/// A best-effort `/v1/models` fetch both confirms the endpoint is live and
/// supplies the served model id; on fetch failure the registry-reported model
/// is used (the service was already readiness-verified by the bin).
pub(super) async fn detect_managed_chat(
    executor: Option<crate::tool_exec::SharedRocmToolExecutor>,
) -> Option<crate::llm::LlmConfig> {
    let executor = executor?;
    let outcome =
        tokio::task::spawn_blocking(move || executor.execute("services", &serde_json::json!({})))
            .await
            .ok()?;
    let crate::tool_exec::RocmToolOutcome::Result(value) = outcome else {
        return None;
    };
    let picked = pick_managed_chat_endpoint(&value)?;
    managed_chat_config(&picked).await
}

/// The [`LlmConfig`] for a picked managed endpoint.
///
/// The model is the one the service was launched with whenever `/v1/models`
/// lists it, not the first id listed: Lemonade lists every downloaded model, so
/// the first id can be a different one, and requesting it makes Lemonade evict
/// the served model and load that one with its own default context window
/// (4096 tokens on an integrated GPU, smaller than the chat prompt). Only when
/// the registry's model is not listed does the first listed id stand in, and
/// when the fetch fails the registry's model is used as-is.
async fn managed_chat_config(picked: &ManagedChatEndpoint) -> Option<crate::llm::LlmConfig> {
    let served = fetch_models_json(&picked.base_url)
        .await
        .and_then(|models| crate::llm::pick_served_model(&models, picked.model.as_deref()));
    served
        .or_else(|| picked.model.clone())
        .map(|model| crate::llm::detected_llm_config(&picked.base_url, Some(&model)))
}

/// Probe for a local chat engine, returning a ready [`LlmConfig`] or `None`.
///
/// Registry-first: an engine we launched ourselves (known via the managed-
/// services registry, on whatever port it bound) takes priority over the
/// well-known default ports. Falls back to the TCP probe of the well-known
/// Lemonade/vLLM endpoints when no managed service is available.
pub(super) async fn detect_local_chat(
    executor: Option<crate::tool_exec::SharedRocmToolExecutor>,
) -> Option<crate::llm::LlmConfig> {
    detect_local_chat_with_probe(executor, crate::llm::detect_local_endpoint).await
}

/// Same as [`detect_local_chat`], but with the well-known-port probe passed
/// in rather than hard-coded, so a test can substitute a deterministic probe
/// instead of depending on the real well-known ports being free on the
/// machine running the test.
async fn detect_local_chat_with_probe(
    executor: Option<crate::tool_exec::SharedRocmToolExecutor>,
    probe: impl Fn() -> Option<&'static str> + Send + 'static,
) -> Option<crate::llm::LlmConfig> {
    if let Some(cfg) = detect_managed_chat(executor).await {
        return Some(cfg);
    }

    // TCP probe is blocking; keep it off the async reactor.
    let base = tokio::task::spawn_blocking(probe).await.ok().flatten()?;

    // Best-effort model query; fall back to the neutral default on any failure.
    //
    // This stays on `fetch_first_model` where `managed_chat_config` prefers the
    // served model via `crate::llm::pick_served_model`, because that preference
    // needs a model to prefer and there is none here: this branch is reached only
    // when `detect_managed_chat` found no managed service, so nothing records what
    // the server on this well-known port was launched with. Recovering it would
    // mean asking the server what it has loaded rather than what it lists, which
    // is per-engine; for Lemonade `rocm_dash_collectors::lemonade::LemonadeHealth`
    // already parses that, but nothing here identifies which engine answered the
    // probe, so wiring it in needs an engine-identification step this does not have.
    // `None` here is the endpoint declining to say what it serves, which the
    // config records rather than papering over with the stand-in.
    let model = fetch_first_model(base).await;
    Some(crate::llm::detected_llm_config(base, model.as_deref()))
}

/// Whether startup should run the local-engine auto-detection swap.
///
/// Detection produces a keyless [`crate::llm::detected_llm_config`], so it may
/// only fire when the user configured NO endpoint (URL/env URL) AND NO api key
/// — otherwise the swap would silently drop a configured credential and 401 at
/// request time. Pure; the anchor for the startup-gate unit test.
pub(super) const fn should_detect_local_chat(
    chat_url: Option<&str>,
    chat_env_url: Option<&str>,
    chat_api_key: Option<&str>,
) -> bool {
    chat_url.is_none() && chat_env_url.is_none() && chat_api_key.is_none()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StartupChatOutcome {
    Local,
    OAuth,
    Configured,
}

/// Select the startup backend path after optional local detection.
///
/// A successful detection is already reachable. A detection miss means the
/// well-known endpoints were exhausted and startup should proceed to OAuth.
/// When detection was gated off, the configured target still needs its normal
/// liveness probe before backend construction.
pub(super) const fn startup_chat_outcome(
    detection_ran: bool,
    detected: bool,
) -> StartupChatOutcome {
    match (detection_ran, detected) {
        (_, true) => StartupChatOutcome::Local,
        (true, false) => StartupChatOutcome::OAuth,
        (false, false) => StartupChatOutcome::Configured,
    }
}

/// Persist an accepted local endpoint to the user's `config.toml`: load the
/// existing config (or defaults), set `tui.chat_url`/`tui.chat_model`, and write
/// it back. Best-effort — returns a human error string on failure.
///
/// Uses [`default_config_path`] (a `--config` override is not honored by this
/// in-TUI save; that's a documented limitation). All I/O lives here.
pub(super) fn persist_chat_endpoint(
    base_url: &str,
    model: &str,
) -> Result<std::path::PathBuf, String> {
    use rocm_dash_core::config::{Config, default_config_path};
    let path = default_config_path().ok_or_else(|| "no config path available".to_string())?;
    let cfg = Config::load(&path).unwrap_or_default();
    let next = config_with_chat(cfg, base_url, model);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let toml = toml::to_string_pretty(&next).map_err(|e| e.to_string())?;
    std::fs::write(&path, toml).map_err(|e| e.to_string())?;
    Ok(path)
}

/// Pure immutable transform: return a copy of `cfg` with the chat endpoint set
/// to a local engine (base_url + model), clearing any gateway auth header since
/// local engines need none.
pub(super) fn config_with_chat(
    mut cfg: rocm_dash_core::config::Config,
    base_url: &str,
    model: &str,
) -> rocm_dash_core::config::Config {
    cfg.tui.chat_url = Some(base_url.to_string());
    cfg.tui.chat_model = Some(model.to_string());
    cfg.tui.chat_auth_header = None;
    cfg
}

/// Fold a `/v1/models`-discovered model id into a resolved [`LlmConfig`].
///
/// Only overrides when the user did **not** configure a model explicitly (so the
/// resolver filled in the neutral `DEFAULT_CHAT_MODEL` placeholder). An explicit
/// `--chat-model`/config value always wins; a failed discovery (`None`) leaves
/// the placeholder in place so endpoints that ignore the model field keep
/// working. Pure — the unit-test anchor for the startup model-discovery wiring.
pub(super) fn with_discovered_model(
    mut llm: crate::llm::LlmConfig,
    explicit_model: Option<&str>,
    discovered: Option<String>,
) -> crate::llm::LlmConfig {
    if explicit_model.is_none()
        && let Some(model) = discovered
    {
        llm.model = model;
        // The endpoint named it, even though no flag did.
        llm.model_named = true;
    }
    llm
}

/// How long a `/v1/models` request waits before the endpoint counts as silent.
///
/// Visible to `chat_state`, which asserts it is shorter than `ENDPOINT_RECHECK`
/// — the recheck drops the in-flight latch on the strength of that ordering.
pub(super) const MODELS_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// GET `{base}/models`, or `None` when nothing answered.
///
/// `None` means the request never produced a response at all — a refused
/// connection, an unresolvable host, a timeout. Any HTTP reply, whatever its
/// status, is `Some`.
///
/// Only the refused connection is covered by a test, and deliberately: it is
/// the case the liveness work exists for (a stopped model's port stops
/// accepting), and it is the one reachable hermetically. A timeout test would
/// have to wait out [`MODELS_TIMEOUT`] or grow an injectable deadline on this
/// path, and a resolver failure cannot be provoked without depending on what
/// the host's DNS does with a name. All three reach `None` through the same
/// single `.ok()` on `send`, so they are one branch here, not three.
///
/// Redirects are **not** followed, which is what makes "any HTTP reply counts"
/// true of a 3xx as well. Under the default policy the client resolves or fails
/// the whole chain before this function sees an outcome, so an endpoint that
/// answered with a redirect to something unreachable would be reported silent,
/// and a 200 at the far end would be reported as *this* endpoint answering when
/// it did not. The reach matters more than either: every caller is scoped to
/// loopback precisely so the dashboard never puts unsolicited traffic on
/// somebody else's server, and a redirect is the one reply that can take the
/// request off this machine — offered, in the case this code is written for, by
/// whatever process took the port over after the model stopped.
async fn get_models(base_url: &str) -> Option<reqwest::Response> {
    // `.trim()` before the slashes, to match `parse_host_port`/`is_http_endpoint`
    // in `llm.rs`, which trim internally. Those decide whether this endpoint may
    // be probed at all, so a `base_url` carrying accidental whitespace would
    // otherwise clear the loopback gate on its trimmed form and then build the
    // request from the untrimmed one.
    let authority = base_url.trim().trim_end_matches('/');
    // The scheme default has to be applied here as well, for the same reason: the
    // gate reads a missing scheme as HTTP (`parse_host_port` defaults it, and
    // `is_http_endpoint` documents `127.0.0.1:8000/v1` as checked rather than
    // exempted), so that form clears the gate and arrives here. `Url::parse` does
    // not agree: a scheme must begin with an ASCII letter, so it reads `127.0.0.1`
    // as the scheme, rejects the whole string as relative-without-base, and the
    // request fails to *build*. That error reaches the same `.ok()` below as a
    // refused connection, so a live, healthy server configured in the schemeless
    // form would be reported silent — and reported again on every re-check.
    let url = if authority.contains("://") {
        format!("{authority}/models")
    } else {
        format!("http://{authority}/models")
    };
    let client = reqwest::Client::builder()
        .timeout(MODELS_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;
    client.get(&url).send().await.ok()
}

/// GET `{base}/models` and return the parsed body, or `None`.
async fn fetch_models_json(base_url: &str) -> Option<serde_json::Value> {
    get_models(base_url).await?.json().await.ok()
}

/// GET `{base}/models` and return the first served model id, or `None`.
pub(super) async fn fetch_first_model(base_url: &str) -> Option<String> {
    crate::llm::pick_first_model(&fetch_models_json(base_url).await?)
}

/// Whether anything is still listening where the chat endpoint should be.
///
/// Asks the same `/v1/models` question [`fetch_first_model`] does, but keeps
/// only whether a reply came back. Deliberately stronger than a TCP connect:
/// after a model stops, an unrelated process can take over the port and
/// complete the handshake while speaking no HTTP at all.
///
/// Deliberately weaker than a *successful* reply. The status says what the
/// server thinks of this request, not whether it is running: a gateway that
/// 404s this path, one that 405s a GET, and one that 401s without a key are all
/// running, and telling their user the model stopped would be both wrong and
/// unactionable. Only silence is absence. Not reading the status is also what
/// lets the request go out unauthenticated, since no credential could change
/// the verdict.
pub(super) async fn endpoint_answers(base_url: &str) -> bool {
    get_models(base_url).await.is_some()
}

/// Startup served-model discovery for a *configured* chat endpoint (an explicit
/// CLI/env URL, i.e. the [`StartupChatOutcome::Configured`] path that skips
/// local auto-detection).
///
/// A configured URL with no explicit model resolves to the `local-model`
/// placeholder, which 404s on servers that register the model under its real id
/// (`The model 'local-model' does not exist`). When the endpoint is reachable
/// (`probe_ok`) and the user set no explicit model, query `/v1/models` and adopt
/// the first id listed — the same discovery [`detect_local_chat`] does on its
/// well-known-port branch, and not the served-model preference
/// [`managed_chat_config`] applies through [`crate::llm::pick_served_model`]:
/// the endpoint here is one the user named, so nothing records what it was
/// launched with and there is no model to prefer. A user who needs a specific one
/// passes it explicitly, which wins below. Otherwise the config is returned
/// untouched: an explicit model always wins, and an unreachable endpoint is never
/// probed (no fetch timeout) nor silently replaced. The `/v1/models` fold is
/// delegated to the pure [`with_discovered_model`].
pub(super) async fn discover_configured_chat_model(
    cfg: crate::llm::LlmConfig,
    explicit_model: Option<&str>,
    probe_ok: bool,
) -> crate::llm::LlmConfig {
    // An explicit model always wins (config precedence), and an unreachable
    // endpoint is never probed (no fetch timeout on startup) nor silently
    // replaced — return the resolved config untouched in both cases.
    if !probe_ok || explicit_model.is_some() {
        return cfg;
    }
    let discovered = fetch_first_model(&cfg.base_url).await;
    with_discovered_model(cfg, explicit_model, discovered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_support::args_with_anthropic_key;

    /// Wrap service records in the `services` tool's success envelope shape
    /// (`structuredContent.services`), matching `internal_mcp_tool_success`.
    fn services_envelope(records: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "content": [{ "type": "text", "text": "services" }],
            "structuredContent": { "services": records },
            "isError": false,
        })
    }

    fn service(
        engine: &str,
        endpoint_url: &str,
        status: &str,
        model: &str,
        created: u64,
    ) -> serde_json::Value {
        serde_json::json!({
            "engine": engine,
            "endpoint_url": endpoint_url,
            "status": status,
            "canonical_model_id": model,
            "created_at_unix_ms": created,
        })
    }

    #[test]
    fn picks_ready_vllm_on_nondefault_port() {
        // The headline case: a tool-launched vLLM bound a non-default port; the
        // registry knows the real endpoint and it must be detected.
        let env = services_envelope(serde_json::json!([service(
            "vllm",
            "http://127.0.0.1:11435/v1",
            "ready",
            "Qwen3-8B",
            100
        )]));
        let picked = pick_managed_chat_endpoint(&env).expect("ready vLLM is picked");
        assert_eq!(picked.base_url, "http://127.0.0.1:11435/v1");
        assert_eq!(picked.model.as_deref(), Some("Qwen3-8B"));
    }

    #[test]
    fn skips_non_ready_services() {
        let env = services_envelope(serde_json::json!([service(
            "vllm",
            "http://127.0.0.1:11435/v1",
            "starting",
            "Qwen3-8B",
            100
        )]));
        assert_eq!(pick_managed_chat_endpoint(&env), None);
    }

    #[test]
    fn skips_non_openai_compatible_engines() {
        // A hypothetical non-OpenAI engine must not be offered as a chat endpoint.
        let env = services_envelope(serde_json::json!([service(
            "comfyui",
            "http://127.0.0.1:8188",
            "ready",
            "sd",
            100
        )]));
        assert_eq!(pick_managed_chat_endpoint(&env), None);
    }

    #[test]
    fn prefers_most_recently_created_among_ready() {
        let env = services_envelope(serde_json::json!([
            service("vllm", "http://127.0.0.1:8000/v1", "ready", "old", 100),
            service("lemonade", "http://127.0.0.1:13305/v1", "ready", "new", 200),
        ]));
        let picked = pick_managed_chat_endpoint(&env).expect("a ready endpoint");
        assert_eq!(picked.base_url, "http://127.0.0.1:13305/v1");
        assert_eq!(picked.model.as_deref(), Some("new"));
    }

    #[test]
    fn falls_back_to_model_ref_when_canonical_missing() {
        let env = services_envelope(serde_json::json!([{
            "engine": "vllm",
            "endpoint_url": "http://127.0.0.1:11435/v1",
            "status": "ready",
            "canonical_model_id": "",
            "model_ref": "org/Model-Ref",
            "created_at_unix_ms": 1u64,
        }]));
        let picked = pick_managed_chat_endpoint(&env).expect("ready endpoint");
        assert_eq!(picked.model.as_deref(), Some("org/Model-Ref"));
    }

    #[test]
    fn none_on_empty_or_malformed() {
        assert_eq!(
            pick_managed_chat_endpoint(&services_envelope(serde_json::json!([]))),
            None
        );
        assert_eq!(pick_managed_chat_endpoint(&serde_json::json!({})), None);
        assert_eq!(
            pick_managed_chat_endpoint(&serde_json::json!({ "structuredContent": {} })),
            None
        );
    }

    #[test]
    fn skips_ready_record_with_empty_endpoint() {
        let env = services_envelope(serde_json::json!([service("vllm", "", "ready", "m", 100)]));
        assert_eq!(pick_managed_chat_endpoint(&env), None);
    }

    fn placeholder_config() -> crate::llm::LlmConfig {
        crate::llm::detected_llm_config("http://127.0.0.1:11435/v1", None)
    }

    #[test]
    fn discovered_model_replaces_placeholder_when_none_configured() {
        // The 404 regression: no explicit model → the served id must be adopted.
        let before = placeholder_config();
        assert!(!before.model_named, "premise: the stand-in is unnamed");
        let out =
            with_discovered_model(before, None, Some("Qwen/Qwen2.5-1.5B-Instruct".to_string()));
        assert_eq!(out.model, "Qwen/Qwen2.5-1.5B-Instruct");
        // Adopting the id must also set the flag the config carries, or the
        // model assertion above passes while the config still reports that
        // nothing named this model.
        assert!(out.model_named, "an adopted served id counts as named");
    }

    /// The fixture is the realistic one: an explicit model always reaches this
    /// function already marked named, because `crate::llm::resolve_llm_config`
    /// sets the flag from whether anything named the model. Asserting the flag
    /// survives is what catches this branch unmarking a model somebody named —
    /// and only this test can, because `discover_configured_chat_model` returns
    /// at its own guard before ever calling here with an explicit model.
    #[test]
    fn explicit_model_is_never_overridden() {
        let cfg = crate::llm::detected_llm_config("http://127.0.0.1:11435/v1", Some("my-model"));
        assert!(cfg.model_named, "premise: an explicit model arrives named");
        let out = with_discovered_model(cfg, Some("my-model"), Some("served-id".to_string()));
        assert_eq!(out.model, "my-model");
        assert!(out.model_named, "an explicit model stays named");
    }

    #[test]
    fn failed_discovery_keeps_placeholder() {
        let out = with_discovered_model(placeholder_config(), None, None);
        assert_eq!(out.model, crate::llm::DEFAULT_CHAT_MODEL);
        assert!(
            !out.model_named,
            "a failed discovery leaves the stand-in unnamed"
        );
    }

    /// One-shot HTTP server on an ephemeral loopback port that answers a single
    /// `GET .../models` with `body`, returning its `http://127.0.0.1:{port}/v1`
    /// base URL. Lets the behavioral tests drive `fetch_first_model`'s real
    /// reqwest path against a deterministic `/v1/models` response without a new
    /// dev-dependency. The accept loop runs on a detached thread and closes
    /// after the single request.
    fn spawn_models_server(body: &'static str) -> String {
        spawn_models_server_with_status("200 OK", body)
    }

    /// As [`spawn_models_server`], with the status line under the caller's
    /// control so liveness can be checked against what a server answers, not
    /// only against whether it answers at all.
    fn spawn_models_server_with_status(status: &'static str, body: &'static str) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    status,
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        format!("http://127.0.0.1:{port}/v1")
    }

    /// One-shot loopback server answering a single request with `302 Found` and
    /// `location`. A redirect is the only reply that can send the client
    /// somewhere other than where it was aimed, so it needs its own fixture.
    fn spawn_redirecting_server(location: String) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        format!("http://127.0.0.1:{port}/v1")
    }

    /// A loopback URL with nothing listening: bind a port, learn it, drop it.
    fn dead_endpoint() -> String {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        drop(listener);
        format!("http://127.0.0.1:{port}/v1")
    }

    #[tokio::test]
    async fn an_endpoint_serving_models_answers() {
        let base = spawn_models_server(r#"{"data":[{"id":"served-model-id"}]}"#);
        assert!(endpoint_answers(&base).await);
    }

    /// A schemeless endpoint is one the gate lets through, so it has to be one
    /// this request can actually build.
    ///
    /// `is_http_endpoint` documents a missing scheme as HTTP and
    /// `is_local_http_endpoint` admits `localhost:13305/api/v1` by its own test,
    /// so `127.0.0.1:{port}/v1` reaches here. `Url::parse` rejects it — the text
    /// before the first `:` is numeric and cannot be a scheme — so without the
    /// default applied in [`get_models`] the request fails to build and the
    /// endpoint below, which is answering, is reported stopped.
    ///
    /// The gate is asserted first rather than assumed: if it ever stopped
    /// admitting this form the liveness question would never be asked and the
    /// answer here would stop meaning anything.
    #[tokio::test]
    async fn a_schemeless_endpoint_that_is_serving_answers() {
        let base = spawn_models_server(r#"{"data":[{"id":"served-model-id"}]}"#);
        let schemeless = base
            .strip_prefix("http://")
            .expect("fixture builds an http:// base url")
            .to_string();
        assert!(
            crate::llm::is_local_http_endpoint(&schemeless),
            "{schemeless} must clear the gate, or this endpoint is never asked at all"
        );
        assert!(
            endpoint_answers(&schemeless).await,
            "{schemeless} is serving; a form the gate admits must not read as silent"
        );
    }

    /// The reported failure: the service is stopped, so the connection is
    /// refused. Silence is the only thing that counts as absence.
    #[tokio::test]
    async fn a_stopped_endpoint_does_not_answer() {
        assert!(!endpoint_answers(&dead_endpoint()).await);
    }

    /// The schemeless form must not be made alive by the defaulting either: the
    /// scheme is added, nothing else is, so a dead port stays dead.
    ///
    /// Without this, a `get_models` that answered `Some` for anything it could
    /// not reach would pass the test above and still be wrong.
    #[tokio::test]
    async fn a_schemeless_stopped_endpoint_still_does_not_answer() {
        let dead = dead_endpoint();
        let schemeless = dead
            .strip_prefix("http://")
            .expect("fixture builds an http:// base url")
            .to_string();
        assert!(!endpoint_answers(&schemeless).await);
    }

    /// A server that is up and unhappy is still up. Each of these would have
    /// been reported as a stopped model by a rule that read the status: a
    /// gateway serving its model list elsewhere, one refusing a GET, one
    /// wanting a key, and one having a bad day.
    #[tokio::test]
    async fn an_endpoint_answering_with_an_error_status_still_answers() {
        for status in [
            "404 Not Found",
            "405 Method Not Allowed",
            "401 Unauthorized",
            "500 Internal Server Error",
        ] {
            let base = spawn_models_server_with_status(status, "{}");
            assert!(
                endpoint_answers(&base).await,
                "{status} is a running server"
            );
        }
    }

    /// A redirect is a reply, and the one reply the client must not act on.
    ///
    /// The server here answers `302` pointing at a port with nothing on it. The
    /// endpoint answered, so it is alive — and the verdict is only reachable by
    /// *not* chasing the `Location`, since chasing it reaches a refused
    /// connection and the whole request fails. That is the same mechanism that
    /// would otherwise let whatever took the port over after a model stopped
    /// aim this request at an arbitrary external host, which the loopback
    /// scoping everywhere else exists to prevent.
    #[tokio::test]
    async fn an_endpoint_answering_with_a_redirect_answers_without_following_it() {
        let elsewhere = format!("{}/models", dead_endpoint());
        let base = spawn_redirecting_server(elsewhere);
        assert!(
            endpoint_answers(&base).await,
            "a 302 is an answer; following it would both reverse this verdict \
             and take the request off the endpoint it was aimed at"
        );
    }

    /// Liveness asks only whether the endpoint is there. A served model list
    /// this code cannot parse is [`fetch_first_model`]'s problem, not a reason
    /// to tell the user their model stopped.
    #[tokio::test]
    async fn an_endpoint_answering_with_an_unparseable_list_still_answers() {
        let base = spawn_models_server_with_status("200 OK", "not json");
        assert!(endpoint_answers(&base).await);
    }

    /// A Lemonade server lists every downloaded model, the served one not first.
    /// The chat must ask for the model the service was launched with: asking for
    /// the first listed makes Lemonade evict the served model and reload another
    /// with its default 4096-token window. Fails when the first listed id wins.
    ///
    /// The registry is given the id in a different case from the one the server
    /// lists, so only the lookup can produce the expected value: the registry
    /// fallback in [`managed_chat_config`] would answer with the lowercase form,
    /// and the first-listed fallback with the other model. Spelling both the same
    /// way would let a lookup that returned nothing at all still pass here.
    #[tokio::test]
    async fn managed_endpoint_chats_with_the_launched_model_not_the_first_listed() {
        let base = spawn_models_server(
            r#"{"data":[{"id":"Qwen3-0.6B-GGUF"},{"id":"Qwen3-4B-Instruct-2507-GGUF"}]}"#,
        );
        let picked = ManagedChatEndpoint {
            base_url: base.clone(),
            model: Some("qwen3-4b-instruct-2507-gguf".to_string()),
        };
        let cfg = managed_chat_config(&picked).await.expect("endpoint config");
        assert_eq!(cfg.base_url, base);
        assert_eq!(cfg.model, "Qwen3-4B-Instruct-2507-GGUF");
    }

    /// The registry's model is not listed (or the service records none): the
    /// first listed id stands in, as before.
    #[tokio::test]
    async fn managed_endpoint_falls_back_to_the_first_listed_model() {
        let base = spawn_models_server(r#"{"data":[{"id":"served-a"},{"id":"served-b"}]}"#);
        let picked = ManagedChatEndpoint {
            base_url: base,
            model: Some("org/not-listed".to_string()),
        };
        let cfg = managed_chat_config(&picked).await.expect("endpoint config");
        assert_eq!(cfg.model, "served-a");
    }

    /// The listing cannot be fetched: the registry's model is used as-is, and
    /// with none there is no config to offer.
    #[tokio::test]
    async fn managed_endpoint_uses_the_registry_model_when_the_listing_fails() {
        let picked = ManagedChatEndpoint {
            base_url: "http://127.0.0.1:9/v1".to_string(),
            model: Some("from-registry".to_string()),
        };
        let cfg = managed_chat_config(&picked).await.expect("endpoint config");
        assert_eq!(cfg.model, "from-registry");
        let none = ManagedChatEndpoint {
            base_url: "http://127.0.0.1:9/v1".to_string(),
            model: None,
        };
        assert_eq!(managed_chat_config(&none).await, None);
    }

    /// Matrix (configured URL + no model + reachable): the startup path queries
    /// `/v1/models` and adopts the first served id. Fails on merged-main, whose
    /// configured-endpoint path leaves the `DEFAULT_CHAT_MODEL` placeholder in
    /// place (the `The model 'local-model' does not exist` 404).
    #[tokio::test]
    async fn configured_endpoint_adopts_served_model_when_no_model_set() {
        let base = spawn_models_server(r#"{"data":[{"id":"served-model-id"}]}"#);
        let cfg = crate::llm::detected_llm_config(&base, None);
        let out = discover_configured_chat_model(cfg, None, true).await;
        assert_eq!(out.model, "served-model-id");
        // Through the real `/v1/models` fetch: the config the caller returns
        // carries the flag too, not only the id.
        assert!(out.model_named, "an adopted served id counts as named");
    }

    /// Matrix (configured URL + explicit model + reachable): discovery must not
    /// override the user's model — config precedence is preserved even when the
    /// endpoint serves a different id.
    #[tokio::test]
    async fn configured_endpoint_preserves_explicit_model() {
        let base = spawn_models_server(r#"{"data":[{"id":"served-model-id"}]}"#);
        let cfg = crate::llm::detected_llm_config(&base, Some("user-model"));
        let out = discover_configured_chat_model(cfg, Some("user-model"), true).await;
        assert_eq!(out.model, "user-model");
        // This is the only test that carries a named model through this
        // function's own early return, so it is the only one that catches that
        // return clearing the flag.
        assert!(out.model_named, "a model the user named stays named");
    }

    /// Matrix (configured URL + no model + probe says unreachable): fail
    /// honestly — the endpoint is never swapped and no `/v1/models` fetch is
    /// attempted, so startup pays no fetch timeout. base_url and the
    /// placeholder model are left untouched, and the placeholder stays unnamed.
    ///
    /// The server here is deliberately LIVE while `probe_ok` is `false`.
    /// Production probes the same URL it resolves the config from, so against a
    /// server that would answer, the one way `probe_endpoint` still reports
    /// `false` is the TCP connect not completing inside the timeout its caller
    /// hands it — `crate::llm::PROBE_TIMEOUT`, which the const owns and the
    /// probe takes as a parameter. A lossy link, or a full accept backlog, does
    /// that. The pairing is chosen because a dead port cannot tell "never
    /// probed" from "probed in vain": both yield nothing, so the test would
    /// hold whatever the gate did. Against a server that *would* answer, the
    /// placeholder surviving is only possible if the gate stopped the fetch.
    #[tokio::test]
    async fn configured_endpoint_unreachable_is_never_replaced() {
        let base = spawn_models_server(r#"{"data":[{"id":"served-model-id"}]}"#);
        let cfg = crate::llm::detected_llm_config(&base, None);
        let out = discover_configured_chat_model(cfg.clone(), None, false).await;
        assert_eq!(out.base_url, cfg.base_url);
        assert_eq!(out.model, crate::llm::DEFAULT_CHAT_MODEL);
        assert!(
            !out.model_named,
            "an endpoint the probe called unreachable names no model"
        );
    }

    /// EAI-7347: startup now reuses `detect_local_chat` (the same detection the
    /// manual 'd' path already used) instead of a single well-known-port probe,
    /// so a local server on a non-default well-known port (e.g. `rocm serve`'s
    /// :11435) is preferred over falling back to the ChatGPT cloud default.
    #[tokio::test]
    async fn detect_local_chat_wires_probed_endpoint_through() {
        // Priority order among the well-known ports (Lemonade > vLLM > rocm
        // serve's default) is covered deterministically in `llm.rs`'s own
        // tests, against OS-assigned ephemeral ports. This test's job is
        // narrower: prove `detect_local_chat`'s no-managed-executor path
        // wires whatever the well-known-port probe finds into the resulting
        // config, rather than falling back to the cloud default — so the
        // probe is injected rather than exercised against real ports (real
        // ports it doesn't own would make this flake on a CI runner where an
        // ambient listener happens to occupy one of them).
        const PROBED: &str = "http://127.0.0.1:1/v1";
        let cfg = detect_local_chat_with_probe(None, || Some(PROBED))
            .await
            .expect("local server detected");
        assert_eq!(cfg.base_url, PROBED);
        // Port 1 answers nothing, so the listing fetch finds no id and the
        // stand-in goes on the wire. Marking it named here is what the flag
        // exists to prevent, and nothing else in the suite covers this path.
        assert_eq!(cfg.model, crate::llm::DEFAULT_CHAT_MODEL);
        assert!(!cfg.model_named, "a stand-in nobody named is not named");
    }

    #[test]
    fn should_detect_only_when_no_url_env_or_key_configured() {
        // The clean slate: nothing configured → auto-detect a local engine.
        assert!(should_detect_local_chat(None, None, None));
        // A configured api key must SUPPRESS the swap — detection returns a
        // keyless config and would otherwise silently drop the key (401).
        assert!(!should_detect_local_chat(None, None, Some("sk-configured")));
        // An explicit URL or env URL also suppresses it (config precedence).
        assert!(!should_detect_local_chat(
            Some("http://cfg:1/v1"),
            None,
            None
        ));
        assert!(!should_detect_local_chat(
            None,
            Some("http://env:2/v1"),
            None
        ));
    }

    #[test]
    fn startup_uses_detected_local_endpoint() {
        assert_eq!(startup_chat_outcome(true, true), StartupChatOutcome::Local);
    }

    #[test]
    fn startup_uses_oauth_after_empty_detection() {
        assert_eq!(startup_chat_outcome(true, false), StartupChatOutcome::OAuth);
    }

    #[test]
    fn startup_uses_configured_endpoint_when_detection_is_skipped() {
        assert_eq!(
            startup_chat_outcome(false, false),
            StartupChatOutcome::Configured
        );
    }

    #[test]
    fn build_chat_agent_anthropic_with_key() {
        // The factory returns Some for Anthropic when a key is present in args
        // (carried in-process — never argv). Construction only, no network.
        let (tx, _rx) = mpsc::unbounded_channel::<ClientMsg>();
        let args = args_with_anthropic_key(Some("dummy-anthropic-key"));
        let agent = build_chat_agent(ChatProvider::Anthropic, &args, None, tx);
        assert!(agent.is_some(), "anthropic builds with a key");
    }

    #[test]
    fn build_chat_agent_anthropic_without_key_is_none() {
        // No key → None (the event loop reverts to local + an error turn).
        let (tx, _rx) = mpsc::unbounded_channel::<ClientMsg>();
        let args = args_with_anthropic_key(None);
        let agent = build_chat_agent(ChatProvider::Anthropic, &args, None, tx);
        assert!(agent.is_none(), "anthropic without a key does not build");
    }

    #[test]
    fn build_chat_agent_openai_requires_key() {
        // No OpenAI key → None. Without this gate the factory would build a dummy
        // `sk-no-key` backend that 401s at request time, so the switch reports
        // success then fails. With a key → Some (construction only, no network).
        let (tx, _rx) = mpsc::unbounded_channel::<ClientMsg>();
        let mut args = args_with_anthropic_key(None);
        assert!(
            build_chat_agent(ChatProvider::Openai, &args, None, tx.clone()).is_none(),
            "openai without a key must not build a dead backend"
        );
        args.chat_api_key = Some("sk-real-key".to_string());
        assert!(
            build_chat_agent(ChatProvider::Openai, &args, None, tx).is_some(),
            "openai builds with a key"
        );
    }

    #[test]
    fn build_chat_agent_local_defers_to_inline_build() {
        // Local is owned by the inline auto-detect path, so the factory returns
        // None for it (the caller keeps the existing agent).
        let (tx, _rx) = mpsc::unbounded_channel::<ClientMsg>();
        let args = args_with_anthropic_key(Some("k"));
        assert!(build_chat_agent(ChatProvider::Local, &args, None, tx).is_none());
    }

    #[test]
    fn config_with_chat_sets_local_endpoint_and_clears_auth() {
        let mut cfg = rocm_dash_core::config::Config::default();
        cfg.tui.chat_auth_header = Some("Ocp-Apim-Subscription-Key".into());
        let next = config_with_chat(cfg, "http://localhost:8000/v1", "qwen");
        assert_eq!(
            next.tui.chat_url.as_deref(),
            Some("http://localhost:8000/v1")
        );
        assert_eq!(next.tui.chat_model.as_deref(), Some("qwen"));
        assert_eq!(
            next.tui.chat_auth_header, None,
            "local needs no gateway auth"
        );
    }
}
