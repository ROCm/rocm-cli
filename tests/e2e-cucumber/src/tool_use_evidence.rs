// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The Anthropic tool-use scenario's request, and the evidence its step adds
//! when the reply has no `tool_use` block.
//!
//! The reply alone cannot say why. A model that was free to answer in prose, an
//! engine that ignored the named `tool_choice`, and a tool-call parser or chat
//! template that did not recognise the call all leave the same reply: the call
//! written out as text, with nothing structured in it. The engine's own reply
//! narrows them, so after the failure this module asks the engine the same
//! question directly, in the two forms in [`probe_choices`], and digests what it
//! answers. Each probe is one sample, so a difference between the forms is a lead
//! to read beside the service log, not a verdict.
//! The probes are taken after the failing sample and replay nothing of it.

use std::time::Duration;

use serde_json::{Value, json};

use crate::chat_request::{describe_request_error, pick_model};
use crate::clip;

/// Longest stretch of model text a digest quotes.
const CONTENT_CHARS: usize = 400;

/// The tool the scenario offers, the argument it requires, and the question
/// that calls for it. The scenario's request and the probes are both built from
/// these, so a probe asks what the scenario asked.
pub const TOOL_NAME: &str = "get_weather";
pub const TOOL_ARGUMENT: &str = "city";
const TOOL_DESCRIPTION: &str = "Get the current weather for a city.";
const PROMPT: &str = "What is the weather in Oslo?";
/// The reply budget of the scenario's request, and of the probes.
const MAX_TOKENS: u32 = 1024;

/// The JSON Schema of the tool's arguments, in the form both APIs carry.
fn argument_schema() -> Value {
    json!({
        "type": "object",
        "properties": {TOOL_ARGUMENT: {"type": "string"}},
        "required": [TOOL_ARGUMENT],
    })
}

/// The scenario's request to the Anthropic endpoint.
///
/// The tool is named in `tool_choice`, so the scenario asks for a call rather
/// than leaving it to the model's judgement. Whether the engine acts on that is
/// what a failure of the scenario has to establish: see the module doc. Sent
/// under a Claude model name on purpose, as an Anthropic client would: the
/// endpoint answers for the model that is served.
#[must_use]
pub fn anthropic_request() -> Value {
    json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": MAX_TOKENS,
        "tools": [{
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "input_schema": argument_schema(),
        }],
        "tool_choice": {"type": "tool", "name": TOOL_NAME},
        "messages": [{"role": "user", "content": PROMPT}],
    })
}

/// The `tool_use` block of an Anthropic Messages reply, if it has one.
#[must_use]
pub fn find_tool_use_block(reply: &Value) -> Option<&Value> {
    reply["content"]
        .as_array()?
        .iter()
        .find(|block| block["type"] == "tool_use")
}

/// The two forms of `tool_choice` the probes send, each with the label the
/// report prints for it.
///
/// The first is the named-function object the Anthropic proxy forwards for a
/// `tool_choice` of type `tool` (`translate_tool_choice` in
/// `apps/rocmd/src/anthropic_proxy.rs` owns that translation). The second is
/// the string `"required"`. llama.cpp's server is reported to read only the
/// string forms and to treat the object as `auto` (ggml-org/llama.cpp#30369),
/// which would leave the model free to write the call as prose, as the failing
/// reply did. Nothing in the failing run shows that this is what happened, so
/// the probes ask: an engine that returns the call structured under `"required"`
/// and as text under the object is the lead; one that writes text under both
/// leaves the model, the parser, the template, or a reply budget spent on
/// thinking. Compare `tool_calls` between the forms and not `finish_reason`,
/// which an engine may report differently for the two forms with no difference
/// in what it did.
#[must_use]
fn probe_choices() -> [(&'static str, Value); 2] {
    [
        (
            "named tool_choice object, as the proxy forwards it",
            json!({"type": "function", "function": {"name": TOOL_NAME}}),
        ),
        ("tool_choice \"required\"", json!("required")),
    ]
}

/// The scenario's question as one OpenAI chat completion request to `model`,
/// under `tool_choice`.
#[must_use]
fn probe_body(model: &str, tool_choice: &Value) -> Value {
    json!({
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": PROMPT}],
        "tools": [{
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "description": TOOL_DESCRIPTION,
                "parameters": argument_schema(),
            },
        }],
        "tool_choice": tool_choice,
    })
}

/// An engine reply to a probe, reduced to what tells the possible causes apart:
/// the status, why generation stopped, whether the call came back structured,
/// how much the model reasoned, and the text it wrote.
#[must_use]
fn engine_reply_digest(status: u16, body: &str) -> String {
    let Ok(reply) = serde_json::from_str::<Value>(body) else {
        return format!("HTTP {status}, not JSON: {}", clip(body, CONTENT_CHARS));
    };
    let Some(choice) = reply["choices"].get(0) else {
        return format!(
            "HTTP {status}, no choices: {}",
            clip(&reply.to_string(), CONTENT_CHARS)
        );
    };
    let message = &choice["message"];
    let calls = match message["tool_calls"].as_array() {
        Some(calls) if !calls.is_empty() => {
            let names: Vec<&str> = calls
                .iter()
                .map(|call| call["function"]["name"].as_str().unwrap_or("?"))
                .collect();
            format!("{} ({})", calls.len(), names.join(", "))
        }
        _ => "none".to_owned(),
    };
    // vLLM names the field `reasoning` and llama.cpp `reasoning_content`.
    let reasoning = message["reasoning"]
        .as_str()
        .or_else(|| message["reasoning_content"].as_str())
        .map_or_else(
            || "none".to_owned(),
            |text| format!("{} chars", text.chars().count()),
        );
    format!(
        "HTTP {status}; finish_reason {}; tool_calls {calls}; reasoning {reasoning}; \
         content ({} chars) {}",
        choice["finish_reason"],
        message["content"]
            .as_str()
            .map_or(0, |text| text.chars().count()),
        clip(&message["content"].to_string(), CONTENT_CHARS),
    )
}

/// The failure message of the step that found no `tool_use` block: the reply,
/// the request it answered, and the engine's digests.
///
/// The step appends the service's own evidence, read before the probes ran so
/// that it does not hold their traffic.
#[must_use]
pub fn failure_message(reply: &Value, request: &Value, probes: &str) -> String {
    format!(
        "no tool_use content block in the reply: {reply}\n\
         the request it answered: {request}\n\
         the engine asked the same question directly, after the failure (fresh samples, \
         not a replay of the failing one):\n{probes}"
    )
}

/// Ask the engine at `endpoint` the scenario's question once per form in
/// [`probe_choices`], and digest each answer.
///
/// `endpoint` is an OpenAI-compatible base ending in `/v1`. Never fails: a probe
/// that cannot be sent is reported in its place, because the step is already
/// failing and this only adds evidence to it.
///
/// `budget` bounds each request, not the whole call: the model listing and one
/// request per form run in turn, so the call can take up to that many budgets.
/// It runs on its own task for the reason [`crate::chat_request`] gives: a step
/// that blocks the polling thread would otherwise run the budget down.
pub async fn probe_engine(
    endpoint: &str,
    expected_model: Option<&str>,
    budget: Duration,
) -> String {
    let endpoint = endpoint.to_owned();
    let expected_model = expected_model.map(str::to_owned);
    let task = tokio::spawn(async move {
        probe_engine_inline(&endpoint, expected_model.as_deref(), budget).await
    });
    task.await
        .unwrap_or_else(|error| format!("  the probe task did not finish: {error}"))
}

// A second round trip beside `chat_request::exchange`, on purpose: the probe must
// not panic, must keep the HTTP status, and sends `tool_choice` and `max_tokens`,
// which `exchange`'s `chat_body` does not carry. It shares what it can
// (`pick_model`, `describe_request_error`).
async fn probe_engine_inline(
    endpoint: &str,
    expected_model: Option<&str>,
    budget: Duration,
) -> String {
    let client = match reqwest::Client::builder().timeout(budget).build() {
        Ok(client) => client,
        Err(error) => return format!("  no HTTP client: {}", describe_request_error(&error)),
    };
    let models_url = format!("{endpoint}/models");
    let model = match client.get(&models_url).send().await {
        Ok(response) => match response.json::<Value>().await {
            Ok(models) => match pick_model(&models, expected_model) {
                Ok(model) => model,
                Err(reason) => return format!("  GET {models_url}: {reason}"),
            },
            Err(error) => {
                return format!(
                    "  GET {models_url} returned non-JSON: {}",
                    describe_request_error(&error)
                );
            }
        },
        Err(error) => {
            return format!(
                "  GET {models_url} failed: {}",
                describe_request_error(&error)
            );
        }
    };
    let chat_url = format!("{endpoint}/chat/completions");
    let mut lines = Vec::new();
    for (label, choice) in probe_choices() {
        let body = probe_body(&model, &choice);
        let digest = match client.post(&chat_url).json(&body).send().await {
            Ok(response) => {
                let status = response.status().as_u16();
                match response.text().await {
                    Ok(text) => engine_reply_digest(status, &text),
                    Err(error) => format!(
                        "HTTP {status}, the body could not be read: {}",
                        describe_request_error(&error)
                    ),
                }
            }
            Err(error) => format!("POST {chat_url} failed: {}", describe_request_error(&error)),
        };
        lines.push(format!("  with {label}: {digest}"));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::{
        TOOL_ARGUMENT, TOOL_NAME, anthropic_request, engine_reply_digest, failure_message,
        find_tool_use_block, probe_body, probe_choices, probe_engine,
    };
    use crate::mock_server::{MockServer, chat_tool_call_reply};

    /// The reply of the nightly that failed serve-53: the call written out as
    /// text, with nothing structured in it.
    fn prose_reply() -> serde_json::Value {
        json!({
            "content": [{
                "text": "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}",
                "type": "text",
            }],
            "role": "assistant",
            "stop_reason": "end_turn",
            "type": "message",
        })
    }

    #[test]
    fn a_reply_with_a_tool_use_block_yields_it_and_a_prose_reply_does_not() {
        let called = json!({"content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Oslo"}},
        ]});
        assert_eq!(
            find_tool_use_block(&called).expect("a tool_use block")["id"],
            "toolu_1"
        );
        assert!(find_tool_use_block(&prose_reply()).is_none());
        assert!(find_tool_use_block(&json!({"content": "not blocks"})).is_none());
    }

    /// The probe asks what the scenario asked: the same tool, argument and
    /// question, in the other API's shape.
    #[test]
    fn a_probe_offers_the_tool_and_question_the_scenario_sends() {
        let sent = anthropic_request();
        let probe = probe_body("m", &probe_choices()[0].1);
        assert_eq!(
            sent["tools"][0]["name"],
            probe["tools"][0]["function"]["name"]
        );
        assert_eq!(
            sent["tools"][0]["description"],
            probe["tools"][0]["function"]["description"]
        );
        assert_eq!(
            sent["tools"][0]["input_schema"],
            probe["tools"][0]["function"]["parameters"]
        );
        assert_eq!(sent["messages"], probe["messages"]);
        assert_eq!(sent["max_tokens"], probe["max_tokens"]);
        assert_eq!(sent["tool_choice"]["name"], TOOL_NAME);
        assert_eq!(
            sent["tools"][0]["input_schema"]["required"],
            json!([TOOL_ARGUMENT])
        );
    }

    #[test]
    fn a_digest_says_text_came_back_and_no_call_did() {
        let body = json!({"choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "{\"name\": \"get_weather\"}"},
        }]});
        let digest = engine_reply_digest(200, &body.to_string());
        assert!(digest.contains("finish_reason \"stop\""), "{digest}");
        assert!(digest.contains("tool_calls none"), "{digest}");
        assert!(digest.contains("get_weather"), "{digest}");
    }

    #[test]
    fn a_digest_names_the_calls_an_engine_returned() {
        let body = json!({"choices": [{
            "finish_reason": "tool_calls",
            "message": {"content": null, "reasoning_content": "héllo wörld", "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            ]},
        }]});
        let digest = engine_reply_digest(200, &body.to_string());
        assert!(digest.contains("tool_calls 1 (get_weather)"), "{digest}");
        assert!(digest.contains("reasoning 11 chars"), "{digest}");
    }

    /// vLLM names the reasoning field `reasoning` and llama.cpp
    /// `reasoning_content`; the digest reads both, and counts characters.
    #[test]
    fn a_digest_reads_the_reasoning_under_either_name() {
        for key in ["reasoning", "reasoning_content"] {
            let body = json!({"choices": [{
                "finish_reason": "length",
                "message": {"content": "héllo", key: "héllo wörld"},
            }]});
            let digest = engine_reply_digest(200, &body.to_string());
            assert!(digest.contains("reasoning 11 chars"), "{key}: {digest}");
            assert!(digest.contains("content (5 chars)"), "{key}: {digest}");
        }
        let none = json!({"choices": [{"message": {"content": "x"}}]});
        assert!(engine_reply_digest(200, &none.to_string()).contains("reasoning none"));
    }

    #[test]
    fn a_digest_survives_a_refusal_and_a_page_that_is_not_json() {
        let refusal = engine_reply_digest(400, "{\"error\": {\"message\": \"no parser\"}}");
        assert!(
            refusal.contains("HTTP 400") && refusal.contains("no parser"),
            "{refusal}"
        );
        let page = engine_reply_digest(502, &"x".repeat(5000));
        assert!(page.contains("HTTP 502") && page.contains('…'), "{page}");
    }

    #[test]
    fn the_failure_message_carries_the_reply_the_request_and_the_probes() {
        let message = failure_message(&prose_reply(), &json!({"tool_choice": "T"}), "  probe line");
        assert!(message.contains("no tool_use content block"), "{message}");
        assert!(message.contains("get_weather"), "{message}");
        assert!(message.contains("\"tool_choice\":\"T\""), "{message}");
        assert!(message.contains("probe line"), "{message}");
    }

    /// The probe reaches a served endpoint, asks once per form, and reports each
    /// form under its own label. The stand-in answers text for both, so the
    /// digests say no call came back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_probe_asks_the_engine_once_per_form_and_reports_each() {
        let mock = MockServer::start("TestModel/E2E-1B").await;
        let report = probe_engine(
            &mock.base_url(),
            Some("TestModel/E2E-1B"),
            Duration::from_secs(10),
        )
        .await;
        let sent = mock.chat_requests();
        assert_eq!(sent.len(), 2, "{report}");
        assert_eq!(sent[0]["tool_choice"]["type"], "function");
        assert_eq!(sent[0]["tool_choice"]["function"]["name"], TOOL_NAME);
        assert_eq!(sent[1]["tool_choice"], "required");
        assert!(report.contains("with named tool_choice object"), "{report}");
        assert!(report.contains("with tool_choice \"required\""), "{report}");
        assert!(report.contains("tool_calls none"), "{report}");
    }

    /// The report tells the two forms apart: an engine that writes the call out
    /// under the named object and returns it structured under `"required"` gives
    /// two different lines, each under its own label, and each request names the
    /// model the engine listed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_report_shows_a_difference_between_the_two_forms() {
        let prose = json!({"choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "{\"name\": \"get_weather\"}"},
        }]});
        let called = chat_tool_call_reply("TestModel/E2E-1B", TOOL_NAME, &json!({"city": "Oslo"}));
        let mock =
            MockServer::start_with_chat_script("TestModel/E2E-1B", vec![prose, called]).await;
        let report = probe_engine(&mock.base_url(), None, Duration::from_secs(10)).await;
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(lines.len(), 2, "{report}");
        assert!(
            lines[0].starts_with("  with named tool_choice object")
                && lines[0].contains("tool_calls none"),
            "{report}"
        );
        assert!(
            lines[1].starts_with("  with tool_choice \"required\"")
                && lines[1].contains("tool_calls 1 (get_weather)"),
            "{report}"
        );
        for request in mock.chat_requests() {
            assert_eq!(request["model"], "TestModel/E2E-1B", "{report}");
        }
    }

    /// The probes go to the model the scenario served, not to whichever model a
    /// router lists first.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_probes_go_to_the_model_the_scenario_served() {
        let mock = MockServer::start_listing_other_models_first(
            "Served/Model-GGUF",
            &["Other/First-GGUF"],
        )
        .await;
        let report = probe_engine(
            &mock.base_url(),
            Some("Served/Model-GGUF"),
            Duration::from_secs(10),
        )
        .await;
        let sent = mock.chat_requests();
        assert_eq!(sent.len(), 2, "{report}");
        for request in sent {
            assert_eq!(request["model"], "Served/Model-GGUF", "{report}");
        }
    }

    /// A transport failure says which kind it was: a refused connection and a
    /// server that never answers within the budget are different findings.
    #[tokio::test]
    async fn a_refused_connection_and_a_silent_server_are_told_apart() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("cannot reserve a port");
        let silent_port = listener.local_addr().expect("no local address").port();
        let silent = probe_engine(
            &format!("http://127.0.0.1:{silent_port}/v1"),
            None,
            Duration::from_secs(1),
        )
        .await;
        drop(listener);
        let refused = probe_engine(
            &format!("http://127.0.0.1:{silent_port}/v1"),
            None,
            Duration::from_secs(10),
        )
        .await;
        assert!(silent.contains("client timeout"), "{silent}");
        assert!(refused.contains("connect failure"), "{refused}");
    }
}
