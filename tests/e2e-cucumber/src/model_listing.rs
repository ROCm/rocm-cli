// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Whether the model a scenario waits for is loaded, as a server's `/v1/models` and
//! `/v1/health` bodies report it.
//!
//! The serve-readiness poll in `tests/e2e/serving_steps.rs` asks [`listing_has_loaded_model`]
//! first and then [`health_confirms_loaded`]. The decisions over a response body are pure
//! functions (only the health fetch does I/O), so they have unit tests that need no server.

use std::time::Duration;

use serde_json::Value;

/// Whether a `/v1/models` body lists `expect` as a model the server has
/// loaded, not merely one it knows about.
///
/// A Lemonade router lists every model it has registered, so a name match alone
/// is satisfied by a model that is still downloading or that an earlier
/// scenario's model has displaced; the chat sent next then fails with
/// `model_not_loaded`. Its entries tell the two apart by `recipe_options`: a
/// loaded entry names the `llamacpp_backend` it loaded with, a registered one
/// carries an empty object. An entry with no `recipe_options` at all (a stock
/// `llama-server` direct serve, or vLLM) is ready by name, as in
/// `models_payload_has_ready_model` in `engines/lemonade/src/process.rs`, whose
/// rule this follows without the backend comparison: the harness knows the
/// model it waits for, not the backend the CLI chose.
///
/// `expect` is matched as a substring of an entry's `id`, `model`, `name` or
/// `model_name`, as the plain-text check this replaces matched it in the whole
/// body. A body that is not JSON falls back to that plain-text check, since no
/// entry can be read from it.
///
/// `recipe_options` is what a router has *saved* for a model, and a load passes
/// `--save-options`, so an entry that carries a backend can still be unloaded.
/// This rule therefore only rules out the registered-only entry; a router's
/// `/v1/health` settles the rest, through [`health_has_loaded_model`].
pub fn listing_has_loaded_model(body: &str, expect: &str) -> bool {
    let Ok(listing) = serde_json::from_str::<Value>(body) else {
        return body.contains(expect);
    };
    listing
        .get("data")
        .or_else(|| listing.get("models"))
        .and_then(Value::as_array)
        .is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| entry_names(entry, expect) && entry_is_loaded(entry))
        })
}

/// Whether a `/v1/health` body lists `expect` among its loaded models.
///
/// `None` when the body does not report loaded models (a stock `llama-server`,
/// vLLM, a body that is not JSON), so the caller keeps the listing's verdict.
///
/// A Lemonade router reports `all_models_loaded` on `/v1/health` and keeps an
/// empty array there until a load finishes, which is what its own readiness
/// probe (`health_has_loaded_model` in `engines/lemonade/src/process.rs`)
/// reads. Unlike a `/v1/models` entry's `recipe_options`, it does not outlive an
/// unload.
pub fn health_has_loaded_model(body: &str, expect: &str) -> Option<bool> {
    let health = serde_json::from_str::<Value>(body).ok()?;
    let loaded = health.get("all_models_loaded")?.as_array()?;
    Some(loaded.iter().any(|entry| entry_names(entry, expect)))
}

/// Whether the endpoint's `/v1/health` agrees that `model` is loaded, once the
/// listing has said so.
///
/// A router's `recipe_options` in the listing survive an unload, so the listing alone can pass for a model the router would still
/// refuse with `model_not_loaded`. An endpoint whose health does not answer, or
/// does not report loaded models (a stock `llama-server`, vLLM, the mock
/// server), keeps the listing's verdict.
pub async fn health_confirms_loaded(
    client: &reqwest::Client,
    models_url: &str,
    model: &str,
    api_key: Option<&str>,
) -> bool {
    let Some(url) = health_url(models_url) else {
        return true;
    };
    let mut request = client.get(url).timeout(Duration::from_secs(10));
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    }
    let Ok(resp) = request.send().await else {
        return true;
    };
    if !resp.status().is_success() {
        return true;
    }
    let Ok(body) = resp.text().await else {
        return true;
    };
    health_has_loaded_model(&body, model).unwrap_or(true)
}

/// The `/v1/health` URL beside a `/v1/models` URL, or `None` for a URL that
/// does not end in `/models`.
pub fn health_url(models_url: &str) -> Option<String> {
    let base = models_url.trim_end_matches('/').strip_suffix("/models")?;
    Some(format!("{base}/health"))
}

fn entry_names(entry: &Value, expect: &str) -> bool {
    ["id", "model", "name", "model_name"]
        .into_iter()
        .filter_map(|field| entry.get(field).and_then(Value::as_str))
        .any(|name| name.contains(expect))
}

fn entry_is_loaded(entry: &Value) -> bool {
    entry.get("recipe_options").is_none_or(|options| {
        options
            .get("llamacpp_backend")
            .is_some_and(Value::is_string)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn listing(entries: &Value) -> String {
        json!({ "object": "list", "data": entries }).to_string()
    }

    #[test]
    fn a_registered_model_is_not_loaded_while_another_one_is() {
        // The reported failure: the router lists Qwen3 as registered while the
        // model it has loaded is still the previous scenario's Gemma.
        let body = listing(&json!([
            { "id": "Gemma-4-E4B-it-GGUF", "recipe_options": { "llamacpp_backend": "rocm" } },
            { "id": "Qwen3-0.6B-GGUF", "recipe_options": {} },
        ]));
        assert!(!listing_has_loaded_model(&body, "Qwen3-0.6B"));
        assert!(listing_has_loaded_model(&body, "Gemma-4-E4B-it"));
    }

    #[test]
    fn a_model_loaded_with_a_backend_is_ready() {
        let body = listing(&json!([
            { "id": "Qwen3-0.6B-GGUF", "recipe_options": { "llamacpp_backend": "vulkan" } },
        ]));
        assert!(listing_has_loaded_model(&body, "Qwen3-0.6B"));
    }

    #[test]
    fn an_entry_without_recipe_options_is_ready_by_name() {
        let body = listing(&json!([{ "id": "Qwen/Qwen3-0.6B", "object": "model" }]));
        assert!(listing_has_loaded_model(&body, "Qwen3-0.6B"));
    }

    #[test]
    fn recipe_options_without_a_backend_is_not_loaded() {
        let body = listing(&json!([
            { "id": "Qwen3-0.6B-GGUF", "recipe_options": { "ctx_size": 8192 } },
        ]));
        assert!(!listing_has_loaded_model(&body, "Qwen3-0.6B"));
    }

    #[test]
    fn a_null_backend_is_not_loaded() {
        let body = listing(&json!([
            { "id": "Qwen3-0.6B-GGUF", "recipe_options": { "llamacpp_backend": null } },
        ]));
        assert!(!listing_has_loaded_model(&body, "Qwen3-0.6B"));
    }

    #[test]
    fn the_model_field_alone_names_the_model() {
        let body = listing(&json!([{ "model": "Qwen3-0.6B-GGUF" }]));
        assert!(listing_has_loaded_model(&body, "Qwen3-0.6B"));
    }

    #[test]
    fn a_model_the_listing_does_not_name_is_not_ready() {
        let body = listing(&json!([{ "id": "Gemma-4-E4B-it-GGUF" }]));
        assert!(!listing_has_loaded_model(&body, "Qwen3-0.6B"));
    }

    #[test]
    fn the_models_key_and_the_name_field_are_read_too() {
        let body = json!({ "models": [{ "name": "Qwen3-0.6B-GGUF" }] }).to_string();
        assert!(listing_has_loaded_model(&body, "Qwen3-0.6B"));
    }

    #[test]
    fn a_body_that_is_not_json_falls_back_to_a_substring_match() {
        assert!(listing_has_loaded_model(
            "models: Qwen3-0.6B-GGUF",
            "Qwen3-0.6B"
        ));
        assert!(!listing_has_loaded_model("models: none", "Qwen3-0.6B"));
    }

    #[test]
    fn a_model_saved_with_a_backend_but_not_loaded_is_not_in_the_health_report() {
        // The listing alone cannot tell this entry from a loaded one, since a
        // saved `llamacpp_backend` survives an unload; the router's health
        // report, which lists only what is loaded, is what rules it out.
        let listing_body = listing(&json!([
            { "id": "Qwen3-0.6B-GGUF", "recipe_options": { "llamacpp_backend": "rocm" } },
        ]));
        assert!(listing_has_loaded_model(&listing_body, "Qwen3-0.6B"));
        let health = json!({
            "all_models_loaded": [
                { "model_name": "Gemma-4-E4B-it-GGUF", "recipe_options": { "llamacpp_backend": "rocm" } },
            ],
        })
        .to_string();
        assert_eq!(health_has_loaded_model(&health, "Qwen3-0.6B"), Some(false));
    }

    #[test]
    fn a_model_in_the_health_report_is_loaded() {
        let health = json!({
            "all_models_loaded": [{ "model_name": "Qwen3-0.6B-GGUF" }],
        })
        .to_string();
        assert_eq!(health_has_loaded_model(&health, "Qwen3-0.6B"), Some(true));
    }

    #[test]
    fn a_router_still_loading_reports_no_model() {
        let health = json!({ "all_models_loaded": [] }).to_string();
        assert_eq!(health_has_loaded_model(&health, "Qwen3-0.6B"), Some(false));
    }

    #[test]
    fn a_health_body_without_the_report_leaves_the_listing_verdict() {
        assert_eq!(
            health_has_loaded_model(r#"{"status":"ok"}"#, "Qwen3-0.6B"),
            None
        );
        assert_eq!(health_has_loaded_model("ok", "Qwen3-0.6B"), None);
        assert_eq!(
            health_has_loaded_model(r#"{"all_models_loaded":"none"}"#, "Qwen3-0.6B"),
            None
        );
    }

    #[test]
    fn the_health_url_sits_beside_the_models_url() {
        assert_eq!(
            health_url("http://127.0.0.1:11435/v1/models").as_deref(),
            Some("http://127.0.0.1:11435/v1/health")
        );
        assert_eq!(
            health_url("http://127.0.0.1:11435/v1/models/").as_deref(),
            Some("http://127.0.0.1:11435/v1/health")
        );
        assert_eq!(health_url("http://127.0.0.1:11435/v1/chat"), None);
    }

    /// Serves `status` and `body` to one request and returns the port.
    fn serve_once(status: &'static str, body: &'static str) -> u16 {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("cannot bind");
        let port = listener.local_addr().expect("no local address").port();
        std::thread::spawn(move || {
            use std::io::{Read as _, Write as _};
            let (mut stream, _) = listener.accept().expect("no request");
            let mut request = [0_u8; 1024];
            let _ = stream.read(&mut request).expect("cannot read the request");
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .expect("cannot answer");
        });
        port
    }

    async fn confirms(port: u16) -> bool {
        health_confirms_loaded(
            &reqwest::Client::new(),
            &format!("http://127.0.0.1:{port}/v1/models"),
            "Qwen3-0.6B",
            None,
        )
        .await
    }

    #[tokio::test]
    async fn a_router_that_reports_another_model_loaded_does_not_confirm() {
        let port = serve_once(
            "200 OK",
            r#"{"all_models_loaded":[{"model_name":"Gemma-4-E4B-it-GGUF"}]}"#,
        );
        assert!(!confirms(port).await);
    }

    #[tokio::test]
    async fn a_router_that_reports_the_model_loaded_confirms() {
        let port = serve_once(
            "200 OK",
            r#"{"all_models_loaded":[{"model_name":"Qwen3-0.6B-GGUF"}]}"#,
        );
        assert!(confirms(port).await);
    }

    #[tokio::test]
    async fn an_endpoint_without_a_health_report_keeps_the_listing_verdict() {
        // vLLM and a stock `llama-server` answer `/v1/health` without the
        // report, or not at all.
        assert!(confirms(serve_once("200 OK", r#"{"status":"ok"}"#)).await);
        assert!(confirms(serve_once("404 Not Found", r#"{"error":"no route"}"#)).await);
        let closed = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("cannot bind");
            listener.local_addr().expect("no local address").port()
        };
        assert!(confirms(closed).await);
    }

    #[test]
    fn json_without_a_model_list_is_not_ready() {
        assert!(!listing_has_loaded_model(
            r#"{"error":"Qwen3-0.6B"}"#,
            "Qwen3-0.6B"
        ));
    }
}
