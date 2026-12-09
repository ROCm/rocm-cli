// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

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
/// `expect` is matched as a substring of an entry's `id`, `model` or `name`,
/// as the plain-text check this replaces matched it in the whole body. A body
/// that is not JSON falls back to that plain-text check, since no entry can be
/// read from it.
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

fn entry_names(entry: &Value, expect: &str) -> bool {
    ["id", "model", "name"]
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
    fn json_without_a_model_list_is_not_ready() {
        assert!(!listing_has_loaded_model(
            r#"{"error":"Qwen3-0.6B"}"#,
            "Qwen3-0.6B"
        ));
    }
}
