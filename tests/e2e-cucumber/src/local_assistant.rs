// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The rules `chat-40` in `chat.feature` judges a live local assistant by.
//!
//! They cover the service record it started, the backend its Lemonade server
//! loaded the model on, and what `rocm chat --tools --provider local` printed.
//! The steps fetch the record, the endpoint payloads and the command output;
//! these functions decide whether they are right, so that every rule, and the
//! way each can fail, has a test that needs no GPU.

use serde_json::Value;

use crate::model_id::model_ids_match;

/// What a chat reply from the local provider with ROCm tools on must contain.
pub const REQUIRED_CHAT_MARKERS: [&str; 3] =
    ["chat response", "provider: local", "rocm tools: enabled"];

/// What no reply may contain.
///
/// That is the CLI's two "nothing is serving" messages, and the two spellings of
/// a CPU path. The local assistant never falls back to the CPU, so a reply that
/// names one is a failure whatever else it says.
pub const FORBIDDEN_CHAT_MARKERS: [&str; 4] = [
    "No local assistant is running yet",
    "local provider has no ready managed service",
    "CPU fallback",
    "cpu_only",
];

/// The heading of the block a tools-on chat turn prints for the ROCm checks it
/// ran, and what that block says when the assistant requested none.
const TOOL_RESULTS_HEADING: &str = "ROCm checks used";
const NO_TOOL_REQUESTED: &str = "none requested";

/// A service record status that will not become ready by itself.
///
/// `stopped` is what the CLI reads a record as once the process behind a `ready`
/// one has gone, so it is how a server that died after serving shows up.
const FAILED_STATUSES: [&str; 4] = ["failed", "exited", "unreachable", "stopped"];

/// Whether a chat reply is the one a working local assistant gives.
///
/// `output` is the command's stdout and stderr together, so a message printed on
/// either stream is seen.
pub fn check_chat_output(output: &str) -> Result<(), String> {
    for marker in REQUIRED_CHAT_MARKERS {
        if !output.contains(marker) {
            return Err(format!("the chat output did not contain `{marker}`"));
        }
    }
    for marker in FORBIDDEN_CHAT_MARKERS {
        if output.contains(marker) {
            return Err(format!(
                "the chat output contained the forbidden `{marker}`"
            ));
        }
    }
    Ok(())
}

/// Whether a tools-on chat turn ran at least one ROCm check and listed it: the
/// "ROCm checks used" block is there, does not say none was requested, and has a
/// row under its heading.
///
/// The CLI prints the heading on a line of its own and then one row per tool call
/// at two spaces of indent, so a row is the line right under the heading that
/// starts with two spaces and then text (`append_chat_tool_results` in
/// `apps/rocm/src/chat/turn.rs`).
pub fn check_tool_results_listed(output: &str) -> Result<(), String> {
    let lines: Vec<&str> = output.lines().collect();
    let headings: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.trim_end() == TOOL_RESULTS_HEADING)
        .map(|(index, _)| index)
        .collect();
    if headings.is_empty() {
        return Err(format!(
            "the chat output has no `{TOOL_RESULTS_HEADING}` block"
        ));
    }
    if output.contains(NO_TOOL_REQUESTED) {
        return Err(format!(
            "the `{TOOL_RESULTS_HEADING}` block says `{NO_TOOL_REQUESTED}`"
        ));
    }
    let has_row = headings.iter().any(|&heading| {
        lines.get(heading + 1).is_some_and(|line| {
            line.strip_prefix("  ")
                .is_some_and(|row| row.starts_with(|c: char| !c.is_whitespace()))
        })
    });
    if !has_row {
        return Err(format!(
            "the `{TOOL_RESULTS_HEADING}` block lists no check: no row under its heading"
        ));
    }
    Ok(())
}

/// Where a service record stands: serving, still starting, or past saving.
#[derive(Debug, PartialEq, Eq)]
pub enum RecordStatus {
    Ready,
    Waiting(String),
    Failed(String),
}

/// The record's `status`, sorted into what a poll should do about it.
pub fn record_status(record: &Value) -> RecordStatus {
    let status = record
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("<missing>");
    if status == "ready" {
        RecordStatus::Ready
    } else if FAILED_STATUSES.contains(&status) {
        RecordStatus::Failed(status.to_owned())
    } else {
        RecordStatus::Waiting(status.to_owned())
    }
}

/// What one reading of the services listing says about the built-in assistant's
/// service.
#[derive(Debug, PartialEq, Eq)]
pub enum AssistantService {
    Ready(Value),
    /// The record's status, which will not recover, and the record.
    Failed(String, Value),
    Waiting(String, Value),
    /// No record for the assistant: the listing that held none.
    Missing(String),
    /// The listing itself could not be read: why, with what the command printed.
    /// Which of the services is up, if any, is then unknown.
    Unreadable(String),
}

/// Sort the output of `rocm services list --all --json` into what it says about
/// the assistant's service (the first lemonade record of `model_id`, which is the
/// newest, since the listing is newest first).
///
/// This is the one place that reads the listing, and it never fails: a command
/// that exited non-zero or printed nothing, or text that is not a JSON array of
/// records, is [`AssistantService::Unreadable`] and not a panic, so that the
/// step that asked reports it together with the service's log before teardown
/// deletes it.
pub fn sort_assistant_listing(
    model_id: &str,
    rc: i32,
    stdout: &str,
    stderr: &str,
) -> AssistantService {
    const COMMAND: &str = "`rocm services list --all --json`";
    if rc != 0 {
        return AssistantService::Unreadable(format!(
            "{COMMAND} exited {rc}:\n{stdout}\n--- stderr ---\n{stderr}"
        ));
    }
    let records: Value = match serde_json::from_str(stdout) {
        Ok(records) => records,
        Err(error) => {
            return AssistantService::Unreadable(format!(
                "{COMMAND} printed text that is not JSON ({error}):\n{stdout}"
            ));
        }
    };
    let Some(records) = records.as_array() else {
        return AssistantService::Unreadable(format!(
            "{COMMAND} printed JSON that is not a list of records:\n{stdout}"
        ));
    };
    let Some(record) = records.iter().find(|record| {
        record.get("engine").and_then(Value::as_str) == Some("lemonade")
            && record
                .get("canonical_model_id")
                .and_then(Value::as_str)
                .is_some_and(|model| model.eq_ignore_ascii_case(model_id))
    }) else {
        return AssistantService::Missing(stdout.to_owned());
    };
    match record_status(record) {
        RecordStatus::Ready => AssistantService::Ready(record.clone()),
        RecordStatus::Failed(status) => AssistantService::Failed(status, record.clone()),
        RecordStatus::Waiting(status) => AssistantService::Waiting(status, record.clone()),
    }
}

/// Whether a service record is a Lemonade server started under the
/// `gpu_required` policy, with an endpoint and a model to serve.
///
/// A record that says anything else is not a GPU-required assistant, however
/// well it answers: the policy is what refuses a CPU path.
pub fn check_service_record(record: &Value) -> Result<(), String> {
    let engine = record.get("engine").and_then(Value::as_str);
    if engine != Some("lemonade") {
        return Err(format!("expected a lemonade service, got {engine:?}"));
    }
    let policy = record.get("device_policy").and_then(Value::as_str);
    if policy != Some("gpu_required") {
        return Err(format!(
            "the service did not record the gpu_required device policy, got {policy:?}"
        ));
    }
    let endpoint = record.get("endpoint_url").and_then(Value::as_str);
    if !endpoint.is_some_and(|url| url.starts_with("http://")) {
        return Err(format!("the service endpoint is invalid: {endpoint:?}"));
    }
    let model = record.get("canonical_model_id").and_then(Value::as_str);
    if model.is_none_or(|model| model.trim().is_empty()) {
        return Err("the service record has no canonical_model_id".to_owned());
    }
    Ok(())
}

/// The `/v1` root of a service's endpoint, which is where Lemonade serves
/// `/health` and `/models` from.
pub fn api_root(endpoint_url: &str) -> String {
    let endpoint = endpoint_url.trim_end_matches('/');
    if endpoint.ends_with("/v1") {
        endpoint.to_owned()
    } else {
        format!("{endpoint}/v1")
    }
}

/// Which of a Lemonade server's two listings a payload came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Listing {
    /// `/v1/health`: its `all_models_loaded` array is the models in memory.
    Health,
    /// `/v1/models`: its `data` array, where a direct `llama-server` route
    /// reports no backend of its own.
    Models,
}

/// What a listing says about the model the scenario served.
#[derive(Debug, PartialEq, Eq)]
pub enum Loaded {
    /// The payload does not list the model, or is not readable.
    NotListed,
    /// The model is listed, on the backend the entry names, if it names one.
    Listed(Option<String>),
}

/// The entry in `body` for any of `model_names`, and the backend it names.
///
/// An entry's names are compared as the harness compares every served model
/// ([`model_ids_match`]): Lemonade may list the GGUF file, not the id it was
/// asked for. The backend is `recipe_options.llamacpp_backend`, or the same key
/// on the entry itself.
pub fn loaded_model(body: &str, model_names: &[&str], listing: Listing) -> Loaded {
    let Ok(payload) = serde_json::from_str::<Value>(body) else {
        return Loaded::NotListed;
    };
    let key = match listing {
        Listing::Health => "all_models_loaded",
        Listing::Models => "data",
    };
    let Some(entries) = payload.get(key).and_then(Value::as_array) else {
        return Loaded::NotListed;
    };
    entries
        .iter()
        .find(|entry| entry_is_for(entry, model_names))
        .map_or(Loaded::NotListed, |entry| {
            Loaded::Listed(entry_backend(entry))
        })
}

/// Whether a listing entry is for one of `model_names`.
///
/// This is not `entry_names` in `model_listing.rs`, which
/// [`crate::model_listing::health_has_loaded_model`] and
/// [`crate::model_listing::listing_has_loaded_model`] (the serve scenarios'
/// readiness wait) are built on: that is a case-sensitive `contains` of one name,
/// so it does not find the model where Lemonade lists the GGUF file in place of
/// the id it was asked for, and what those answer is a bool where this gives the
/// entry's backend. Widening it to this match would change what every serve
/// readiness wait accepts. Where an entry carries the id the two agree (tested
/// in `local_assistant.rs`).
fn entry_is_for(entry: &Value, model_names: &[&str]) -> bool {
    ["model_name", "id", "model", "name"]
        .into_iter()
        .filter_map(|field| entry.get(field).and_then(Value::as_str))
        .any(|loaded| {
            model_names
                .iter()
                .any(|expected| model_ids_match(loaded, expected))
        })
}

fn entry_backend(entry: &Value) -> Option<String> {
    entry
        .get("recipe_options")
        .and_then(|options| options.get("llamacpp_backend"))
        .or_else(|| entry.get("llamacpp_backend"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// The GPU backend family a backend name belongs to: `rocm` for `rocm`,
/// `rocm-stable` and the like, `vulkan` for Vulkan, and nothing for the CPU or
/// any name this does not know.
pub fn gpu_backend_family(backend: &str) -> Option<&'static str> {
    let backend = backend.trim().to_ascii_lowercase();
    if backend.starts_with("rocm") {
        Some("rocm")
    } else if backend.starts_with("vulkan") {
        Some("vulkan")
    } else {
        None
    }
}

/// Whether the backend a listing reports for the model is a GPU backend, and
/// which one.
///
/// `/v1/health` must name it itself. A `/v1/models` entry of a direct
/// `llama-server` route names none, so there the engine's own record of the
/// backend it launched (`backend_requested` in its state file, `recorded`) is
/// what is judged. In both, the CPU is a failure: a `gpu_required` serve that
/// loaded the model there fell back, which the policy exists to refuse.
pub fn check_gpu_backend(
    entry_backend: Option<&str>,
    recorded: Option<&str>,
    listing: Listing,
) -> Result<&'static str, String> {
    let backend = match (entry_backend, listing) {
        (Some(backend), _) => backend,
        (None, Listing::Models) => recorded.ok_or_else(|| {
            "the model is listed with no backend and the engine recorded none".to_owned()
        })?,
        (None, Listing::Health) => {
            return Err("the health report lists the model with no backend".to_owned());
        }
    };
    gpu_backend_family(backend)
        .ok_or_else(|| format!("the model is loaded on the `{backend}` backend, not a GPU one"))
}

/// The `load_response.method` of a model served by the packaged `llama-server`.
///
/// The engine records it when it serves from Lemonade's `llama-server` directly
/// (`direct_llama.rs`). The router route records `lemonade-cli` instead
/// (`router_serve.rs`).
pub const DIRECT_ROUTE_METHOD: &str = "lemonade-packaged-llama-server";

/// How Lemonade served the model, which decides what can say it is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// A `llama-server` of the engine's own: it has no router to ask, so the
    /// model listing and the backend the engine recorded are all there is.
    Direct,
    /// A Lemonade router: only its `/v1/health` says what it has loaded.
    Router,
}

/// The route the engine's state file records. Anything but a confirmed direct
/// route, a missing or unreadable state included, is judged as a router, the
/// stricter of the two.
pub fn route_of(state: Option<&Value>) -> Route {
    let method = state
        .and_then(|state| state.get("load_response"))
        .and_then(|response| response.get("method"))
        .and_then(Value::as_str);
    if method == Some(DIRECT_ROUTE_METHOD) {
        Route::Direct
    } else {
        Route::Router
    }
}

/// Whether the endpoint's answers show the model loaded on a GPU backend, and
/// which one.
///
/// `health` and `models` are the bodies of `/v1/health` and `/v1/models` where
/// each answered, and `recorded` is the backend the engine wrote to its state
/// file.
///
/// Only one of the two is consulted. A router's `/v1/models` carries the options
/// it saved for a model, and they outlive an unload, as does the backend the
/// engine recorded; neither shows that a model is in memory now. So for a router
/// `/v1/health` alone decides, and a `/v1/models` entry that looks fine cannot
/// make up for health that lists no model or one on the CPU. A direct route has
/// no router health to ask and is judged from its model listing.
pub fn check_endpoint(
    route: Route,
    health: Option<&str>,
    models: Option<&str>,
    model_names: &[&str],
    recorded: Option<&str>,
) -> Result<&'static str, String> {
    let (body, listing, source) = match route {
        Route::Router => (health, Listing::Health, "/v1/health"),
        Route::Direct => (models, Listing::Models, "/v1/models"),
    };
    let body = body.ok_or_else(|| format!("{source} did not answer"))?;
    match loaded_model(body, model_names, listing) {
        Loaded::NotListed => Err(format!("{source} does not list {model_names:?} as loaded")),
        Loaded::Listed(backend) => check_gpu_backend(backend.as_deref(), recorded, listing)
            .map_err(|why| format!("{source}: {why}")),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const MODEL: &str = "Qwen3-4B-Instruct-2507-GGUF";

    fn health(backend: &str) -> String {
        json!({"all_models_loaded": [{
            "model_name": MODEL,
            "recipe_options": {"llamacpp_backend": backend},
        }]})
        .to_string()
    }

    fn record() -> Value {
        json!({
            "engine": "lemonade",
            "status": "ready",
            "device_policy": "gpu_required",
            "endpoint_url": "http://127.0.0.1:11442/v1",
            "canonical_model_id": MODEL,
        })
    }

    #[test]
    fn a_reply_with_the_three_markers_and_none_forbidden_passes() {
        let reply =
            "chat response\n  provider: local\n  model: qwen\n  rocm tools: enabled\n\nhello";
        assert_eq!(check_chat_output(reply), Ok(()));
    }

    #[test]
    fn a_reply_missing_any_one_required_marker_fails_naming_it() {
        let reply = "chat response\n  provider: local\n  model: qwen\n  rocm tools: enabled\n";
        for marker in REQUIRED_CHAT_MARKERS {
            let err = check_chat_output(&reply.replace(marker, "")).unwrap_err();
            assert!(err.contains(marker), "{err}");
        }
    }

    #[test]
    fn a_reply_holding_any_one_forbidden_marker_fails_naming_it() {
        let reply = "chat response\n  provider: local\n  rocm tools: enabled\n";
        for marker in FORBIDDEN_CHAT_MARKERS {
            let err = check_chat_output(&format!("{reply}\n{marker}\n")).unwrap_err();
            assert!(err.contains(marker), "{err}");
        }
    }

    #[test]
    fn a_turn_that_ran_a_check_lists_it_and_one_that_ran_none_does_not() {
        let ran = "chat response\n\nROCm checks used\n  Model catalog: ok\n";
        assert_eq!(check_tool_results_listed(ran), Ok(()));
        let none = "chat response\n\nROCm checks used\n  none requested\n";
        assert!(check_tool_results_listed(none).is_err());
        assert!(check_tool_results_listed("chat response\n\nhello").is_err());
    }

    #[test]
    fn the_heading_alone_is_not_a_listed_check() {
        // `append_chat_tool_results` in `apps/rocm/src/chat/turn.rs` prints the
        // heading, then one row per tool call at two spaces (`<label>: done`,
        // `<label>: reported an error`, `<label>: needs your review`), each
        // followed by its detail at four. Nothing under the heading, or only
        // something that is not a row, lists no check.
        let cases = [
            (
                "the heading ends the output",
                "chat response\n\nROCm checks used\n",
            ),
            (
                "a blank line follows",
                "ROCm checks used\n\nchat response\n",
            ),
            (
                "an unindented line follows",
                "ROCm checks used\nchat response\n",
            ),
            (
                "only a detail follows",
                "ROCm checks used\n    stray detail\n",
            ),
            (
                "the heading is inside a sentence",
                "see the ROCm checks used above\n  x: done\n",
            ),
        ];
        for (what, output) in cases {
            assert!(check_tool_results_listed(output).is_err(), "{what}");
        }
    }

    #[test]
    fn a_row_under_the_heading_lists_a_check() {
        for row in [
            "  Model catalog: done\n    detail",
            "  Model catalog: reported an error",
            "  Install ROCm: needs install folder\n    not run: choose an install folder",
            "  Remove ROCm: needs your review",
        ] {
            let output = format!("chat response\n\nROCm checks used\n{row}\n");
            assert_eq!(check_tool_results_listed(&output), Ok(()), "{row}");
        }
    }

    #[test]
    fn a_ready_lemonade_record_under_gpu_required_passes() {
        assert_eq!(check_service_record(&record()), Ok(()));
        assert_eq!(record_status(&record()), RecordStatus::Ready);
    }

    #[test]
    fn a_record_that_is_not_a_gpu_required_lemonade_service_is_refused() {
        let cases = [
            ("engine", json!("vllm")),
            ("device_policy", json!("cpu_only")),
            ("device_policy", Value::Null),
            ("endpoint_url", json!("https://127.0.0.1:1/v1")),
            ("endpoint_url", Value::Null),
            ("canonical_model_id", json!("  ")),
            ("canonical_model_id", Value::Null),
        ];
        for (field, value) in cases {
            let mut broken = record();
            broken[field] = value.clone();
            let err = check_service_record(&broken).unwrap_err();
            assert!(
                !err.is_empty(),
                "`{field}` = {value} must be refused, got Ok"
            );
        }
    }

    #[test]
    fn a_status_is_sorted_into_ready_waiting_or_failed() {
        for (status, expected) in [
            ("ready", RecordStatus::Ready),
            ("starting", RecordStatus::Waiting("starting".to_owned())),
            ("failed", RecordStatus::Failed("failed".to_owned())),
            ("exited", RecordStatus::Failed("exited".to_owned())),
            (
                "unreachable",
                RecordStatus::Failed("unreachable".to_owned()),
            ),
            ("stopped", RecordStatus::Failed("stopped".to_owned())),
        ] {
            let mut record = record();
            record["status"] = json!(status);
            assert_eq!(record_status(&record), expected, "status {status}");
        }
        assert_eq!(
            record_status(&json!({})),
            RecordStatus::Waiting("<missing>".to_owned())
        );
    }

    #[test]
    fn the_api_root_ends_in_v1_whether_or_not_the_endpoint_does() {
        assert_eq!(api_root("http://127.0.0.1:1/v1"), "http://127.0.0.1:1/v1");
        assert_eq!(api_root("http://127.0.0.1:1/v1/"), "http://127.0.0.1:1/v1");
        assert_eq!(api_root("http://127.0.0.1:1"), "http://127.0.0.1:1/v1");
    }

    #[test]
    fn a_health_entry_names_the_backend_the_model_loaded_on() {
        assert_eq!(
            loaded_model(&health("rocm"), &["qwen", MODEL], Listing::Health),
            Loaded::Listed(Some("rocm".to_owned()))
        );
    }

    #[test]
    fn the_model_is_found_under_the_file_name_lemonade_lists_it_by() {
        let body = json!({"all_models_loaded": [{
            "model_name": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "llamacpp_backend": "vulkan",
        }]})
        .to_string();
        assert_eq!(
            loaded_model(&body, &[MODEL], Listing::Health),
            Loaded::Listed(Some("vulkan".to_owned()))
        );
    }

    #[test]
    fn the_entry_match_finds_a_listed_file_name_the_readiness_wait_does_not() {
        // The one place the two matches differ: Lemonade lists the GGUF file.
        let body = json!({"all_models_loaded": [{
            "model_name": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "llamacpp_backend": "vulkan",
        }]})
        .to_string();
        assert_eq!(
            crate::model_listing::health_has_loaded_model(&body, MODEL),
            Some(false)
        );
        assert!(matches!(
            loaded_model(&body, &[MODEL], Listing::Health),
            Loaded::Listed(_)
        ));
    }

    #[test]
    fn the_entry_match_agrees_with_the_readiness_wait_where_an_entry_carries_the_id() {
        let cases = [
            ("the id itself", MODEL, true),
            (
                "the id inside a longer name",
                "Qwen3-4B-Instruct-2507-GGUF-extra",
                true,
            ),
            ("another model", "Qwen3-0.6B-GGUF", false),
            ("another family", "Llama-3-8B-Instruct", false),
        ];
        for (what, name, listed) in cases {
            let body = json!({"all_models_loaded": [{
                "model_name": name,
                "recipe_options": {"llamacpp_backend": "rocm"},
            }]})
            .to_string();
            assert_eq!(
                crate::model_listing::health_has_loaded_model(&body, MODEL),
                Some(listed),
                "the readiness wait, {what}"
            );
            assert_eq!(
                loaded_model(&body, &[MODEL], Listing::Health) != Loaded::NotListed,
                listed,
                "the entry match, {what}"
            );
        }
        // Nothing loaded: both say so.
        let none = json!({"all_models_loaded": []}).to_string();
        assert_eq!(
            crate::model_listing::health_has_loaded_model(&none, MODEL),
            Some(false)
        );
        assert_eq!(
            loaded_model(&none, &[MODEL], Listing::Health),
            Loaded::NotListed
        );
    }

    #[test]
    fn another_model_a_wrong_listing_or_a_body_that_is_not_json_is_not_listed() {
        let other = json!({"all_models_loaded": [{
            "model_name": "Qwen3-0.6B-GGUF",
            "recipe_options": {"llamacpp_backend": "rocm"},
        }]})
        .to_string();
        assert_eq!(
            loaded_model(&other, &[MODEL], Listing::Health),
            Loaded::NotListed
        );
        assert_eq!(
            loaded_model(&health("rocm"), &[MODEL], Listing::Models),
            Loaded::NotListed
        );
        assert_eq!(
            loaded_model("not json", &[MODEL], Listing::Health),
            Loaded::NotListed
        );
    }

    #[test]
    fn a_models_entry_with_no_recipe_options_is_listed_with_no_backend() {
        let body = json!({"data": [{"id": MODEL}]}).to_string();
        assert_eq!(
            loaded_model(&body, &[MODEL], Listing::Models),
            Loaded::Listed(None)
        );
    }

    #[test]
    fn a_backend_that_only_contains_rocm_is_not_a_rocm_backend() {
        // A family is named by the backend's start: the CPU does not become a
        // GPU backend by mentioning ROCm somewhere in its name.
        for backend in ["cpu-with-rocm-offload", "not-rocm", "xrocm"] {
            assert_eq!(gpu_backend_family(backend), None, "{backend}");
            assert!(
                check_gpu_backend(Some(backend), None, Listing::Health).is_err(),
                "{backend}"
            );
        }
    }

    #[test]
    fn a_rocm_or_vulkan_backend_passes_and_a_cpu_backend_is_refused() {
        for (backend, family) in [
            ("rocm", "rocm"),
            ("ROCm-Stable", "rocm"),
            (" rocm-nightly ", "rocm"),
            ("vulkan", "vulkan"),
        ] {
            assert_eq!(
                check_gpu_backend(Some(backend), None, Listing::Health),
                Ok(family),
                "backend {backend:?}"
            );
        }
        for backend in ["cpu", "CPU", "metal", ""] {
            assert!(
                check_gpu_backend(Some(backend), None, Listing::Health).is_err(),
                "backend {backend:?} must be refused"
            );
        }
    }

    /// A `/v1/models` body listing the model with the options a router saved
    /// for it, or with none (a direct `llama-server`'s entry).
    fn models(backend: Option<&str>) -> String {
        let entry = backend.map_or_else(
            || json!({"id": MODEL}),
            |backend| json!({"id": MODEL, "recipe_options": {"llamacpp_backend": backend}}),
        );
        json!({"data": [entry]}).to_string()
    }

    fn other_model_health() -> String {
        json!({"all_models_loaded": [{
            "model_name": "Qwen3-0.6B-GGUF",
            "recipe_options": {"llamacpp_backend": "rocm"},
        }]})
        .to_string()
    }

    fn check(
        route: Route,
        health: Option<&str>,
        models: Option<&str>,
        recorded: Option<&str>,
    ) -> Result<&'static str, String> {
        check_endpoint(route, health, models, &[MODEL], recorded)
    }

    fn listing_with(records: &Value) -> String {
        records.to_string()
    }

    fn lemonade_record(status: &str) -> Value {
        json!({"engine": "lemonade", "canonical_model_id": MODEL, "status": status})
    }

    #[test]
    fn the_assistants_record_is_found_whatever_the_case_of_its_model_id() {
        let record = json!({
            "engine": "lemonade",
            "canonical_model_id": MODEL.to_ascii_lowercase(),
            "status": "ready",
        });
        assert_eq!(
            sort_assistant_listing(MODEL, 0, &json!([record]).to_string(), ""),
            AssistantService::Ready(record)
        );
    }

    #[test]
    fn a_listing_that_cannot_be_read_is_unreadable_not_a_panic() {
        // Each of these used to panic where it was read, before anything quoted
        // the service's log.
        let list = listing_with(&json!([lemonade_record("ready")]));
        let cases = [
            ("a non-zero exit", 1, list.as_str(), "exploded"),
            ("a non-zero exit with no output", 2, "", ""),
            ("no output", 0, "", ""),
            ("text that is not JSON", 0, "not json at all", ""),
            ("a cut-off list", 0, "[{\"engine\": \"lemon", ""),
            ("an object, not a list", 0, "{\"error\": \"no\"}", ""),
            ("a bare string", 0, "\"ready\"", ""),
        ];
        for (what, rc, stdout, stderr) in cases {
            let sorted = sort_assistant_listing(MODEL, rc, stdout, stderr);
            assert!(
                matches!(&sorted, AssistantService::Unreadable(why) if why.contains("rocm services list")),
                "{what}: {sorted:?}"
            );
        }
    }

    #[test]
    fn what_could_not_be_read_is_quoted_with_the_command_s_output() {
        let AssistantService::Unreadable(why) =
            sort_assistant_listing(MODEL, 3, "partial out", "exploded here")
        else {
            panic!("a non-zero exit is unreadable");
        };
        for part in ["exited 3", "partial out", "exploded here"] {
            assert!(why.contains(part), "{part:?} missing from {why}");
        }
    }

    #[test]
    fn a_readable_listing_is_sorted_by_the_assistants_record() {
        let sort = |records: &Value| sort_assistant_listing(MODEL, 0, &listing_with(records), "");
        assert_eq!(
            sort(&json!([lemonade_record("ready")])),
            AssistantService::Ready(lemonade_record("ready"))
        );
        assert_eq!(
            sort(&json!([lemonade_record("starting")])),
            AssistantService::Waiting("starting".to_owned(), lemonade_record("starting"))
        );
        assert_eq!(
            sort(&json!([lemonade_record("stopped")])),
            AssistantService::Failed("stopped".to_owned(), lemonade_record("stopped"))
        );
        // The newest record, the first, is the service the scenario started.
        assert!(matches!(
            sort(&json!([
                lemonade_record("failed"),
                lemonade_record("ready")
            ])),
            AssistantService::Failed(..)
        ));
        // Another engine's record, or another model's, is not the assistant.
        let other_engine =
            json!({"engine": "vllm", "canonical_model_id": MODEL, "status": "ready"});
        let other_model =
            json!({"engine": "lemonade", "canonical_model_id": "Other", "status": "ready"});
        for records in [json!([]), json!([other_engine]), json!([other_model])] {
            assert!(
                matches!(sort(&records), AssistantService::Missing(_)),
                "{records}"
            );
        }
    }

    #[test]
    fn a_router_is_judged_by_its_health_alone() {
        let saved = models(Some("rocm"));
        // Health agrees: a models listing that says nothing, or something else,
        // changes no verdict.
        assert_eq!(
            check(Route::Router, Some(&health("rocm")), None, None),
            Ok("rocm")
        );
        assert_eq!(
            check(Route::Router, Some(&health("vulkan")), Some(&saved), None),
            Ok("vulkan")
        );
        assert_eq!(
            check(
                Route::Router,
                Some(&health("rocm")),
                Some(&models(Some("cpu"))),
                None
            ),
            Ok("rocm")
        );
    }

    #[test]
    fn a_models_listing_that_looks_fine_does_not_outvote_a_router_that_says_otherwise() {
        let saved = models(Some("rocm"));
        let cases = [
            // The router lists another model as loaded: the saved options for this
            // one are what an unloaded model keeps.
            ("health lists another model", Some(other_model_health())),
            ("health lists it on the CPU", Some(health("cpu"))),
            (
                "health lists it with no backend",
                Some(json!({"all_models_loaded": [{"model_name": MODEL}]}).to_string()),
            ),
            (
                "health lists nothing",
                Some(json!({"all_models_loaded": []}).to_string()),
            ),
            ("health is not readable", Some("not json".to_owned())),
            ("health did not answer", None),
        ];
        for (what, health) in cases {
            assert!(
                check(Route::Router, health.as_deref(), Some(&saved), Some("rocm")).is_err(),
                "{what}: a router must fail whatever /v1/models and the recorded backend say"
            );
        }
    }

    #[test]
    fn a_direct_route_is_judged_by_its_models_listing_and_not_by_health() {
        // No backend on the entry: the engine's recorded one stands in for it.
        assert_eq!(
            check(
                Route::Direct,
                None,
                Some(&models(None)),
                Some("rocm-stable")
            ),
            Ok("rocm")
        );
        assert_eq!(
            check(
                Route::Direct,
                Some(&health("cpu")),
                Some(&models(Some("vulkan"))),
                None
            ),
            Ok("vulkan")
        );
        // What the listing or the record says against a GPU still fails it.
        assert!(
            check(
                Route::Direct,
                None,
                Some(&models(Some("cpu"))),
                Some("rocm")
            )
            .is_err()
        );
        assert!(check(Route::Direct, None, Some(&models(None)), Some("cpu")).is_err());
        assert!(check(Route::Direct, None, Some(&models(None)), None).is_err());
        assert!(check(Route::Direct, Some(&health("rocm")), None, Some("rocm")).is_err());
    }

    #[test]
    fn only_a_confirmed_direct_route_is_judged_as_one() {
        let state = |method: &str| json!({"load_response": {"method": method}});
        assert_eq!(route_of(Some(&state(DIRECT_ROUTE_METHOD))), Route::Direct);
        assert_eq!(route_of(Some(&state("lemonade-cli"))), Route::Router);
        assert_eq!(route_of(Some(&json!({"status": "ready"}))), Route::Router);
        assert_eq!(route_of(None), Route::Router);
    }

    #[test]
    fn health_must_name_the_backend_but_models_may_fall_back_to_the_record() {
        assert!(check_gpu_backend(None, Some("rocm"), Listing::Health).is_err());
        assert_eq!(
            check_gpu_backend(None, Some("rocm-stable"), Listing::Models),
            Ok("rocm")
        );
        assert!(check_gpu_backend(None, Some("cpu"), Listing::Models).is_err());
        assert!(check_gpu_backend(None, None, Listing::Models).is_err());
        // The entry's own backend wins over the record's.
        assert!(check_gpu_backend(Some("cpu"), Some("rocm"), Listing::Models).is_err());
    }
}
