// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The reads every engine crate makes of its own service state file.
//!
//! The state file is written whole with `rocm_core::write_json_state_file` and
//! patched with `rocm_core::merge_json_state_file`, both under the state
//! directory's lock; the engine crates call those directly. What lives here is
//! the read side, so a malformed field is judged the same way for every engine.

use anyhow::{Context, Result};
use rocm_core::format_http_base_url;
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Read and parse a service state file.
///
/// # Errors
///
/// Returns an error when the file cannot be read or is not valid JSON.
pub fn read_service_state(path: &Path) -> Result<Value> {
    let text =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("failed to parse {}", path.display()))
}

/// The OpenAI-compatible base URL an engine serves on `host:port`.
#[must_use]
pub fn endpoint_url(host: &str, port: u16) -> String {
    format!("{}/v1", format_http_base_url(host, port))
}

/// The string at `key`, or `None` when it is absent, not a string, or blank.
///
/// A blank string is no value: a state file whose `endpoint_url` or `host` was
/// written empty must read as missing, not as an endpoint that cannot be dialled.
#[must_use]
pub fn value_string(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(ToOwned::to_owned)
}

/// The endpoint a state file records: its `endpoint_url`, else the one built
/// from `host` and `port`.
///
/// A `port` that does not fit a TCP port yields `None`; it is never truncated
/// into a different, valid port.
#[must_use]
pub fn endpoint_url_from_state(state: &Value) -> Option<String> {
    value_string(state, "endpoint_url").or_else(|| {
        let host = value_string(state, "host")?;
        let port = u16::try_from(state.get("port")?.as_u64()?).ok()?;
        Some(endpoint_url(&host, port))
    })
}

/// Whether a real inference request has succeeded against this service.
///
/// Latch and backoff bookkeeping lives in `rocm-core`, so what counts as
/// *listed* may differ per engine while what counts as *serving* does not. An
/// `endpoint_url` that is not an `http://host:port` URL is never verified, and
/// is not probed.
#[must_use]
pub fn inference_verified(
    state_path: &Path,
    state: Option<&Value>,
    endpoint_url: &str,
    model_ref: &str,
) -> bool {
    if rocm_core::net::parse_http_endpoint(endpoint_url).is_none() {
        return false;
    }
    rocm_core::engine_state_inference_verified(
        state_path,
        state,
        endpoint_url,
        model_ref,
        crate::resolve_endpoint_api_key().as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn value_string_drops_a_blank_string_and_anything_that_is_not_a_string() {
        let state = json!({"a": "x", "blank": "", "spaces": "  ", "n": 7});
        assert_eq!(value_string(&state, "a").as_deref(), Some("x"));
        assert_eq!(value_string(&state, "blank"), None);
        assert_eq!(value_string(&state, "spaces"), None);
        assert_eq!(value_string(&state, "n"), None);
        assert_eq!(value_string(&state, "missing"), None);
    }

    #[test]
    fn endpoint_url_from_state_prefers_the_recorded_endpoint() {
        let state = json!({"endpoint_url": "http://10.0.0.1:9/v1", "host": "h", "port": 1});
        assert_eq!(
            endpoint_url_from_state(&state).as_deref(),
            Some("http://10.0.0.1:9/v1")
        );
    }

    #[test]
    fn endpoint_url_from_state_builds_from_host_and_port_when_the_endpoint_is_blank_or_absent() {
        for state in [
            json!({"host": "127.0.0.1", "port": 8000}),
            json!({"endpoint_url": "", "host": "127.0.0.1", "port": 8000}),
            json!({"endpoint_url": "  ", "host": "127.0.0.1", "port": 8000}),
        ] {
            assert_eq!(
                endpoint_url_from_state(&state).as_deref(),
                Some("http://127.0.0.1:8000/v1")
            );
        }
    }

    #[test]
    fn endpoint_url_from_state_refuses_a_port_that_is_not_a_tcp_port() {
        // 65536 + 8000 truncates to a valid-looking 8000 under an `as u16` cast.
        for port in [
            json!(65_536 + 8000),
            json!(70_000),
            json!(-1),
            json!("8000"),
        ] {
            let state = json!({"host": "127.0.0.1", "port": port});
            assert_eq!(endpoint_url_from_state(&state), None, "port {port}");
        }
        assert_eq!(
            endpoint_url_from_state(&json!({"host": "127.0.0.1", "port": 65_535})).as_deref(),
            Some("http://127.0.0.1:65535/v1")
        );
    }

    #[test]
    fn endpoint_url_from_state_refuses_a_blank_host() {
        let state = json!({"host": " ", "port": 8000});
        assert_eq!(endpoint_url_from_state(&state), None);
    }

    #[test]
    fn read_service_state_names_the_file_it_could_not_read_or_parse() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.json");
        let error = read_service_state(&missing).unwrap_err();
        assert!(error.to_string().contains("failed to read"), "{error:#}");

        let torn = dir.path().join("torn.json");
        fs::write(&torn, "{\"status\":").unwrap();
        let error = read_service_state(&torn).unwrap_err();
        assert!(error.to_string().contains("failed to parse"), "{error:#}");

        let good = dir.path().join("good.json");
        fs::write(&good, "{\"status\":\"running\"}").unwrap();
        assert_eq!(read_service_state(&good).unwrap()["status"], "running");
    }

    #[test]
    fn inference_verified_reads_the_latch_and_never_probes_a_url_that_is_not_http() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("svc.json");
        let latched = json!({ rocm_core::INFERENCE_VERIFIED_STATE_KEY: 1 });
        fs::write(&path, latched.to_string()).unwrap();

        assert!(inference_verified(
            &path,
            Some(&latched),
            "http://127.0.0.1:1/v1",
            "m"
        ));
        // Not an `http://host:port` URL: refused whatever the state says, and
        // nothing is stamped into the state file by a probe that never ran.
        for url in [
            "",
            "not a url",
            "https://127.0.0.1:1/v1",
            "http://127.0.0.1/v1",
        ] {
            assert!(
                !inference_verified(&path, Some(&latched), url, "m"),
                "{url}"
            );
        }
        let unlatched = json!({});
        fs::write(&path, unlatched.to_string()).unwrap();
        assert!(!inference_verified(&path, Some(&unlatched), "", "m"));
        let after = read_service_state(&path).unwrap();
        assert_eq!(after, unlatched);
    }
}
