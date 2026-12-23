// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `serve-90` and `serve-96` in `model_serving.feature`: the vLLM server
//! the CLI started runs inside the managed TheRock runtime, and its service log
//! starts with the socket snapshots rocm took around the launch.
//!
//! The scenario takes the server from `rocm services list --json`, the way a
//! user would: the service record names the engine's state file, and the state
//! file names the server process and the runtime the engine started it for. The
//! rules that judge the process's `/proc/<pid>/environ` and `/proc/<pid>/maps`
//! against that runtime are in [`e2e_cucumber::vllm_server_env`], where their own
//! tests run.
//!
//! A failure prints the rule that broke and, for the libraries, what was loaded
//! and where from. It never prints the process environment, which may hold an
//! endpoint key.

use std::path::Path;

use cucumber::then;
use e2e_cucumber::vllm_port_evidence::{ProbeLine, check_port_evidence_head};
use e2e_cucumber::vllm_server_env::{
    MATH_MODULES, RecordedRuntime, check_loaded_modules, check_managed_env, loaded_modules,
    managed_module_roots, parse_environ, recorded_runtime, sibling_sdk_dirs,
};
use serde_json::Value;

use crate::E2eWorld;

/// The service record of the vLLM service this scenario started, as
/// `rocm services list --json` prints it.
fn served_vllm_record(world: &E2eWorld) -> Value {
    let model = world.model_name.clone().unwrap_or_default().to_lowercase();
    assert!(
        !model.is_empty(),
        "no model was served by an earlier step, so there is no service to inspect"
    );
    let (stdout, stderr, rc) = crate::run_rocm(world, &["services", "list", "--json"]);
    assert_eq!(rc, 0, "`rocm services list --json` failed:\n{stderr}");
    let records: Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("services list --json did not parse: {e}\n{stdout}"));
    let record = records
        .as_array()
        .into_iter()
        .flatten()
        .find(|record| {
            record.get("engine").and_then(Value::as_str) == Some("vllm")
                && ["model_ref", "canonical_model_id", "served_model_id"]
                    .iter()
                    .filter_map(|key| record.get(*key).and_then(Value::as_str))
                    .any(|value| value.to_lowercase().contains(&model))
        })
        .unwrap_or_else(|| {
            panic!("`rocm services list --json` lists no vLLM service for {model}:\n{stdout}")
        });
    record.clone()
}

/// The runtime the engine recorded for the vLLM service this scenario started,
/// read from the state file its service record names.
fn served_runtime(world: &E2eWorld) -> RecordedRuntime {
    let record = served_vllm_record(world);
    let state_path = record
        .get("engine_state_path")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("the service record names no engine_state_path:\n{record}"));
    let text = std::fs::read_to_string(state_path)
        .unwrap_or_else(|e| panic!("cannot read the engine state {state_path}: {e}"));
    let state: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("the engine state {state_path} did not parse: {e}"));
    recorded_runtime(&state).unwrap_or_else(|why| {
        panic!(
            "the vLLM service is not backed by a managed TheRock runtime: {why}. A server \
             started through an external ROCM_CLI_VLLM_COMMAND or ROCM_CLI_VLLM_PYTHON \
             records none.\nengine state {state_path}: {state}"
        )
    })
}

#[then("the vLLM server process runs in the managed runtime's SDK environment")]
async fn vllm_server_runs_in_the_managed_environment(world: &mut E2eWorld) {
    let runtime = served_runtime(world);
    let environ_path = format!("/proc/{}/environ", runtime.pid);
    let bytes =
        std::fs::read(&environ_path).unwrap_or_else(|e| panic!("cannot read {environ_path}: {e}"));
    check_managed_env(&parse_environ(&bytes), &runtime).unwrap_or_else(|why| {
        panic!(
            "the vLLM server (pid {}) does not run in its runtime's environment: {why}",
            runtime.pid
        )
    });
}

#[then("the ROCm libraries the vLLM server loaded come from the managed SDK")]
async fn vllm_server_loaded_the_managed_libraries(world: &mut E2eWorld) {
    let runtime = served_runtime(world);
    let maps_path = format!("/proc/{}/maps", runtime.pid);
    let bytes =
        std::fs::read(&maps_path).unwrap_or_else(|e| panic!("cannot read {maps_path}: {e}"));
    let modules = loaded_modules(&String::from_utf8_lossy(&bytes), &MATH_MODULES);
    let root = Path::new(&runtime.root);
    let roots = managed_module_roots(
        root,
        |path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf()),
        &sibling_sdk_dirs(root),
    );
    check_loaded_modules(&modules, &MATH_MODULES, &roots).unwrap_or_else(|why| {
        panic!(
            "the vLLM server (pid {}) did not load its ROCm libraries from the managed SDK: \
             {why}\nloaded: {modules:?}\nallowed folders: {roots:?}",
            runtime.pid
        )
    });
}

#[then("the vLLM service log starts with the socket snapshots rocm took around the launch")]
async fn vllm_log_starts_with_the_port_evidence(world: &mut E2eWorld) {
    let record = served_vllm_record(world);
    let log_path = record
        .get("log_path")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("the service record names no log_path:\n{record}"));
    let log = std::fs::read_to_string(log_path)
        .unwrap_or_else(|e| panic!("cannot read the service log {log_path}: {e}"));
    let probe = check_port_evidence_head(&log)
        .unwrap_or_else(|why| panic!("the service log {log_path} has no port evidence: {why}"));
    // On a real runtime the probe has an interpreter and a vLLM to read, so a line
    // saying it could not report the options is a failure of the evidence too.
    assert_eq!(
        probe,
        ProbeLine::Options,
        "the service log {log_path} has no bind options line: {probe:?}"
    );
}
