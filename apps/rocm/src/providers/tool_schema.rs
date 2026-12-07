// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The ROCm tool schema the providers advertise to a model: the OpenAI
//! function-calling definitions ([`rocm_openai_tool_definitions`]) and the same
//! catalog reshaped for Anthropic's `tools` field ([`rocm_anthropic_tool_definitions`]).
//!
//! A leaf of the `providers` module: nothing here depends on the rest of it.

pub(super) fn rocm_openai_tool_definitions() -> Vec<serde_json::Value> {
    vec![
        rocm_openai_tool(
            "examine",
            "Read the current ROCm host, GPU, runtime, driver, and engine status.",
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "bridge_snapshot",
            "Read a full ROCm snapshot including examine data, engines, services, automations, and GPU telemetry.",
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "gpu_snapshot",
            "Read the current local AMD GPU telemetry snapshot when available.",
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "engines",
            "List available ROCm serving engines and whether each is installed.",
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "services",
            "List managed local model servers and their current status.",
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "service_logs",
            "Read the recent log output for a managed local model server.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "service_id": { "type": "string" },
                    "lines": { "type": "integer", "minimum": 1, "maximum": 500 }
                },
                "required": ["service_id"],
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "automations",
            "List watcher and automation status plus recent automation events.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "event_limit": { "type": "integer", "minimum": 1, "maximum": 64 }
                },
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "natural_language_plan",
            "Ask ROCm CLI to translate a natural-language ROCm request into a visible plan without executing it.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "request": { "type": "string" }
                },
                "required": ["request"],
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "path_exists",
            "Read whether an exact local filesystem path exists and whether its parent folder exists. Use this only to check user-provided install folders before requesting a ROCm install.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "port_status",
            "Read whether a local loopback TCP port is listening and whether a ROCm-managed service owns it. Use this for questions like whether something is running on port 8188 or the local model server port. Do not use it for non-local hosts.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "host": { "type": "string" },
                    "port": { "type": "integer", "minimum": 1, "maximum": 65535 }
                },
                "required": ["port"],
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "rocm_command",
            "Run or request a supported ROCm CLI command with argv-style arguments. Known read-only inspection commands may run immediately. Commands that install, start, serve, stop, delete, or change ROCm state are paused for user review before they run. Use this tool for mutating TheRock setup, including --prefix PATH when the user gives an install folder, --build-date YYYY-MM-DD or --version VERSION, config changes, ComfyUI install/start, engine install, vLLM management, and local LLM serve actions; do not request shell commands, CPU execution, or public network binds.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "args": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "maxItems": 64
                    },
                    "reason": { "type": "string" }
                },
                "required": ["args"],
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "update_check",
            "Check whether ROCm CLI knows about newer TheRock runtime versions.",
            serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        ),
        rocm_openai_tool(
            "install_sdk_dry_run",
            "Preview a TheRock SDK install without changing the machine.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "channel": { "type": "string", "enum": ["release", "nightly"] },
                    "format": { "type": "string", "enum": ["wheel", "tarball"] },
                    "prefix": { "type": "string" },
                    "version": { "type": "string" },
                    "build_date": { "type": "string" }
                },
                "additionalProperties": false
            }),
        ),
    ]
}

fn rocm_openai_tool(
    name: &str,
    description: &str,
    parameters: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        }
    })
}

pub(super) fn rocm_anthropic_tool_definitions() -> Vec<serde_json::Value> {
    rocm_openai_tool_definitions()
        .into_iter()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            Some(serde_json::json!({
                "name": function.get("name")?.clone(),
                "description": function.get("description")?.clone(),
                "input_schema": function.get("parameters")?.clone(),
            }))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `validate_chat_tool_call` refuses any tool call carrying an `arguments`
    /// field, which is only safe while no tool declares one.
    #[test]
    fn no_rocm_tool_declares_an_arguments_parameter() {
        let tools = rocm_openai_tool_definitions();
        assert!(!tools.is_empty(), "the tool catalog is not empty");
        for tool in tools {
            let function = &tool["function"];
            assert!(
                function["parameters"]["properties"].is_object(),
                "tool {} has a properties object",
                function["name"]
            );
            assert!(
                function["parameters"]["properties"]
                    .get("arguments")
                    .is_none(),
                "tool {} declares an `arguments` parameter",
                function["name"]
            );
        }
    }

    fn names_of(definitions: &[serde_json::Value], at: &[&str]) -> Vec<String> {
        definitions
            .iter()
            .map(|tool| {
                let mut node = tool;
                for key in at {
                    node = &node[*key];
                }
                node.as_str().expect("tool name is a string").to_owned()
            })
            .collect()
    }

    /// The two chat stacks each advertise their own tool catalogue; this pins
    /// the names only (not descriptions or schemas), so a tool added to one
    /// catalogue without the other fails here instead of drifting silently.
    ///
    /// The sets are deliberately a subset relation rather than an equality:
    /// the dashboard's read set also carries `doctor` (its own name for the
    /// environment check; `examine` is registered there as an alias of it),
    /// which the CLI catalogue does not advertise. The dashboard's mutating
    /// tools (`ROCM_MUTATING_TOOL_NAMES`) are absent from the CLI catalogue on
    /// purpose: the CLI routes mutation through `rocm_command`, which does not
    /// run a state-changing command without approval (the `rocm_command` arm of
    /// `run_internal_mcp_call` in `chat/mcp_bridge.rs`; the dashboard's side of
    /// the same rule is `seam_rejects_mutating_rocm_command` in
    /// `dash_seam.rs`). The literal list is asserted as well, so editing both
    /// catalogues together is caught.
    #[test]
    fn cli_tool_catalogue_is_the_dash_read_set_minus_doctor() {
        use rocm_dash_tui::agent::{ROCM_MUTATING_TOOL_NAMES, ROCM_READ_TOOL_NAMES};
        use std::collections::BTreeSet;

        let openai = rocm_openai_tool_definitions();
        let cli_names = names_of(&openai, &["function", "name"]);
        let cli: BTreeSet<&str> = cli_names.iter().map(String::as_str).collect();
        assert_eq!(cli.len(), cli_names.len(), "no duplicate CLI tool names");

        let dash_read: BTreeSet<&str> = ROCM_READ_TOOL_NAMES.into_iter().collect();
        let dash_mutating: BTreeSet<&str> = ROCM_MUTATING_TOOL_NAMES.into_iter().collect();

        let mut dash_read_minus_doctor = dash_read.clone();
        assert!(dash_read_minus_doctor.remove("doctor"));
        assert_eq!(cli, dash_read_minus_doctor);
        assert_eq!(
            dash_read.difference(&cli).copied().collect::<Vec<_>>(),
            ["doctor"]
        );
        assert!(
            cli.is_disjoint(&dash_mutating),
            "mutation reaches the CLI only through rocm_command: {:?}",
            cli.intersection(&dash_mutating).collect::<Vec<_>>()
        );

        assert_eq!(
            cli_names,
            [
                "examine",
                "bridge_snapshot",
                "gpu_snapshot",
                "engines",
                "services",
                "service_logs",
                "automations",
                "natural_language_plan",
                "path_exists",
                "port_status",
                "rocm_command",
                "update_check",
                "install_sdk_dry_run",
            ]
        );
        assert_eq!(
            dash_mutating.iter().copied().collect::<Vec<_>>(),
            [
                "install_engine",
                "install_sdk",
                "launch_server",
                "stop_server",
                "watcher_disable",
                "watcher_enable",
            ]
        );

        let anthropic = rocm_anthropic_tool_definitions();
        assert_eq!(names_of(&anthropic, &["name"]), cli_names);
    }
}
