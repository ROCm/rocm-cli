// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Bin-side implementation of the dash execution seam.
//!
//! `rocm-dash-tui` (like `rocm-dash-core`) must stay free of `rocm-core`, which
//! `cargo xtask check-crate-edges` enforces; this module lives in the bin
//! (`apps/rocm`, which owns `rocm-core` and the tool engine) and implements the
//! rocm-core-free [`RocmToolExecutor`] boundary by reusing the existing bin
//! engine functions. Plain data in/out only — no dash internals leak here.
//!
//! A failed call is reported through `failure_text`, which keeps the whole chain of
//! causes. `execute_model_call`, which the dashboard agent's tools use, puts
//! `tool_policy.rs`'s `validate_model_chosen_tool_call` in front of `execute`, which
//! the operator's slash commands use.

use rocm_core::AppPaths;
use rocm_dash_tui::tool_exec::{ApprovalIntent, RocmToolExecutor, RocmToolOutcome};

use crate::{chat, providers};

/// Concrete tool executor injected into a live dash. Carries the resolved
/// [`AppPaths`] so read-only tool calls can be served in-process.
#[derive(Debug)]
pub(crate) struct BinToolExecutor {
    paths: AppPaths,
}

/// What the dashboard is shown for a failed call: the whole chain of causes, not
/// only the outermost context. `to_string()` keeps just that context, which
/// would drop the cause (a corrupt settings file's path and repair advice, the
/// reason a build date was refused) from what the operator and the model see.
/// Every error this seam reports goes through here, so the same refusal reads
/// the same before and after approval.
fn failure_text(error: &anyhow::Error) -> String {
    format!("{error:#}")
}

impl BinToolExecutor {
    pub(crate) const fn new(paths: AppPaths) -> Self {
        Self { paths }
    }
}

impl RocmToolExecutor for BinToolExecutor {
    fn execute(&self, name: &str, args: &serde_json::Value) -> RocmToolOutcome {
        let call = providers::ChatToolCall {
            id: None,
            name: name.to_owned(),
            arguments: args.clone(),
        };
        if let Err(e) = chat::validate_chat_tool_call(&call) {
            return RocmToolOutcome::Error(failure_text(&e));
        }
        if chat::chat_tool_call_is_read_only(&call) {
            match chat::run_internal_mcp_call(&self.paths, name, args.clone(), false) {
                Ok(v) => RocmToolOutcome::Result(v),
                Err(e) => RocmToolOutcome::Error(failure_text(&e)),
            }
        } else {
            match chat::chat_tool_approval_request(&call, None) {
                Ok(req) => RocmToolOutcome::ApprovalRequired(ApprovalIntent {
                    title: req.pending_title,
                    body: {
                        let mut b = vec![req.command_title];
                        if let Some(dc) = req.display_command {
                            b.push(dc);
                        }
                        b
                    },
                    name: name.to_owned(),
                    arguments: args.clone(),
                }),
                Err(e) => RocmToolOutcome::Error(failure_text(&e)),
            }
        }
    }

    /// The dashboard agent's own tool calls. The approval body built by
    /// [`Self::execute`] shows the command line, which the operator may copy,
    /// so a model-chosen value is held to `validate_model_chosen_tool_call`
    /// first; a slash command the operator typed goes to [`Self::execute`]
    /// directly and is not.
    fn execute_model_call(&self, name: &str, args: &serde_json::Value) -> RocmToolOutcome {
        let call = providers::ChatToolCall {
            id: None,
            name: name.to_owned(),
            arguments: args.clone(),
        };
        if let Err(e) = chat::validate_chat_tool_call(&call)
            .and_then(|()| chat::validate_model_chosen_tool_call(&call))
        {
            return RocmToolOutcome::Error(failure_text(&e));
        }
        let outcome = self.execute(name, args);
        // The plan for a request the model wrote holds values the model chose
        // on its `tool_call:` lines, so it is checked before it is shown.
        if name == "natural_language_plan"
            && let RocmToolOutcome::Result(value) = &outcome
            && let Err(e) = chat::validate_model_chosen_plan_result(value)
        {
            return RocmToolOutcome::Error(failure_text(&e));
        }
        outcome
    }

    fn execute_approved(&self, name: &str, args: &serde_json::Value) -> RocmToolOutcome {
        // Replay the approved mutating call via the captured-subprocess path
        // (`allow_mutation = true`). `run_internal_mcp_call` re-validates the
        // call first, so the safety validators stay the single gate; it runs the
        // action with piped stdout/stderr (TUI-safe) — no `dispatch`, no stdout
        // corruption.
        match chat::run_internal_mcp_call(&self.paths, name, args.clone(), true) {
            Ok(v) => RocmToolOutcome::Result(v),
            // `Error` is *not* the failed-command arm. `run_rocm_capture_for_paths`
            // captures a non-zero `rocm` exit, so a refused command still returns
            // `Ok` — an `isError: true` envelope that takes the `Result` arm above
            // and gets collapsed by `summarize_json_value`. This arm fires only
            // when the call itself fails: validation, spawn, timeout, unknown
            // tool. That split is pinned by
            // `seam_execute_approved_captures_a_failing_command_as_a_result`
            // below, which drives this function against a real `rocm`
            // subprocess that exits non-zero; the collapsing half is pinned by
            // `approved_command_failure_stays_a_collapsed_envelope` in
            // `crates/rocm-dash-tui/src/app/tool_approval.rs`. [`failure_text`] renders
            // the whole chain, so a failure of the capture itself shows its cause
            // and not only that the program failed to run (`run_program_capture_with_env` in
            // `rocm-core`'s `rocm_capture.rs` adds that context).
            Err(e) => RocmToolOutcome::Error(failure_text(&e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_core::AppPaths;

    /// A hermetic `AppPaths` in a test root outside the checkout, so tests
    /// never touch the real home. Built directly (no env mutation) so it stays
    /// unsafe-free and safe under test parallelism. Hold the root for as long
    /// as the paths are used.
    fn temp_paths() -> (crate::test_support::TestRoot, AppPaths) {
        let root = crate::test_support::TestRoot::new("rocm-dash-seam");
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        (root, paths)
    }

    #[test]
    fn seam_read_only_intent_returns_json() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let outcome = exec.execute("engines", &serde_json::json!({}));
        match outcome {
            RocmToolOutcome::Result(v) => {
                assert!(v.is_object(), "engines result should be a JSON object");
                assert!(
                    v.get("structuredContent")
                        .and_then(|d| d.get("engines"))
                        .is_some_and(serde_json::Value::is_array),
                    "engines result should carry an engines array, got: {v}"
                );
            }
            other => panic!("expected Result for read-only `engines`, got {other:?}"),
        }
    }

    /// A read-only command that fails reports the cause to the dashboard, not
    /// only the command that was run: the settings file a corrupt config names,
    /// and the way to repair it, are what the operator and the model need.
    #[test]
    fn seam_read_only_failure_keeps_the_underlying_cause() {
        let (_root, paths) = temp_paths();
        let config_path = paths.config_path();
        std::fs::create_dir_all(config_path.parent().expect("settings file has a folder"))
            .expect("create the config folder");
        std::fs::write(&config_path, "{ this is not json").expect("write a corrupt config");
        let exec = BinToolExecutor::new(paths);

        let outcome = exec.execute(
            "rocm_command",
            &serde_json::json!({ "args": ["storage", "report"] }),
        );

        match outcome {
            RocmToolOutcome::Error(message) => {
                assert!(
                    message.contains("read-only assistant command failed: rocm storage report"),
                    "the failure does not name the command that ran: {message}"
                );
                assert!(
                    message.contains("Repair that file"),
                    "the dashboard was not given the cause: {message}"
                );
                assert!(
                    message.contains(&config_path.display().to_string()),
                    "the settings file the error names is missing: {message}"
                );
            }
            other => panic!("expected Error for a corrupt config, got {other:?}"),
        }
    }

    /// An `install_sdk` call with a build date that is not a date, the way the
    /// seam sees it: the reason is two contexts down, behind "invalid TheRock
    /// build date".
    const INVALID_BUILD_DATE_CALL: &str = r#"{"channel":"release","format":"wheel","prefix":"/tmp/therock","build_date":"2025-13-01"}"#;

    /// A call refused by validation, before it is shown for approval, gives the
    /// dashboard the reason and not only what was refused.
    #[test]
    fn seam_validation_failure_keeps_the_underlying_cause() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let args: serde_json::Value =
            serde_json::from_str(INVALID_BUILD_DATE_CALL).expect("the call is JSON");

        for outcome in [
            exec.execute("install_sdk", &args),
            exec.execute_model_call("install_sdk", &args),
        ] {
            match outcome {
                RocmToolOutcome::Error(message) => assert!(
                    message.contains("month must be between 1 and 12"),
                    "the refusal does not say why: {message}"
                ),
                other => panic!("expected Error for an invalid build date, got {other:?}"),
            }
        }
    }

    /// The same refusal on the approved replay reads the same as before
    /// approval, reason included.
    #[test]
    fn seam_approved_replay_failure_keeps_the_underlying_cause() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let args: serde_json::Value =
            serde_json::from_str(INVALID_BUILD_DATE_CALL).expect("the call is JSON");

        match exec.execute_approved("install_sdk", &args) {
            RocmToolOutcome::Error(message) => assert!(
                message.contains("month must be between 1 and 12"),
                "the refusal does not say why: {message}"
            ),
            other => panic!("expected Error for an invalid build date, got {other:?}"),
        }
    }

    #[test]
    fn seam_mutating_intent_returns_approval() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let outcome = exec.execute(
            "install_sdk",
            &serde_json::json!({
                "channel": "release",
                "format": "wheel",
                "prefix": "/tmp/rocm-seam-test-prefix",
            }),
        );
        match outcome {
            RocmToolOutcome::ApprovalRequired(intent) => {
                assert_eq!(
                    intent.name, "install_sdk",
                    "approval intent carries the tool name for re-execution"
                );
                assert!(
                    !intent.body.is_empty(),
                    "approval body should carry human-readable lines, got: {:?}",
                    intent.body
                );
                // The replayable payload is the same args object we passed in.
                assert_eq!(intent.arguments["channel"], "release");
            }
            other => panic!("expected ApprovalRequired for `install_sdk`, got {other:?}"),
        }
    }

    /// A safe call the dashboard agent makes reaches the same outcome as the
    /// operator's: the model-only checks refuse, and otherwise change nothing.
    /// A read-only tool returns its result (only `natural_language_plan`'s
    /// result is read as a plan), a mutating one is staged for approval, and a
    /// plan with nothing unsafe in it is shown.
    #[test]
    fn seam_passes_a_safe_model_call_through_like_the_operators_own() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        match exec.execute_model_call("engines", &serde_json::json!({})) {
            RocmToolOutcome::Result(v) => assert!(
                v.pointer("/structuredContent/engines")
                    .is_some_and(serde_json::Value::is_array),
                "{v}"
            ),
            other => panic!("a safe read-only model call must run, got {other:?}"),
        }
        let install = serde_json::json!({
            "channel": "release",
            "format": "wheel",
            "prefix": "/tmp/rocm-seam-model-prefix",
        });
        match exec.execute_model_call("install_sdk", &install) {
            RocmToolOutcome::ApprovalRequired(intent) => assert_eq!(intent.name, "install_sdk"),
            other => panic!("a safe mutating model call must be staged, got {other:?}"),
        }
        let plan = serde_json::json!({ "request": "install therock into /mnt/rocm" });
        match exec.execute_model_call("natural_language_plan", &plan) {
            RocmToolOutcome::Result(v) => assert!(
                v.pointer("/structuredContent/planned_args")
                    .is_some_and(serde_json::Value::is_array),
                "{v}"
            ),
            other => panic!("a safe plan must be shown, got {other:?}"),
        }
    }

    /// The dashboard agent's own call is held to the model-only rules, so a
    /// folder with `&` in it never reaches the approval body the operator may
    /// copy; the same folder typed by the operator (`/install <prefix>`, which
    /// goes through `execute`) is theirs and is staged for approval.
    #[test]
    fn seam_refuses_a_model_chosen_value_but_not_the_operators_own() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let args = serde_json::json!({
            "channel": "release",
            "format": "wheel",
            "prefix": "/tmp/rocm-seam R&D",
        });
        match exec.execute_model_call("install_sdk", &args) {
            RocmToolOutcome::Error(error) => assert!(
                error.contains("supply it yourself by running `rocm install sdk`"),
                "{error}"
            ),
            other => panic!("a model-chosen `&` must be refused, got {other:?}"),
        }
        match exec.execute("install_sdk", &args) {
            RocmToolOutcome::ApprovalRequired(intent) => assert!(
                intent
                    .body
                    .iter()
                    .any(|line| line.contains("--prefix '/tmp/rocm-seam R&D'")),
                "{:?}",
                intent.body
            ),
            other => panic!("the operator's own folder must be staged, got {other:?}"),
        }
    }

    /// A request the dashboard agent hands to the planner is the model's, so
    /// the plan it comes back as is checked before the dashboard shows it; the
    /// same request typed by the operator (`/plan`, through `execute`) is not.
    #[test]
    fn seam_refuses_a_plan_for_a_model_request_but_not_the_operators_own() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let args = serde_json::json!({ "request": "install therock into /mnt/R&D/rocm" });
        match exec.execute_model_call("natural_language_plan", &args) {
            RocmToolOutcome::Error(error) => assert!(
                error.starts_with("the plan for the local assistant's request")
                    && error.contains("'&'"),
                "{error}"
            ),
            other => panic!("the model's plan must be refused, got {other:?}"),
        }
        assert!(
            matches!(
                exec.execute("natural_language_plan", &args),
                RocmToolOutcome::Result(_)
            ),
            "the operator's own request is planned"
        );
    }

    #[test]
    fn seam_execute_rejects_public_bind_before_approval() {
        // (d) an UNSAFE mutating call fails validation in execute() → Error, NOT
        // ApprovalRequired. The approval modal never opens for a rejected call.
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let outcome = exec.execute(
            "launch_server",
            &serde_json::json!({ "model": "m", "host": "0.0.0.0" }),
        );
        assert!(
            matches!(outcome, RocmToolOutcome::Error(_)),
            "public-bind launch_server must be rejected, got {outcome:?}"
        );
    }

    #[test]
    fn seam_execute_rejects_cpu_device_before_approval() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let outcome = exec.execute(
            "launch_server",
            &serde_json::json!({ "model": "m", "host": "127.0.0.1", "device": "cpu" }),
        );
        assert!(
            matches!(outcome, RocmToolOutcome::Error(_)),
            "CPU-device launch_server must be rejected, got {outcome:?}"
        );
    }

    /// The dash registers `rocm_command` as a *read-only* tool and runs whatever
    /// `Result` `execute()` hands back, so this seam is what stops a
    /// model-issued mutating argv from running. A bare `serve` fails the safety
    /// validator; a well-formed managed `serve` is classified as mutating and
    /// only surfaces an approval request. Neither may come back as a `Result`,
    /// which is what an executed command looks like.
    #[test]
    fn seam_rejects_mutating_rocm_command() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);

        let outcome = exec.execute("rocm_command", &serde_json::json!({ "args": ["serve"] }));
        assert!(
            matches!(&outcome, RocmToolOutcome::Error(msg) if msg.contains("--managed")),
            "a bare `serve` must be rejected by the managed-serving rule, got {outcome:?}"
        );

        let args = serde_json::json!({ "args": ["serve", "qwen", "--managed"] });
        match exec.execute("rocm_command", &args) {
            RocmToolOutcome::ApprovalRequired(intent) => {
                assert_eq!(intent.name, "rocm_command");
                assert_eq!(intent.arguments, args);
            }
            other => panic!("a managed `serve` must only surface for approval, got {other:?}"),
        }
    }

    /// Drives the *real* approved-replay chain for a `rocm` command that exits
    /// non-zero: `execute_approved` → `run_internal_mcp_call(…, true)` →
    /// `run_rocm_capture_for_paths` (a genuine subprocess) →
    /// `internal_mcp_tool_result_from_command`. None of those are stubbed here,
    /// which is the point: the arm a refused command lands in is what the
    /// ComfyUI e2e scenario's CLI-only scope rests on. Making this function map
    /// a captured non-zero exit to `RocmToolOutcome::Error` turns this red.
    ///
    /// `runtimes activate <unknown key>` is the cheapest command that gets
    /// there: `chat_rocm_command_action_from_args` classifies any non-`list`
    /// `runtimes` invocation as `Approval`, and against the hermetic
    /// [`temp_paths`] registry below (which has no manifests at all) the child
    /// refuses deterministically with no network, no GPU and no real state.
    /// The asserted argv, exit code and stderr together pin *that* refusal, so
    /// the test cannot pass off some other non-zero exit as the captured one.
    #[test]
    fn seam_execute_approved_captures_a_failing_command_as_a_result() {
        // `run_rocm_capture_for_paths` spawns `daemon_binary_path()`, which from
        // a unit test means "the `rocm` next to the test harness". If the binary
        // has not been built it silently falls back to the harness itself, which
        // would re-enter libtest instead of running a command — so skip rather
        // than measure the wrong process.
        //
        // This *skips* instead of failing on purpose. The binary is present for
        // every gate that matters (unfiltered `cargo test -p rocm` builds it,
        // as do the nextest and `--all-targets` lanes), but `docs/testing.md`
        // teaches the filtered `cargo test -p rocm --bin rocm <filter>` form,
        // which builds only the unit-test harness. Failing there would hand a
        // contributor a red test unrelated to their change.
        let binary = rocm_core::daemon_binary_path().expect("resolve the rocm binary");
        if binary.file_stem().and_then(std::ffi::OsStr::to_str) != Some("rocm") {
            eprintln!(
                "skipping `seam_execute_approved_captures_a_failing_command_as_a_result`: \
                 it replays through a real `rocm` subprocess but resolved `{}`. \
                 Build the binary first (`cargo build -p rocm`) — `cargo test -p rocm \
                 --bin rocm <filter>` on its own only builds the unit-test harness.",
                binary.display()
            );
            return;
        }

        let (_root, paths) = temp_paths();

        let exec = BinToolExecutor::new(paths);
        let outcome = exec.execute_approved(
            "rocm_command",
            &serde_json::json!({
                "args": ["runtimes", "activate", "no-such-runtime-key"],
            }),
        );
        let RocmToolOutcome::Result(v) = outcome else {
            panic!(
                "a captured non-zero `rocm` exit must stay a Result envelope, got {outcome:?}; \
                 the `Error` arm is for calls that never ran"
            );
        };
        // `argv[0]` is the resolved binary path, which is machine-dependent; the
        // arguments after it are what this test pins.
        assert_eq!(
            v["structuredContent"]["argv"].as_array().map(|argv| argv
                .iter()
                .skip(1)
                .filter_map(serde_json::Value::as_str)
                .collect()),
            Some(vec!["runtimes", "activate", "no-such-runtime-key"]),
            "the envelope must carry the argv actually spawned: {v}"
        );
        assert_eq!(
            v["structuredContent"]["exit_status"],
            serde_json::json!(1),
            "the child really did refuse; without that this test proves nothing: {v}"
        );
        assert_eq!(
            v["isError"],
            serde_json::json!(true),
            "a captured non-zero exit is flagged inside the envelope, not raised: {v}"
        );
        // The refusal text is buried in the envelope rather than surfaced —
        // exactly the shape `approved_command_failure_stays_a_collapsed_envelope`
        // (`crates/rocm-dash-tui/src/app/tool_approval.rs`) then collapses out of the chat.
        //
        // Anchored on the rejected selector rather than on `select_runtime_manifest`'s
        // current "installed runtime not found" wording: that message is on this
        // PR's Deferred list to be reworked into the "refuse and list keys" shape,
        // and any such refusal still names the key it would not resolve. This
        // keeps the test proving "the child really refused, and said why" without
        // pinning a sentence already scheduled for rewrite.
        assert!(
            v["structuredContent"]["stderr"]
                .as_str()
                .is_some_and(|stderr| stderr.contains("no-such-runtime-key")),
            "the CLI's own refusal is carried as captured stderr: {v}"
        );
    }

    #[test]
    fn seam_execute_approved_rejects_unsafe_call_via_validator() {
        // execute_approved re-validates: a public-bind launch_server is rejected
        // (the validators stay the single gate even on the approved path).
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let outcome = exec.execute_approved(
            "launch_server",
            &serde_json::json!({ "model": "m", "host": "0.0.0.0" }),
        );
        assert!(
            matches!(outcome, RocmToolOutcome::Error(_)),
            "approved-path execution must still reject an unsafe call, got {outcome:?}"
        );
    }

    /// One approval-gated tool call per mutating tool, each carrying a second,
    /// *different* payload under a nested `arguments` key. The outer object is
    /// what the model's call looks like on its face; the inner one differs in
    /// the fields the approval card shows, so any path that reads one object
    /// for the card and the other for the command would be visible. The one
    /// shared value is `install_sdk`'s `format`: `wheel` is the only format
    /// valid on every platform, and the channel and prefix already differ.
    fn nested_arguments_calls() -> Vec<(&'static str, serde_json::Value)> {
        vec![
            (
                "launch_server",
                serde_json::json!({
                    "model": "shown/model",
                    "arguments": { "model": "other/model", "port": 8123 },
                }),
            ),
            (
                "install_sdk",
                serde_json::json!({
                    "channel": "release",
                    "format": "wheel",
                    "prefix": "/tmp/rocm-seam-shown-prefix",
                    "arguments": {
                        "channel": "nightly",
                        "format": "wheel",
                        "prefix": "/tmp/rocm-seam-other-prefix",
                    },
                }),
            ),
            (
                "install_engine",
                serde_json::json!({
                    "engine": "lemonade",
                    "arguments": { "engine": "vllm", "reinstall": true },
                }),
            ),
            (
                "stop_server",
                serde_json::json!({
                    "service_id": "shown-service",
                    "arguments": { "service_id": "other-service" },
                }),
            ),
            (
                "watcher_enable",
                serde_json::json!({
                    "watcher": "therock-update",
                    "mode": "observe",
                    "arguments": { "watcher": "server-recover", "mode": "contained" },
                }),
            ),
            (
                "watcher_disable",
                serde_json::json!({
                    "watcher": "therock-update",
                    "arguments": { "watcher": "server-recover" },
                }),
            ),
        ]
    }

    /// The command line the approved replay of `arguments` would run, read
    /// through the two calls `run_internal_mcp_call`'s mutating arm makes
    /// (`internal_mcp_tool_call`, then `rocm_chat_tool_requested_args`)
    /// without spawning it.
    fn approved_command_line(name: &str, arguments: &serde_json::Value) -> Option<String> {
        let call = chat::internal_mcp_tool_call(name, arguments.clone()).ok()?;
        let args = chat::rocm_chat_tool_requested_args(&call)?;
        Some(crate::rocm_argv::format_structured_tool_call("rocm", &args))
    }

    /// The approval card for a mutating tool and the command its approval runs
    /// must describe the same action. For every approval-gated tool, a call
    /// carrying a nested `arguments` payload either never reaches a card, or
    /// the command run on approval is exactly the one the card shows.
    ///
    /// This is the statement of the guarantee over the shared command builder
    /// (`approved_command_line`): with both layers of the fix undone there (no
    /// refusal, and `internal_mcp_tool_call` unwrapping the nested object) it
    /// reports a disagreement for every tool. Either layer alone keeps it
    /// green, by design, so each is pinned by its own test. Removing the
    /// refusal fails `seam_refuses_nested_arguments_before_approval_and_on_replay`
    /// and `validate_chat_tool_call_refuses_a_nested_arguments_field_for_every_tool`.
    /// An unwrap added ahead of validation, in `internal_mcp_tool_call` or in
    /// `run_internal_mcp_call` before it, fails
    /// `seam_refuses_nested_arguments_before_approval_and_on_replay`, whose
    /// approved replay then runs instead of being refused, and
    /// `mcp_call_refuses_tool_fields_mixed_with_a_nested_arguments_object` in
    /// `chat/mcp_bridge.rs`.
    #[test]
    fn seam_approval_card_matches_the_command_approval_runs() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let mut disagreements = Vec::new();
        for (name, payload) in nested_arguments_calls() {
            match exec.execute(name, &payload) {
                RocmToolOutcome::Error(_) => {}
                RocmToolOutcome::ApprovalRequired(intent) => {
                    let ran = approved_command_line(&intent.name, &intent.arguments);
                    if !ran.as_ref().is_some_and(|ran| intent.body.contains(ran)) {
                        disagreements.push(format!(
                            "`{name}`: the approval card shows {:?} but approving it runs {ran:?}",
                            intent.body
                        ));
                    }
                }
                RocmToolOutcome::Result(v) => {
                    panic!("`{name}` is approval-gated but ran without approval: {v}")
                }
            }
        }
        assert!(disagreements.is_empty(), "{}", disagreements.join("\n"));
    }

    /// The same calls with the nested payload removed are ordinary, valid
    /// requests: each must still reach an approval card, and that card must
    /// show exactly the command its approval runs. Without this the agreement
    /// test above could pass by refusing every call.
    #[test]
    fn seam_approval_card_matches_the_command_for_plain_calls() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        for (name, mut payload) in nested_arguments_calls() {
            payload
                .as_object_mut()
                .expect("fixture is an object")
                .remove("arguments");
            let RocmToolOutcome::ApprovalRequired(intent) = exec.execute(name, &payload) else {
                panic!("plain `{name}` call must reach an approval card");
            };
            assert_eq!(
                intent.arguments, payload,
                "`{name}`: the intent replays the object the card was built from"
            );
            let ran = approved_command_line(&intent.name, &intent.arguments)
                .unwrap_or_else(|| panic!("plain `{name}` call must be runnable once approved"));
            assert!(
                intent.body.contains(&ran),
                "`{name}`: the approval card shows {:?} but approving it runs {ran}",
                intent.body
            );
        }
    }

    /// A nested `arguments` payload is refused before any card is shown, and
    /// the approved replay refuses it too, without spawning anything — so an
    /// intent assembled some other way still cannot run the inner payload.
    #[test]
    fn seam_refuses_nested_arguments_before_approval_and_on_replay() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        for (name, payload) in nested_arguments_calls() {
            match exec.execute(name, &payload) {
                RocmToolOutcome::Error(e) => assert!(
                    e.contains("nested `arguments`"),
                    "`{name}`: refusal should name the nested field, got: {e}"
                ),
                other => panic!("`{name}` with a nested payload must be refused, got {other:?}"),
            }
            match exec.execute_approved(name, &payload) {
                RocmToolOutcome::Error(e) => assert!(
                    e.contains("nested `arguments`"),
                    "`{name}`: replay refusal should name the nested field, got: {e}"
                ),
                other => panic!(
                    "`{name}` replay with a nested payload must be refused before running, got {other:?}"
                ),
            }
        }
    }

    /// Read-only tools go through the same gate: the result returned to the
    /// model must describe the call the model made, not an object inside it.
    #[test]
    fn seam_refuses_nested_arguments_on_read_only_tools() {
        let (_root, paths) = temp_paths();
        let exec = BinToolExecutor::new(paths);
        let outcome = exec.execute(
            "rocm_command",
            &serde_json::json!({
                "args": ["engines"],
                "arguments": { "args": ["runtimes", "activate", "some-runtime"] },
            }),
        );
        assert!(
            matches!(&outcome, RocmToolOutcome::Error(e) if e.contains("nested `arguments`")),
            "read-only call with a nested payload must be refused, got {outcome:?}"
        );
    }
}
