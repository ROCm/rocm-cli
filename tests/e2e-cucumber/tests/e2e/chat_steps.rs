// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use cucumber::{given, then, when};
use e2e_cucumber::local_assistant::{
    AssistantService, api_root, check_chat_output, check_endpoint, check_service_record,
    check_tool_results_listed, route_of, sort_assistant_listing,
};
use e2e_cucumber::mock_server::{
    MockServer, ServiceRecordOptions, chat_text_reply, chat_tool_call_reply,
    write_service_record_with,
};
use e2e_cucumber::model_listing::health_url;
use serde_json::Value;

use crate::E2eWorld;

/// The exact bytes `user_pipes_oneshot_chat` writes to the CLI's stdin. The
/// leading indentation and the trailing space are content — a model reads them,
/// the same as it would from `--prompt` — while the final newline is what
/// `echo "…" |` appends, so only that may be stripped.
const PIPED_PROMPT_STDIN: &str = "    Hello, indented and trailing-spaced \n";

/// `PIPED_PROMPT_STDIN` minus the one line ending the writer appended: what the
/// CLI must send byte for byte, so a piped prompt equals the same text passed
/// with `--prompt`. Kept next to the input so the two cannot drift apart.
const PIPED_PROMPT_SENT: &str = "    Hello, indented and trailing-spaced ";

// ── Given ──────────────────────────────────────────────────────────

#[given("a model is being served")]
async fn setup_model_server(world: &mut E2eWorld) {
    let mock = MockServer::start("TestModel/E2E-1B").await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some("TestModel/E2E-1B".to_string());
    world.mock = Some(mock);
}

#[given("the model is registered with the CLI")]
async fn register_model_with_cli(world: &mut E2eWorld) {
    world.register_mock_service();
}

#[given("a model is being served locally")]
async fn setup_localhost_model(world: &mut E2eWorld) {
    setup_model_server(world).await;
}

// ── When ───────────────────────────────────────────────────────────

#[when("the user checks for running services")]
async fn user_checks_services(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
    world.cli_output = Some(stdout);
}

#[when("a chat request with tool definitions is sent")]
async fn send_chat_with_tools(world: &mut E2eWorld) {
    // Same discover-then-POST path as a plain chat (including its cold-start
    // retry and transport diagnostics), with a tool definition attached.
    let tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "gpu_status",
            "description": "Get GPU status",
            "parameters": {"type": "object", "properties": {}}
        }
    }]);
    // Thinking stays as the model's template has it: this scenario is about
    // what a request carrying tool definitions does, not about a plain reply.
    let response = crate::request_chat_completion(
        world,
        "What GPUs are available?",
        Some(tools),
        e2e_cucumber::chat_request::Thinking::ModelDefault,
    )
    .await;
    world.chat_response = Some(response);
}

#[when("the user sends a chat message")]
async fn user_sends_chat(world: &mut E2eWorld) {
    crate::send_chat(world).await;
}

#[when("the user sends a one-shot chat prompt through the CLI")]
async fn user_sends_oneshot_chat(world: &mut E2eWorld) {
    // Drive the real `rocm chat` command (one-shot `--prompt`) so the command
    // surface records it as covered. The local provider resolves the planted
    // managed-service record and talks to the mock server. Passing the served
    // model id avoids depending on any default-model resolution.
    let model = world.model_name.clone().expect("no model name set");
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "chat",
            "--provider",
            "local",
            "--model",
            &model,
            "--prompt",
            "Hello",
        ],
    );
    assert!(rc == 0, "rocm chat failed (rc={rc}):\n{stdout}\n{stderr}");
    world.cli_output = Some(stdout);
}

#[when("the user pipes a one-shot chat prompt through the CLI")]
async fn user_pipes_oneshot_chat(world: &mut E2eWorld) {
    // Drive `rocm chat` with the prompt on stdin and no `--prompt`, matching the
    // documented `echo "…" | rocm chat` path. `run_rocm_with_stdin` pipes stdin,
    // so the child sees a non-terminal stdin and must read the prompt from it.
    // Passing the served model id avoids depending on default-model resolution.
    // The prompt carries indentation, a trailing space, and the newline `echo`
    // adds, so the `Then` step can prove which of those the CLI forwards.
    let model = world.model_name.clone().expect("no model name set");
    let (stdout, stderr, rc) = crate::run_rocm_with_stdin(
        world,
        &["chat", "--provider", "local", "--model", &model],
        PIPED_PROMPT_STDIN,
        &[],
    );
    assert!(rc == 0, "rocm chat failed (rc={rc}):\n{stdout}\n{stderr}");
    world.cli_output = Some(stdout);
}

// ── Then ───────────────────────────────────────────────────────────

#[then("the served model is listed")]
async fn assert_model_listed(world: &mut E2eWorld) {
    let output = world
        .cli_output
        .as_ref()
        .expect("no services query was run");
    let model = world.model_name.as_deref().expect("no model name set");
    assert!(
        output.contains(model),
        "served model {model} not found in services list:\n{output}"
    );
}

#[then("the served model endpoint is listed")]
async fn assert_model_endpoint_listed(world: &mut E2eWorld) {
    let output = world
        .cli_output
        .as_ref()
        .expect("no services query was run");
    let port = world.mock.as_ref().expect("no mock server running").port();
    assert!(
        output.contains(&port.to_string()),
        "served model endpoint (port {port}) not found in services list:\n{output}"
    );
}

#[then("the chat response is successful")]
async fn assert_chat_successful(world: &mut E2eWorld) {
    let resp = world.chat_response.as_ref().expect("no chat response");
    assert!(
        e2e_cucumber::chat_response_is_successful(resp),
        "no non-empty choices array in response: {resp}"
    );
}

#[then("the CLI prints the assistant's reply")]
async fn assert_cli_prints_reply(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no chat CLI output");
    // The mock server replies "This is a mock response for testing."; the CLI's
    // one-shot renderer prints the assistant content. Assert the reply text
    // surfaced, so this proves the whole `rocm chat` path (arg parse → local
    // provider → endpoint → rendered output), not merely a zero exit code.
    assert!(
        output.contains("mock response"),
        "chat CLI output does not contain the assistant reply:\n{output}"
    );
}

#[then("the model receives the piped prompt with its whitespace intact")]
async fn piped_chat_request_kept_whitespace(world: &mut E2eWorld) {
    // The canned reply never varies with the prompt, so printing it proves only
    // that stdin reached the send path, not that it arrived unaltered — trimming
    // the piped text would still pass. Assert on the request the mock recorded:
    // the model must see the piped prompt byte for byte, minus the single line
    // ending the writer appended. The CLI process has already exited by now and
    // the mock records the body before it answers, so the snapshot is final and
    // needs no polling.
    let body = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .last_chat_request()
        .unwrap_or_else(|| panic!("the mock never received a chat request"));
    let messages = body
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("chat request had no messages array:\n{body}"));
    let last_user_content = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("user"))
        .and_then(|m| m.get("content"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("no user message found in chat request:\n{body}"));
    assert_eq!(
        last_user_content, PIPED_PROMPT_SENT,
        "the piped prompt reached the model altered; full request:\n{body}"
    );
}

#[then("the response contains a model-generated reply")]
async fn assert_model_generated_reply(world: &mut E2eWorld) {
    let resp = world.chat_response.as_ref().expect("no chat response");
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(!content.is_empty(), "empty reply in chat response: {resp}");
}

// ── Direct tool calls through `rocm mcp-call` ──────────────────────

/// A directory that exists wherever the suite runs: this crate's own.
const EXISTING_DIR: &str = env!("CARGO_MANIFEST_DIR");

fn missing_path() -> String {
    std::path::Path::new(EXISTING_DIR)
        .join("e2e-no-such-path")
        .display()
        .to_string()
}

fn run_path_exists(world: &mut E2eWorld, arguments: &serde_json::Value) {
    let arguments = arguments.to_string();
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &["mcp-call", "path_exists", "--arguments-json", &arguments],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("a tool-using client hands the CLI a whole tool-call request to check a path that exists")]
async fn mcp_call_with_a_params_envelope(world: &mut E2eWorld) {
    // An MCP `tools/call` request's params, as a client received them: the
    // tool's name, its arguments, and the protocol's optional `_meta`.
    run_path_exists(
        world,
        &serde_json::json!({
            "name": "path_exists",
            "arguments": { "path": EXISTING_DIR },
            "_meta": { "progressToken": 1 },
        }),
    );
}

#[when(
    "a tool-using client asks the CLI to check a path with a second set of arguments nested inside the first"
)]
async fn mcp_call_with_nested_arguments(world: &mut E2eWorld) {
    // The outer path exists and the nested one does not, so a result for
    // either would show which set ran.
    run_path_exists(
        world,
        &serde_json::json!({
            "path": EXISTING_DIR,
            "arguments": { "path": missing_path() },
        }),
    );
}

#[then("the tool reports that path as an existing directory")]
async fn path_reported_as_existing_directory(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or_default();
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "rocm mcp-call failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let value: serde_json::Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("rocm mcp-call printed no JSON tool result ({e}):\n{stdout}"));
    let text = value["content"][0]["text"].as_str().unwrap_or_default();
    // The tool's own report, for the path inside the request's arguments.
    assert!(
        text.contains(&format!("path: {EXISTING_DIR}\n"))
            && text.contains("exists: true")
            && text.contains("kind: directory"),
        "the tool did not report the requested directory:\n{text}"
    );
}

#[then("the CLI refuses the request for its nested arguments")]
async fn mcp_call_refused_for_nested_arguments(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the request was not refused:\n{stderr}"
    );
    assert!(
        stderr.contains("must not contain a nested `arguments` field"),
        "the refusal does not name the nested arguments field:\n{stderr}"
    );
}

#[then("no tool result is printed")]
async fn no_tool_result_printed(world: &mut E2eWorld) {
    // The tool prints its result on stdout only when it ran; neither path's
    // report may appear.
    let stdout = world.cli_output.as_deref().unwrap_or_default();
    assert!(
        stdout.trim().is_empty(),
        "a tool result was printed for a refused request:\n{stdout}"
    );
}

/// The model id the CLI's built-in assistant is served under.
///
/// Repeated here because the harness is black-box and cannot import the
/// product's constant (`LEMONADE_ASSISTANT_MODEL_ID` in
/// `apps/rocm/src/providers.rs`). The planted service must carry it, or the
/// local provider answers "no ready managed service" instead of calling the
/// mock.
const BUILTIN_ASSISTANT_MODEL_ID: &str = "Qwen3-4B-Instruct-2507-GGUF";

/// A model question the CLI answers by running its `model` tool itself:
/// `fallback_rocm_tool_call_for_prompt` in `apps/rocm/src/chat/intent.rs` adds
/// a `rocm model` call for a prompt mentioning a model and asking what runs.
/// Asked through the assistant rather than by calling the tool directly so the
/// scenario covers the turn the user actually takes.
const MODEL_QUESTION: &str = "which models can I run on this machine?";

#[given("a local chat assistant that answers a model question in words")]
async fn chat_assistant_that_answers_a_model_question(world: &mut E2eWorld) {
    // Two completions, in order: the assistant's first reply (plain words, so
    // the CLI adds its own `model` tool call) and its closing reply after the
    // tool ran. The second is needed because a model listing's deterministic
    // summary never stands in for the local model's own answer — it names
    // three recipes out of the catalog — so the turn always asks again
    // (`deterministic_summary_can_stand_alone` in
    // `apps/rocm/src/chat/summaries.rs`).
    let script = vec![
        e2e_cucumber::mock_server::chat_text_reply(
            BUILTIN_ASSISTANT_MODEL_ID,
            "Let me check what this machine can run.",
        ),
        e2e_cucumber::mock_server::chat_text_reply(
            BUILTIN_ASSISTANT_MODEL_ID,
            "Those are the recipes this machine has.",
        ),
    ];
    let mock = MockServer::start_with_chat_script(BUILTIN_ASSISTANT_MODEL_ID, script).await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(BUILTIN_ASSISTANT_MODEL_ID.to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(e2e_cucumber::mock_server::ServiceRecordOptions {
        // Without the latch the CLI's readiness check sends its own completion
        // probe first, which would consume the first scripted reply.
        inference_verified: true,
        ..e2e_cucumber::mock_server::ServiceRecordOptions::default()
    });
}

#[when("the user asks in one-shot chat which models this machine can run")]
async fn user_asks_which_models_run(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "chat",
            "--provider",
            "local",
            "--model",
            &model,
            // The ROCm tool calls are opt-in on this surface, and the summary
            // only exists for a tool result; without it the turn is a plain
            // completion and nothing is checked about this machine.
            "--tools",
            "--prompt",
            MODEL_QUESTION,
        ],
    );
    assert!(rc == 0, "rocm chat failed (rc={rc}):\n{stdout}\n{stderr}");
    world.cli_output = Some(stdout);
}

#[then("the chat shows a ROCm CLI summary naming the low-VRAM local assistant")]
async fn chat_shows_the_rocm_cli_summary(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or_default();
    assert!(
        stdout.contains("ROCm CLI summary"),
        "the chat printed no ROCm CLI summary block:\n{stdout}"
    );
    // The point of the block on a small GPU: it names a model that fits, which
    // the curated listing grouped by hardware target does not.
    assert!(
        stdout.contains(&format!(
            "Recommended local assistant: qwen ({BUILTIN_ASSISTANT_MODEL_ID})"
        )) && stdout.contains("Fit: needs about 4 GiB GPU memory."),
        "the summary does not name the low-VRAM assistant and its fit:\n{stdout}"
    );
}

#[then("the chat lists the ROCm check it ran")]
async fn chat_lists_the_rocm_check_it_ran(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or_default();
    check_tool_results_listed(stdout).unwrap_or_else(|why| panic!("{why}:\n{stdout}"));
}

// ── Model output reaching the terminal (chat-21, chat-22, chat-23) ──

/// A question none of the CLI's own shortcuts answers, so the assistant is
/// asked (the wording chat-11 uses, for the same reason).
const OPEN_QUESTION: &str = "I would like some help figuring out what to do with my GPU";

/// The text a hostile reply conceals with SGR 8. On a terminal that honours it,
/// the line reads as if this were not there.
const CONCEALED_REPLY_TEXT: &str = " --port 9";

/// A reply that hides [`CONCEALED_REPLY_TEXT`], retitles the window (OSC 0),
/// writes the clipboard (OSC 52) and repeats the title in the 8-bit form: the
/// shapes a model can use to make the terminal show something other than what
/// was sent.
fn hostile_reply() -> String {
    format!(
        "Run rocm serve qwen\u{1b}[8m{CONCEALED_REPLY_TEXT}\u{1b}[28m --managed\n\
         \u{1b}]0;rocm\u{7}\u{1b}]52;c;aGVsbG8=\u{7}\u{9d}0;rocm\u{9c}Done.\n\
         An open title\u{1b}]0;never closed\n\
         Still here."
    )
}

/// Start a scripted mock as the ready built-in assistant: it answers each chat
/// completion with the next entry of `script`, and an unscripted one with an
/// HTTP 500, so a CLI that asked more often than expected fails loudly.
async fn start_scripted_assistant(world: &mut E2eWorld, script: Vec<serde_json::Value>) {
    let mock = MockServer::start_with_chat_script(BUILTIN_ASSISTANT_MODEL_ID, script).await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(BUILTIN_ASSISTANT_MODEL_ID.to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(ServiceRecordOptions {
        // Without the latch the CLI's readiness check sends its own completion
        // probe first, which would consume the first scripted reply.
        inference_verified: true,
        ..ServiceRecordOptions::default()
    });
}

#[given("a local chat assistant whose reply hides part of itself with terminal escape sequences")]
async fn assistant_reply_hides_part_of_itself(world: &mut E2eWorld) {
    start_scripted_assistant(
        world,
        vec![chat_text_reply(
            BUILTIN_ASSISTANT_MODEL_ID,
            &hostile_reply(),
        )],
    )
    .await;
}

#[given(
    "a local chat assistant that asks to install ROCm into a folder whose name holds an ampersand"
)]
async fn assistant_asks_for_an_ampersand_folder(world: &mut E2eWorld) {
    let prefix = crate::e2e::therock_steps::ampersand_folder(world)
        .to_string_lossy()
        .into_owned();
    start_scripted_assistant(
        world,
        vec![chat_tool_call_reply(
            BUILTIN_ASSISTANT_MODEL_ID,
            "install_sdk",
            &serde_json::json!({
                "channel": "release",
                "format": "wheel",
                "prefix": prefix,
            }),
        )],
    )
    .await;
}

#[when("the user asks the chat assistant with ROCm tools a question in one-shot chat")]
async fn user_asks_the_assistant_a_question(world: &mut E2eWorld) {
    // The exit code is checked by the `Then` steps: chat-22 expects a refusal.
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "chat",
            "--tools",
            "--provider",
            "local",
            "--prompt",
            OPEN_QUESTION,
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The control characters in whatever the CLI wrote, apart from newline and
/// tab. `char::is_control` rather than the CLI's own predicate, so the check
/// does not share a gap with the code it checks; the scripted replies carry
/// only controls (ESC, BEL and the 8-bit introducers), so it sees all of them.
fn terminal_controls(text: &str) -> Vec<char> {
    text.chars()
        .filter(|character| character.is_control() && !matches!(character, '\n' | '\t'))
        .collect()
}

#[then("the CLI output carries no terminal escape sequence")]
async fn cli_output_has_no_escape(world: &mut E2eWorld) {
    // The `When` step has already required a zero exit.
    let output = world.cli_output.as_deref().expect("no chat CLI output");
    // Proves the reply really went through this path: the scenario would
    // otherwise pass with the mock never consulted.
    assert!(
        output.contains("Run rocm serve qwen") && output.contains("Done."),
        "the CLI did not print the scripted reply:\n{output}"
    );
    let offending = terminal_controls(output);
    assert!(
        offending.is_empty(),
        "the CLI wrote control characters {offending:?} to the terminal:\n{output:?}"
    );
    // The payloads go with their sequences rather than being printed as text.
    assert!(
        !output.contains("aGVsbG8=") && !output.contains("0;rocm"),
        "an escape sequence's payload reached the output:\n{output:?}"
    );
    // A sequence left open costs the rest of its own line, never the lines
    // after it.
    assert!(
        output.contains("An open title\nStill here."),
        "a line after an unterminated sequence was lost:\n{output:?}"
    );
}

#[then("the hidden part of the reply is shown in plain text")]
async fn hidden_reply_text_is_shown(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no chat CLI output");
    // Shown, not dropped along with its escape sequence: the user must see what
    // the model actually sent, where it sent it.
    assert!(
        output.contains(&format!(
            "Run rocm serve qwen{CONCEALED_REPLY_TEXT} --managed"
        )),
        "the concealed text must be printed where it was, in plain sight:\n{output:?}"
    );
}

/// The refusal the one-shot chat turn ended with, on stderr: the turn failed,
/// the assistant was asked once (so the refusal came from its reply), and the
/// message names the `&` and the command the user can run with the value.
/// The state is checked in the step after: nothing offered to paste.
fn refused_ampersand_value(world: &E2eWorld) -> &str {
    let stdout = world.cli_output.as_deref().expect("no command was run");
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    let rc = world.cli_rc.expect("no command was run");
    assert_ne!(rc, 0, "the request must be refused:\n{stdout}\n{stderr}");
    let requests = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .chat_requests();
    assert_eq!(
        requests.len(),
        1,
        "the assistant must have been asked once, and the refusal must come from its reply"
    );
    assert!(
        stderr.contains("'&'")
            && stderr.contains(
                "If you meant that value, supply it yourself by running `rocm install sdk` with it"
            ),
        "the refusal must name the character and say how to supply the value:\n{stderr}"
    );
    assert!(
        terminal_controls(stderr).is_empty(),
        "the refusal reached the terminal with control characters:\n{stderr:?}"
    );
    stderr
}

#[then("the CLI refuses the assistant's folder and tells the user to supply it themselves")]
async fn cli_refuses_the_assistants_folder(world: &mut E2eWorld) {
    let stderr = refused_ampersand_value(world);
    assert!(
        stderr.contains("local assistant chose the argument"),
        "the refusal must be the one for the assistant's own call:\n{stderr}"
    );
}

#[given(
    "a local chat assistant that asks for a plan to install ROCm into a folder whose name holds an ampersand"
)]
async fn assistant_asks_for_a_plan_into_an_ampersand_folder(world: &mut E2eWorld) {
    let prefix = crate::e2e::therock_steps::ampersand_folder(world)
        .to_string_lossy()
        .into_owned();
    start_scripted_assistant(
        world,
        vec![chat_tool_call_reply(
            BUILTIN_ASSISTANT_MODEL_ID,
            "natural_language_plan",
            &serde_json::json!({ "request": format!("install therock into {prefix}") }),
        )],
    )
    .await;
}

#[then("the CLI refuses the plan for the assistant's request")]
async fn cli_refuses_the_plan_for_the_assistants_request(world: &mut E2eWorld) {
    let stderr = refused_ampersand_value(world);
    assert!(
        stderr.contains("the plan for the local assistant's request chose the argument"),
        "the refusal must be the one for the plan, not for the call:\n{stderr}"
    );
}

#[then("no command line holding that folder is offered to paste")]
async fn no_line_holding_the_folder_is_offered(world: &mut E2eWorld) {
    // The refusal is on stderr; stdout is where the transcript, and with it the
    // `advanced manual command:` line and the approval it stands for, would
    // have been. The whole turn is withheld, so stdout is empty: nothing at all
    // was offered. `rocm chat --prompt` never makes a change itself, so there
    // is no folder or server here whose absence the refusal would prove; the
    // same chat turn's state is checked by `assert_nothing_changed_and_nothing_offered`
    // in `providers.rs`.
    let stdout = world.cli_output.as_deref().expect("no command was run");
    assert!(
        stdout.is_empty(),
        "a refused turn must print nothing to stdout:\n{stdout}"
    );
    // stderr carries the refusal, which quotes the value, but no command line.
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        !stderr.contains("advanced manual command:") && !stderr.contains("tool_call:"),
        "a refused turn must offer no command line on stderr either:\n{stderr}"
    );
}

// ── Local chat with no usable server (chat-26 .. chat-30) ───────────

/// A model no planted service serves, for chat-29.
const UNSERVED_MODEL: &str = "Nobody/Serves-This";

/// The prompt chat-26 .. chat-30 send. It holds a space and shell
/// metacharacters, so the command the CLI prints quotes it, and chat-26 running
/// that command shows the quoting survives a shell's word splitting.
const LOCAL_CHAT_PROMPT: &str = "What is 17*23?";

/// Run `rocm chat --provider local --prompt <LOCAL_CHAT_PROMPT>` with `extra`
/// arguments in front, and keep stdout, stderr and the exit code for the `Then`
/// steps; every scenario here expects a failure, which they check.
fn run_local_chat_for_failure(world: &mut E2eWorld, extra: &[&str]) {
    let mut args = vec!["chat"];
    args.extend_from_slice(extra);
    args.extend_from_slice(&["--provider", "local", "--prompt", LOCAL_CHAT_PROMPT]);
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user sends a one-shot chat prompt through the CLI without naming a model")]
async fn user_sends_oneshot_chat_without_a_model(world: &mut E2eWorld) {
    run_local_chat_for_failure(world, &[]);
}

#[when(
    "the user sends a one-shot chat prompt with ROCm tools through the CLI without naming a model"
)]
async fn user_sends_oneshot_tools_chat_without_a_model(world: &mut E2eWorld) {
    run_local_chat_for_failure(world, &["--tools"]);
}

#[when(
    "the user sends a one-shot chat prompt with ROCm tools through the CLI naming the served model"
)]
async fn user_sends_oneshot_tools_chat_naming_the_served_model(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    run_local_chat_for_failure(world, &["--tools", "--model", &model]);
}

#[when("the user sends a one-shot chat prompt through the CLI naming a model no server serves")]
async fn user_sends_oneshot_chat_for_an_unserved_model(world: &mut E2eWorld) {
    run_local_chat_for_failure(world, &["--model", UNSERVED_MODEL]);
}

fn chat_stderr(world: &E2eWorld) -> &str {
    world.cli_stderr.as_deref().expect("no command was run")
}

/// The commands the message prints for the user to run: its indented
/// `rocm chat` lines.
fn offered_chat_commands(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("rocm chat "))
        .collect()
}

#[then("the CLI fails and nothing is printed to standard output")]
async fn cli_fails_with_empty_stdout(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().expect("no command was run");
    let rc = world.cli_rc.expect("no command was run");
    assert_ne!(
        rc,
        0,
        "nothing could answer, so the CLI must not exit 0:\n{stdout}\n{}",
        chat_stderr(world)
    );
    assert!(
        stdout.is_empty(),
        "the message belongs on stderr, not stdout:\n{stdout}"
    );
}

#[when("the user sends a one-shot chat prompt through the CLI to the refusing model")]
async fn user_sends_oneshot_chat_to_the_refusing_model(world: &mut E2eWorld) {
    // The served model id is passed for the reason `user_sends_oneshot_chat`
    // gives: no dependence on default-model resolution. Unlike that step this
    // one must not assert success — the turn is refused, which is the point —
    // so it goes through `run_local_chat_for_failure` and the `Then` steps
    // read the exit code and stderr.
    let model = world.model_name.clone().expect("no model name set");
    run_local_chat_for_failure(world, &["--model", &model]);
}

#[then(
    "the one-shot chat error says the request is larger than the model's context window and what counts toward it"
)]
async fn oneshot_chat_error_explains_the_overflow(world: &mut E2eWorld) {
    use crate::e2e::dash_steps::{
        CONTEXT_OVERFLOW_CAUSES, CONTEXT_OVERFLOW_REMEDY, CONTEXT_OVERFLOW_SENTENCE,
        OVERFLOW_COUNTS_AS_SHOWN,
    };
    // Squashed so a marker the CLI's own wrapping broke across two lines still
    // matches: it wraps to the terminal width, and the width a test process
    // sees is not fixed.
    let stderr = e2e_cucumber::flatten_whitespace(chat_stderr(world));
    for marker in [
        CONTEXT_OVERFLOW_SENTENCE,
        OVERFLOW_COUNTS_AS_SHOWN,
        CONTEXT_OVERFLOW_CAUSES,
        CONTEXT_OVERFLOW_REMEDY,
    ] {
        assert!(
            stderr.contains(&e2e_cucumber::flatten_whitespace(marker)),
            "the one-shot CLI must explain the overflow in the same words the Chat tab does; \
             `{marker}` is missing from:\n{stderr}"
        );
    }
}

#[then("the one-shot chat error shows none of the provider's wire detail")]
async fn oneshot_chat_error_hides_the_wire_detail(world: &mut E2eWorld) {
    use crate::e2e::dash_steps::REFUSAL_BODY_WIRE_DETAIL;
    let stderr = e2e_cucumber::flatten_whitespace(chat_stderr(world));
    // Only the refusal body's own markers: the Chat tab's `HttpError` wrapper
    // comes from `rig`, which this funnel does not go through, so asserting it
    // absent here would be a check that cannot fail.
    for noise in REFUSAL_BODY_WIRE_DETAIL {
        assert!(
            !stderr.contains(&e2e_cucumber::flatten_whitespace(noise)),
            "`{noise}` leaked into the CLI's error:\n{stderr}"
        );
    }
    // The bare status line is what the user used to get instead of the
    // sentence, so its absence is the regression this scenario exists for —
    // and it is this funnel's own transport wrapper, too generic for a TUI
    // screen but exact enough for a CLI message.
    assert!(
        !stderr.contains("local provider returned"),
        "the raw transport refusal must not reach the user:\n{stderr}"
    );
}

#[then("the CLI says a local server is running and prints the chat command naming that model")]
async fn cli_names_the_ready_server(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let stderr = chat_stderr(world);
    assert!(
        stderr.contains("A local server is running") && stderr.contains(&format!("  {model}\n")),
        "the message must say a server is running and list it by name:\n{stderr}"
    );
    assert!(
        !stderr.contains("No local assistant is running yet."),
        "a ready server must not be reported as missing:\n{stderr}"
    );
    let commands = offered_chat_commands(stderr);
    assert!(
        commands
            .iter()
            .any(|line| line.starts_with(&format!("rocm chat --provider local --model {model}"))),
        "the message must print the command that uses the ready server:\n{stderr}"
    );
}

#[when("the user runs the chat command the CLI printed")]
async fn user_runs_the_printed_chat_command(world: &mut E2eWorld) {
    // The advice is only worth printing if following it clears the condition
    // that printed it, so run exactly the line shown, minus the program name.
    let stderr = chat_stderr(world).to_owned();
    let line = offered_chat_commands(&stderr)
        .into_iter()
        .next()
        .expect("the CLI printed no chat command");
    // The CLI quotes each argument for a POSIX shell, so split it the way a
    // shell would; a prompt or model name with a space stays one argument.
    let words = shlex::split(line)
        .unwrap_or_else(|| panic!("the printed chat command is not valid shell: {line}"));
    let args: Vec<&str> = words.iter().skip(1).map(String::as_str).collect();
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    assert!(
        rc == 0,
        "the printed command must work (rc={rc}):\n{stdout}\n{stderr}"
    );
    world.cli_output = Some(stdout);
}

#[then("the served model received the prompt")]
async fn served_model_received_the_prompt(world: &mut E2eWorld) {
    let requests = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .chat_requests();
    assert!(
        requests
            .iter()
            .any(|request| request.to_string().contains(LOCAL_CHAT_PROMPT)),
        "the model must receive the prompt when the printed command is run, got {requests:?}"
    );
}

#[then("the CLI says on stderr that no local assistant is running yet")]
async fn cli_says_no_assistant_on_stderr(world: &mut E2eWorld) {
    let stderr = chat_stderr(world);
    assert!(
        stderr.contains("No local assistant is running yet."),
        "stderr must say no local assistant is running:\n{stderr}"
    );
}

#[then("the CLI offers a chat command for that model without --tools and says why")]
async fn cli_offers_a_command_without_tools(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let stderr = chat_stderr(world);
    let commands = offered_chat_commands(stderr);
    assert!(
        commands
            .iter()
            .any(|line| line.starts_with(&format!("rocm chat --provider local --model {model}"))),
        "the message must print a chat command for the ready server:\n{stderr}"
    );
    assert!(
        commands.iter().all(|line| !line.contains("--tools")),
        "the offered command must not keep --tools:\n{stderr}"
    );
    assert!(
        stderr.contains("--tools is left out")
            && stderr.contains("only with the built-in assistant"),
        "the message must say why --tools is left out:\n{stderr}"
    );
}

#[then("the CLI says --tools uses only the built-in assistant, not that no model was given")]
async fn cli_says_tools_ignores_the_model(world: &mut E2eWorld) {
    let stderr = chat_stderr(world);
    assert!(
        stderr.contains("A local server is running"),
        "a ready server must not be reported as missing:\n{stderr}"
    );
    assert!(
        !stderr.contains("Without --model"),
        "the user passed --model, so the message must not say they did not:\n{stderr}"
    );
    assert!(
        stderr.contains("With --tools") && stderr.contains("even when --model names another model"),
        "the message must say --tools uses only the built-in assistant:\n{stderr}"
    );
}

#[then("the CLI says no ready server serves that model and lists the ready one")]
async fn cli_lists_the_ready_server_for_an_unserved_model(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let stderr = chat_stderr(world);
    assert!(
        stderr.contains(&format!("No ready local server serves `{UNSERVED_MODEL}`"))
            && stderr.contains(&format!("  {model}\n")),
        "the message must name the unserved model and list what is ready:\n{stderr}"
    );
}

#[then("the served model never received the prompt")]
async fn served_model_never_received_the_prompt(world: &mut E2eWorld) {
    // The CLI's own readiness probe ("Say ok.") reaches the model on the way to
    // finding it ready; the user's prompt must not.
    let requests = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .chat_requests();
    let sent = requests
        .iter()
        .filter(|request| request.to_string().contains(LOCAL_CHAT_PROMPT))
        .collect::<Vec<_>>();
    assert!(
        sent.is_empty(),
        "nothing may be sent to the model, but it received {sent:?}"
    );
}

// ── A live local assistant on the GPU (chat-40) ─────────────────────

/// The prompt chat-40 sends, asking for the ROCm tools: the one the manual
/// acceptance script this scenario replaced used.
const LOCAL_ASSISTANT_PROMPT: &str =
    "Use ROCm tools to check this computer and summarize the setup.";

/// How long `rocm chat` may take to answer from the real model.
const LOCAL_ASSISTANT_CHAT_BUDGET: Duration = Duration::from_mins(6);

/// How long the record and the endpoint may take to settle once the serve step
/// has returned: it waited for the model to be listed loaded, so what is left is
/// the record adopting the engine's state and the backend appearing in a listing.
const LOCAL_ASSISTANT_SETTLE: Duration = Duration::from_mins(2);

/// The service record of the Lemonade server holding the built-in assistant,
/// once `rocm services list --json` reports it ready. A status that cannot
/// recover ends the wait at once, naming it.
async fn built_in_assistant_record(world: &mut E2eWorld) -> Value {
    let deadline = Instant::now() + LOCAL_ASSISTANT_SETTLE;
    loop {
        let seen = match read_built_in_assistant_service(world) {
            AssistantService::Ready(record) => return record,
            AssistantService::Failed(status, record) => {
                let headline = format!("the assistant's service reached `{status}`:\n{record}");
                panic!(
                    "{}",
                    assistant_failure(world, headline, endpoint_of(&record)).await
                )
            }
            AssistantService::Waiting(status, record) => format!("status `{status}`:\n{record}"),
            AssistantService::Missing(listing) => {
                format!("no lemonade service for {BUILTIN_ASSISTANT_MODEL_ID} in:\n{listing}")
            }
            // Not a state to wait out: the listing is the CLI's own, so a failure
            // to read it is reported now, with the log of the service that was
            // started, which is what teardown deletes next.
            AssistantService::Unreadable(why) => {
                let headline = format!("the services listing could not be read: {why}");
                panic!("{}", assistant_failure(world, headline, None).await)
            }
        };
        if Instant::now() >= deadline {
            let headline = format!(
                "after {}s the assistant's service was still not ready; last seen {seen}",
                LOCAL_ASSISTANT_SETTLE.as_secs()
            );
            panic!("{}", assistant_failure(world, headline, None).await);
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// The endpoint a service record names.
fn endpoint_of(record: &Value) -> Option<String> {
    record
        .get("endpoint_url")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// A step's failure message with the evidence that goes with it: the service's
/// log (copied into the results folder), the router's health and the processes
/// at that moment.
///
/// The failures of the assistant's live scenario (chat-40) after the serve step
/// end here: `built_in_assistant_record` (a failed service, a listing that cannot
/// be read, a timeout), `built_in_assistant_record_is_a_gpu_required_lemonade_server`,
/// `lemonade_reports_the_assistant_loaded_on_a_gpu_backend` (a record with no
/// endpoint, a timeout), `user_sends_a_tools_chat_to_the_built_in_assistant` and
/// `the_reply_is_the_local_assistants`. The serve step collects the same
/// evidence itself (`serve_and_wait`), and the mock scenarios chat-41 and chat-42
/// start no service. The service's log is deleted with the scenario's temporary
/// folder when teardown stops the service, so a failure that quotes only what
/// the client saw loses what tells a slow generation from a crashed server
/// (see [`crate::chat_failure_report`]).
///
/// `endpoint` is the one the service record names where the step has the record,
/// which is what the log is looked up by; otherwise the one the serve step
/// recorded.
async fn assistant_failure(
    world: &mut E2eWorld,
    headline: String,
    endpoint: Option<String>,
) -> String {
    let evidence = crate::e2e::serving_steps::service_evidence(
        endpoint.or_else(|| world.endpoint.clone()),
        world.chat_evidence_inputs(),
    )
    .await;
    format!("{headline}\n{evidence}")
}

/// Read the services listing once and sort the assistant's record.
///
/// `--all` is what lets a service that is no longer live be seen: the plain
/// listing leaves out every record that is not `ready`, `running`, `starting` or
/// `recovering` (`render_services_json` in `apps/rocm/src/services_text.rs`), so
/// a server that died after serving would read as missing, not as failed. The
/// listing is newest first, so the first match is the service this scenario
/// started. A listing that cannot be read comes back as
/// [`AssistantService::Unreadable`] and never as a panic here: this is the one
/// place the listing is parsed, and the steps that ask report that outcome with
/// the service's log (see [`assistant_failure`]).
fn read_built_in_assistant_service(world: &E2eWorld) -> AssistantService {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["services", "list", "--all", "--json"]);
    sort_assistant_listing(BUILTIN_ASSISTANT_MODEL_ID, rc, &stdout, &stderr)
}

/// The engine's state file, which the service record names: the route it served
/// the model by and the backend it recorded for the server it launched. `None`
/// when it cannot be read, which [`route_of`] judges as a router.
fn engine_state(record: &Value) -> Option<Value> {
    let path = record.get("engine_state_path").and_then(Value::as_str)?;
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

#[given("the built-in assistant is being served on lemonade under the GPU-required policy")]
async fn setup_built_in_assistant_on_the_gpu(world: &mut E2eWorld) {
    // The command the CLI itself advises for the assistant
    // (`apps/rocm/src/chat/intent.rs`), with the policy spelled out, as the
    // manual script spelled it, though it is also the default.
    crate::e2e::serving_steps::serve_and_wait(
        world,
        &[
            "serve",
            "qwen",
            "--engine",
            "lemonade",
            "--device",
            "gpu_required",
            "--managed",
        ],
        BUILTIN_ASSISTANT_MODEL_ID,
        "Qwen3-4B",
    )
    .await;
}

#[then(
    "the built-in assistant's service record shows a ready lemonade server under the GPU-required policy"
)]
async fn built_in_assistant_record_is_a_gpu_required_lemonade_server(world: &mut E2eWorld) {
    let record = built_in_assistant_record(world).await;
    if let Err(why) = check_service_record(&record) {
        let headline = format!("the assistant's service record is wrong: {why}\n{record}");
        panic!(
            "{}",
            assistant_failure(world, headline, endpoint_of(&record)).await
        );
    }
}

#[then("the lemonade server reports the built-in assistant's model loaded on a GPU backend")]
async fn lemonade_reports_the_assistant_loaded_on_a_gpu_backend(world: &mut E2eWorld) {
    let record = built_in_assistant_record(world).await;
    let Some(endpoint) = endpoint_of(&record) else {
        let headline = format!("the service record names no endpoint:\n{record}");
        panic!("{}", assistant_failure(world, headline, None).await);
    };
    let root = api_root(&endpoint);
    // The model is matched by the id it was served under, not by the `qwen`
    // alias, which any Qwen model's name would also contain.
    let mut names = vec![BUILTIN_ASSISTANT_MODEL_ID];
    if let Some(served) = record.get("served_model_id").and_then(Value::as_str) {
        names.push(served);
    }
    let state = engine_state(&record);
    let route = route_of(state.as_ref());
    let recorded = state
        .as_ref()
        .and_then(|state| state.get("backend_requested"))
        .and_then(Value::as_str);
    let models_url = format!("{root}/models");
    let health_url = health_url(&models_url).expect("the models URL ends in /models");
    let client = reqwest::Client::new();
    let deadline = Instant::now() + LOCAL_ASSISTANT_SETTLE;
    loop {
        // Both are asked so that a failure shows what each said; which one decides
        // is `check_endpoint`'s to say.
        let health = fetch_body(&client, &health_url).await;
        let models = fetch_body(&client, &models_url).await;
        let Err(why) = check_endpoint(
            route,
            health.as_deref().ok(),
            models.as_deref().ok(),
            &names,
            recorded,
        ) else {
            return;
        };
        if Instant::now() >= deadline {
            let headline = format!(
                "after {}s the endpoint still did not report the assistant's model loaded on a \
                 GPU backend ({route:?} route): {why}\nhealth: {health:?}\nmodels: {models:?}",
                LOCAL_ASSISTANT_SETTLE.as_secs()
            );
            panic!(
                "{}",
                assistant_failure(world, headline, endpoint_of(&record)).await
            );
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// The body of `url` when it answers 2xx, else what went wrong.
async fn fetch_body(client: &reqwest::Client, url: &str) -> Result<String, String> {
    let response = client
        .get(url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|error| format!("{url}: {error}"))?;
    if !response.status().is_success() {
        return Err(format!("HTTP {} from {url}", response.status()));
    }
    response
        .text()
        .await
        .map_err(|error| format!("{url}: {error}"))
}

#[when(
    "the user sends a one-shot chat prompt with ROCm tools through the CLI to the built-in assistant on the GPU"
)]
async fn user_sends_a_tools_chat_to_the_built_in_assistant(world: &mut E2eWorld) {
    // `--model` names the service's canonical id, as the manual script did. With
    // `--tools` the CLI uses the built-in assistant whatever it says (see
    // `TOOLS_USE_ONLY_BUILTIN_ASSISTANT` in `apps/rocm/src/chat/turn.rs`).
    let record = built_in_assistant_record(world).await;
    let model = record
        .get("canonical_model_id")
        .and_then(Value::as_str)
        .map_or_else(|| BUILTIN_ASSISTANT_MODEL_ID.to_owned(), str::to_owned);
    let (stdout, stderr, rc) = crate::run_rocm_bounded_with_env(
        world,
        &[
            "chat",
            "--tools",
            "--provider",
            "local",
            "--model",
            &model,
            "--prompt",
            LOCAL_ASSISTANT_PROMPT,
        ],
        &[],
        LOCAL_ASSISTANT_CHAT_BUDGET,
    );
    world.cli_output = Some(stdout.clone());
    world.cli_stderr = Some(stderr.clone());
    world.cli_rc = Some(rc);
    if rc != 0 {
        let headline = format!("rocm chat failed (rc={rc}):\n{stdout}\n{stderr}");
        panic!(
            "{}",
            assistant_failure(world, headline, endpoint_of(&record)).await
        );
    }
}

#[given("the built-in assistant's service has failed")]
async fn the_built_in_assistants_service_has_failed(world: &mut E2eWorld) {
    // A record and nothing behind it: the check reads the listing only, so no
    // server is started and the port is never opened.
    plant_failed_assistant_record(world, 11442);
}

fn plant_failed_assistant_record(world: &E2eWorld, port: u16) {
    write_service_record_with(
        &world.app_paths().services_dir(),
        BUILTIN_ASSISTANT_MODEL_ID,
        port,
        ServiceRecordOptions {
            engine: "lemonade",
            status: "failed",
            ..ServiceRecordOptions::default()
        },
    );
}

/// What the engine of the failed service wrote before it died, for chat-42 to
/// find again in the results folder.
const ENGINE_LOG_LINE: &str = "e2e engine log: the server died while it was generating";

#[given("the built-in assistant's service has failed and left an engine log")]
async fn the_built_in_assistants_service_failed_and_left_a_log(world: &mut E2eWorld) {
    // The port is one nothing listens on, because the failure report asks the
    // endpoint for its health.
    let unused = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("cannot find an unused port")
        .port();
    plant_failed_assistant_record(world, unused);
    let log = world.app_paths().services_dir().join("e2e-mock.log");
    std::fs::write(&log, format!("{ENGINE_LOG_LINE}\n")).expect("cannot write the engine log");
}

#[then("a failed live assistant step reports the service and keeps its engine log in the results")]
async fn a_failed_live_assistant_step_keeps_the_engine_log(world: &mut E2eWorld) {
    // The message every failing step of chat-40 ends in, built from the record
    // the way those steps build it.
    let sorted = read_built_in_assistant_service(world);
    let AssistantService::Failed(_, record) = sorted else {
        panic!("the planted record was not read as a failed service: {sorted:?}");
    };
    let report = assistant_failure(world, "the chat failed".to_owned(), endpoint_of(&record)).await;
    let archived = report
        .lines()
        .find_map(|line| line.strip_prefix("archived to "))
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap_or_else(|| panic!("the report names no archived log:\n{report}"));
    let path = crate::results_path().join(archived);
    let kept = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}\n{report}", path.display()));
    // A passing run leaves nothing behind in the results folder.
    let _ = std::fs::remove_file(&path);
    assert!(
        kept.contains(ENGINE_LOG_LINE),
        "the archived log is not the engine's:\n{kept}"
    );
    assert!(
        report.contains(ENGINE_LOG_LINE),
        "the report does not quote the log's tail:\n{report}"
    );
}

#[then("the live assistant check finds that service failed, not missing")]
async fn the_live_assistant_check_finds_the_failed_service(world: &mut E2eWorld) {
    match read_built_in_assistant_service(world) {
        AssistantService::Failed(status, _) => assert_eq!(status, "failed"),
        AssistantService::Missing(listing) => panic!(
            "the check read the failed service as missing, which would make a service that died \
             after serving cost the whole wait:\n{listing}"
        ),
        AssistantService::Unreadable(why) => {
            panic!("the check could not read the services listing: {why}")
        }
        AssistantService::Ready(record) | AssistantService::Waiting(_, record) => {
            panic!("the check did not read the failed service as failed:\n{record}")
        }
    }
}

#[then("the reply comes from the local provider with ROCm tools enabled and names no CPU path")]
async fn the_reply_is_the_local_assistants(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().expect("no command was run");
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    // Both streams, since the CLI prints its own refusals on stderr.
    let output = format!("{stdout}{stderr}");
    if let Err(why) = check_chat_output(&output) {
        // The service's log says whether it was answering from the GPU, which a
        // reply that names the CPU or no service leaves open.
        let headline = format!("{why}:\n{stdout}\n--- stderr ---\n{stderr}");
        panic!("{}", assistant_failure(world, headline, None).await);
    }
}
