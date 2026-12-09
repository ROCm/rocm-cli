// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm chat`: the command handler (`run_chat_command`), the body of the
//! `Command::Chat` arm of `dispatch()` relocated here. In a terminal with no
//! `--prompt` it hands off to the dashboard chat (`dash::run_chat`), noting on
//! standard error that `--provider` is not applied there (`chat_route` makes
//! that decision); otherwise it takes the prompt from `--prompt` or piped
//! standard input and prints the reply through `chat::render_chat_prompt_text`,
//! or the status screen through `chat::render_chat_text` when there is no
//! prompt at all.
//!
//! Relocated from `main.rs`; see `docs/architecture.md`. This is a module of
//! its own, not part of `chat.rs`, because the handler calls into both
//! `chat.rs` and `dash.rs` while `dash.rs` already calls into `chat.rs`:
//! placing it in `chat.rs` would make the two
//! depend on each other. This module depends on both, and neither depends on
//! it. `Provider`, the clap enum behind `--provider`, lives in `cli.rs`, and
//! `ChatInferenceParams` stays in `main.rs`; `run_chat_command` is `pub(crate)` for `dispatch()`,
//! which calls it through the re-import `use crate::chat_cmd::run_chat_command;`.
//!
//! The source-text tests in this module's own `mod tests`
//! (`command_chat_interactive_routes_to_dash_run_chat_not_tui`,
//! `command_chat_honors_chat_mock_and_keeps_prompt_passthrough`,
//! `command_chat_reads_prompt_from_piped_stdin` and
//! `command_chat_wires_chat_route_and_its_note_from_the_real_invocation`) read
//! this file at test time and assert on the text of `run_chat_command`, so a
//! rename of the function or of the calls they look for has to be made there
//! too. They share
//! `slice_braced_block` and `strip_line_comments` with `main.rs`'s tests through
//! `crate::tests::`. The routing decision itself is `chat_route`, tested by
//! `chat_route_notes_the_provider_flag_only_where_the_dashboard_drops_it`, and
//! the line it prints is `write_route_note`, tested by
//! `write_route_note_emits_the_dashboard_note_and_nothing_else`.

use anyhow::Result;
use rocm_core::{AppPaths, interactive_terminal};

use crate::{ChatInferenceParams, Provider, chat, dash, provider_name};

/// Where `rocm chat` goes, decided from the invocation alone.
#[derive(Debug, PartialEq, Eq)]
enum ChatRoute {
    /// The interactive dashboard chat. It picks its own provider:
    /// `run_chat_command` passes `dash::run_chat` no provider, which is what
    /// makes `note` true when it says the flag is not applied. `note` is the
    /// one line printed on standard error beforehand, when there is a flag to
    /// explain.
    Dashboard { note: Option<&'static str> },
    /// The text path (one-shot prompt, piped prompt, or the status screen)
    /// with the provider to use: the flag, or `local` when it is absent.
    OneShot { provider: &'static str },
}

fn chat_route(interactive: bool, has_prompt: bool, provider: Option<Provider>) -> ChatRoute {
    if interactive && !has_prompt {
        ChatRoute::Dashboard {
            note: provider.map(|_| {
                "note: --provider is not applied in the interactive chat, which chooses its own \
                 provider; switch with /provider <name>"
            }),
        }
    } else {
        ChatRoute::OneShot {
            provider: provider.map_or("local", provider_name),
        }
    }
}

/// Writes the route's note, if it has one, as a single line to `out`
/// (standard error in `run_chat_command`).
fn write_route_note(out: &mut impl std::io::Write, route: &ChatRoute) -> std::io::Result<()> {
    match route {
        ChatRoute::Dashboard { note: Some(note) } => writeln!(out, "{note}"),
        ChatRoute::Dashboard { note: None } | ChatRoute::OneShot { .. } => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_chat_command(
    provider: Option<Provider>,
    model: Option<String>,
    prompt: Option<String>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    tools: bool,
    chat_mock: bool,
) -> Result<()> {
    let paths = AppPaths::discover()?;
    let route = chat_route(interactive_terminal(), prompt.is_some(), provider);
    let provider = match route {
        ChatRoute::Dashboard { .. } => {
            // Interactive `rocm chat` routes to the unified dash chat, which
            // auto-detects the provider and supports `/provider` switching.
            // `--provider` is not threaded into it; say so rather than drop
            // it silently. `--model` and `--tools` are dropped the same way
            // without a note.
            //
            // A note that cannot be written is discarded rather than fatal:
            // it is an aside about a flag, and failing the chat over it would
            // be worse than opening without it. `eprintln!`, which this
            // replaced, panicked instead.
            let _ = write_route_note(&mut std::io::stderr(), &route);
            return dash::run_chat(
                chat_mock,
                ChatInferenceParams {
                    temperature,
                    top_p,
                    max_tokens,
                },
                false,
            );
        }
        ChatRoute::OneShot { provider } => provider,
    };
    // Resolve the prompt from `--prompt` or, when it is omitted and
    // stdin is not a terminal, from piped standard input — the
    // documented `echo "…" | rocm chat` path. Only when neither
    // supplies a prompt do we fall back to the status screen, which
    // two kinds of invocation reach: stdin is a TTY that the
    // interactive branch above declined (it also requires stdout to be
    // one), or stdin was redirected and carried nothing but whitespace
    // — an empty pipe or `< /dev/null`.
    let prompt = match prompt {
        Some(prompt) => Some(prompt),
        None => chat::read_piped_prompt()?,
    };
    match prompt {
        Some(prompt) => print!(
            "{}",
            chat::render_chat_prompt_text(
                &paths,
                provider,
                model.as_deref(),
                &prompt,
                tools,
                ChatInferenceParams {
                    temperature,
                    top_p,
                    max_tokens,
                },
            )?
        ),
        None => print!("{}", chat::render_chat_text(&paths, provider)?),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use crate::tests::{slice_braced_block, strip_line_comments};

    use super::{ChatRoute, Provider, chat_route, write_route_note};

    /// The source of `chat_cmd.rs`, where the `Command::Chat` handler lives
    /// (it was the arm's own body in `dispatch()` in `main.rs`).
    fn chat_cmd_source() -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("chat_cmd.rs");
        fs::read_to_string(path).expect("read apps/rocm/src/chat_cmd.rs")
    }

    /// Extract the `Command::Chat` handler, `run_chat_command`: its parameter
    /// list (where the `--chat-mock` and sampling fields are visible, as the
    /// arm's destructure pattern once showed them) followed by its brace-balanced
    /// body, so both the received fields and the dispatch code are visible.
    fn command_chat_handler_body(src: &str) -> String {
        let name = "pub(crate) fn run_chat_command(";
        let fn_at = src.find(name).expect("Command::Chat handler present");
        let from_params = &src[fn_at + name.len()..];
        // The parameter list ends at the signature's `) -> Result<()> {`, which
        // is also the opener of the body block.
        let opener = ") -> Result<()> {";
        let params_end = from_params
            .find(opener)
            .expect("handler signature ends with `) -> Result<()> {`");
        let body = slice_braced_block(&from_params[params_end..], opener);
        // Return the parameter list + body together.
        format!("{}{}", &from_params[..params_end], body)
    }

    #[test]
    fn command_chat_interactive_routes_to_dash_run_chat_not_tui() {
        let src = chat_cmd_source();
        let body = strip_line_comments(&command_chat_handler_body(&src));
        assert!(
            body.contains("dash::run_chat("),
            "interactive `rocm chat` must route to dash::run_chat(...); body:\n{body}"
        );
        assert!(
            !body.contains("tui::run"),
            "Command::Chat handler must NOT call tui::run after the reroute; body:\n{body}"
        );
    }

    /// `--provider` on an interactive `rocm chat` is not applied (the
    /// dashboard chat picks its own provider), so the route says so, and only
    /// there. The interactive branch needs a terminal, which CI lacks, so the
    /// decision is tested directly. The route is the state: `Dashboard` carries
    /// no provider, and every other combination carries the provider the text
    /// path uses.
    #[test]
    fn chat_route_notes_the_provider_flag_only_where_the_dashboard_drops_it() {
        let flag = Some(Provider::Anthropic);
        // Interactive terminal, no prompt, a --provider: the dashboard, with
        // a note that names the flag and the way to switch.
        let ChatRoute::Dashboard { note: Some(note) } = chat_route(true, false, flag) else {
            panic!("interactive with a provider flag must open the dashboard with a note");
        };
        assert!(
            note.starts_with("note: --provider is not applied"),
            "{note}"
        );
        assert!(note.contains("/provider <name>"), "{note}");
        assert!(
            note.is_ascii() && !note.contains('\n') && !note.contains('`'),
            "{note}"
        );
        // The flag counts whichever provider it names.
        for provider in [Provider::Local, Provider::Openai] {
            assert_eq!(
                chat_route(true, false, Some(provider)),
                ChatRoute::Dashboard { note: Some(note) }
            );
        }
        // No flag, nothing to explain.
        assert_eq!(
            chat_route(true, false, None),
            ChatRoute::Dashboard { note: None }
        );
        // A prompt, or no terminal, stays on the text path, where the flag is
        // honored: no note, and the provider is the one named.
        for (interactive, has_prompt) in [(true, true), (false, true), (false, false)] {
            assert_eq!(
                chat_route(interactive, has_prompt, flag),
                ChatRoute::OneShot {
                    provider: "anthropic"
                },
                "interactive={interactive} has_prompt={has_prompt}"
            );
            assert_eq!(
                chat_route(interactive, has_prompt, Some(Provider::Openai)),
                ChatRoute::OneShot { provider: "openai" }
            );
            assert_eq!(
                chat_route(interactive, has_prompt, None),
                ChatRoute::OneShot { provider: "local" }
            );
        }
    }

    /// `chat_route_notes_the_provider_flag_only_where_the_dashboard_drops_it`
    /// proves the decision and `write_route_note_emits_the_dashboard_note_and_nothing_else`
    /// the line, but the handler's own wiring needs a terminal, which CI lacks:
    /// this checks that it asks `chat_route` about the real invocation (the
    /// terminal, whether a prompt was given, and the `--provider` it received)
    /// and prints the note through `write_route_note` before the hand-off —
    /// discarding, not propagating, a failure to write it, which `let _ = `
    /// pins literally: a bare substring match on the call would pass equally
    /// whether the result is discarded or turned into an early return with
    /// `?`, so it would not catch that change reversing the comment above the
    /// call site.
    #[test]
    fn command_chat_wires_chat_route_and_its_note_from_the_real_invocation() {
        let src = chat_cmd_source();
        let body = strip_line_comments(&command_chat_handler_body(&src));
        let route_call = "chat_route(interactive_terminal(), prompt.is_some(), provider)";
        assert!(
            body.contains(route_call),
            "the handler must route on the real terminal, prompt and provider; body:\n{body}"
        );
        let note_call = "let _ = write_route_note(&mut std::io::stderr(), &route)";
        let note_at = body.find(note_call).unwrap_or_else(|| {
            panic!("the handler must discard the note's write result; body:\n{body}")
        });
        let dash_at = body.find("dash::run_chat(").expect("dashboard hand-off");
        assert!(
            body.find(route_call) < Some(note_at) && note_at < dash_at,
            "the note is printed after routing and before the dashboard opens; body:\n{body}"
        );
    }

    /// The line itself, through the helper the handler prints it with: the
    /// exact note and a newline for the dashboard route, and no output for any
    /// other route. This pins the wording; that the route is chosen as the note
    /// says is proven by
    /// `chat_route_notes_the_provider_flag_only_where_the_dashboard_drops_it`,
    /// and that `/provider <name>` does switch the provider by
    /// `slash_provider_switches_backend` in `rocm-dash-tui`'s `app/slash.rs`.
    #[test]
    fn write_route_note_emits_the_dashboard_note_and_nothing_else() {
        let mut out = Vec::new();
        write_route_note(&mut out, &chat_route(true, false, Some(Provider::Openai)))
            .expect("write to a Vec");
        assert_eq!(
            String::from_utf8(out).expect("utf-8"),
            "note: --provider is not applied in the interactive chat, which chooses its own \
             provider; switch with /provider <name>\n"
        );
        for route in [
            chat_route(true, false, None),
            chat_route(true, true, Some(Provider::Openai)),
            chat_route(false, false, Some(Provider::Openai)),
        ] {
            let mut out = Vec::new();
            write_route_note(&mut out, &route).expect("write to a Vec");
            assert!(out.is_empty(), "{route:?} printed {out:?}");
        }
    }

    #[test]
    fn command_chat_honors_chat_mock_and_keeps_prompt_passthrough() {
        let src = chat_cmd_source();
        let body = strip_line_comments(&command_chat_handler_body(&src));
        // --chat-mock is forwarded into the dash reroute.
        assert!(
            body.contains("chat_mock,") || body.contains("chat_mock\n"),
            "Command::Chat must destructure the --chat-mock field; body:\n{body}"
        );
        assert!(
            body.contains("dash::run_chat(") && body.contains("chat_mock,"),
            "--chat-mock must be forwarded to run_chat; body:\n{body}"
        );
        assert!(
            body.contains("ChatInferenceParams")
                && body.contains("temperature,")
                && body.contains("top_p,")
                && body.contains("max_tokens,"),
            "sampling controls must be forwarded to interactive dash chat; body:\n{body}"
        );
        // The scriptable prompt passthrough stays on the text render path,
        // NOT the dash/TUI.
        assert!(
            body.contains("chat::render_chat_prompt_text("),
            "prompt passthrough must still call render_chat_prompt_text; body:\n{body}"
        );
        assert!(
            body.contains("chat::render_chat_text("),
            "non-interactive no-prompt path must still call render_chat_text; body:\n{body}"
        );
    }

    #[test]
    fn command_chat_reads_prompt_from_piped_stdin() {
        // A structural guard on the wiring, not a behavioral test: the handler
        // reads the real fd 0, which an in-process test cannot pipe. The
        // behavior — piped text reaching the model unaltered — is covered end
        // to end by the `chat-09` scenario (`@id:chat-cli-stdin-prompt`); what
        // is checked here is that the `--prompt`-less arm still resolves the
        // prompt from `read_piped_prompt`, with the result feeding the dispatch
        // rather than being discarded or read after the send decision is
        // already made.
        let src = chat_cmd_source();
        let body = strip_line_comments(&command_chat_handler_body(&src));
        assert!(
            body.contains("chat::read_piped_prompt("),
            "no-prompt path must read piped stdin via read_piped_prompt; body:\n{body}"
        );
        assert!(
            body.contains("None => chat::read_piped_prompt()?"),
            "the piped read must supply the prompt that is dispatched (and \
             propagate its error), not be a discarded call; body:\n{body}"
        );
        let read_at = body
            .find("chat::read_piped_prompt(")
            .expect("asserted above");
        let send_at = body
            .find("chat::render_chat_prompt_text(")
            .unwrap_or_else(|| panic!("chat handler no longer sends a prompt; body:\n{body}"));
        assert!(
            read_at < send_at,
            "stdin must be read before the send/status-screen decision, or a \
             piped prompt cannot influence it; body:\n{body}"
        );
    }
}
