// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Chat tab — a TUI-local conversation surface.
//!
//! Until the user accepts the detected endpoint (`ChatConsent`), the tab shows a
//! consent gate or an empty state; once accepted it draws the transcript and
//! the input line of the real chat, whose backend sits behind the `AgentClient`
//! trait. The transcript and input buffer are plain TUI state on `AppState`
//! (`rocm-dash-core` carries no chat types).

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};

use crate::app::{AppState, ChatConsent, ChatRole, ChatTurn, TailViewport};
use crate::ui::panel::{self, BoxRole};
use crate::ui::theme::Theme;

/// Block glyph used to mark the text-entry caret while focused.
const CURSOR_GLYPH: &str = "▋";

/// Shown in place of the waiting spinner once the reply has begun arriving:
/// the transcript is already moving, so this only has to say the turn is not
/// over — which is also what says a new message cannot be sent yet
/// (`AppState::submit_chat` returns early while `chat_sending`).
const STREAMING_HINT: &str = "▋ the reply is arriving above…";

/// Transcript panel title when no backend is built and nothing can be named.
const TITLE_PREFIX: &str = "Chat";
/// Appended when the model id is the resolver's placeholder rather than a name
/// the endpoint actually reported, so the placeholder cannot read as a model.
const UNRESOLVED_MODEL_SUFFIX: &str = " (endpoint reported no model)";
/// Stand-in for the above where the panel is too narrow to carry it.
const UNRESOLVED_MODEL_SHORT: &str = "(model unknown)";
/// Below this width a named title is all frame and ellipsis, so the bare
/// prefix says more than a one-letter stub of the model would.
const MIN_NAMED_TITLE: usize = 10;
/// Cells the rounded frame costs a label on the top row: two corners, two
/// bracket glyphs, and the one more `panel::title_fits` insists on past them.
///
/// Taken from that function rather than re-derived — it drops a label one cell
/// over instead of shortening it, so a budget a single cell too generous
/// removes the title altogether rather than truncating it.
const TITLE_FRAME_COST: usize = 5;

pub fn draw(f: &mut Frame, area: Rect, state: &mut AppState, theme: &Theme) {
    // Until the user consents to the detected endpoint, the tab shows a gate /
    // empty-state instead of the transcript+input surface.
    if state.chat_consent != ChatConsent::Accepted {
        draw_consent(f, area, state, theme);
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(0), Constraint::Length(3)])
        .split(area);

    draw_transcript(f, rows[0], state, theme);
    draw_input(f, rows[1], state, theme);
}

/// Render the consent prompt / empty-state, depending on detection + decision.
fn draw_consent(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let endpoint = state
        .chat_llm
        .as_ref()
        .map(|c| format!("{}  (model: {})", c.base_url, c.model));

    // Detect-flow states take over the gate: a probe in flight, then an offer.
    let detect_hint = Line::from(vec![
        Span::styled(
            "[d] ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("detect a local engine", Style::default().fg(theme.fg)),
    ]);

    let (title, lines): (&str, Vec<Line>) = if state.chat_detecting {
        (
            " Chat — detecting… ",
            vec![Line::from(Span::styled(
                "Probing for a local engine (Lemonade :13305 / vLLM :8000 / a rocm serve service)…",
                Style::default().fg(theme.fg),
            ))],
        )
    } else if let Some(offer) = state.chat_detect_offer.as_ref() {
        (
            " Chat — use detected engine? ",
            vec![
                Line::from(Span::styled(
                    "Detected a local engine:",
                    Style::default().fg(theme.fg),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    format!("{}  (model: {})", offer.base_url, offer.model),
                    Style::default()
                        .fg(theme.accent)
                        .add_modifier(Modifier::BOLD),
                )),
                Line::raw(""),
                Line::from(vec![
                    Span::styled(
                        "[y] ",
                        Style::default().fg(theme.ok).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("use now    ", Style::default().fg(theme.fg)),
                    Span::styled(
                        "[s] ",
                        Style::default()
                            .fg(theme.accent)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("use & save    ", Style::default().fg(theme.fg)),
                    Span::styled(
                        "[n] ",
                        Style::default().fg(theme.err).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("dismiss", Style::default().fg(theme.fg)),
                ]),
                Line::raw(""),
                Line::from(Span::styled(
                    "'use now' lasts this session; 'use & save' writes tui.chat_url to your config.",
                    Style::default().fg(theme.muted),
                )),
            ],
        )
    } else {
        // Normal consent gate, with a detect affordance + last-attempt message.
        let (title, mut lines) = consent_gate_lines(state, theme, endpoint);
        lines.push(Line::raw(""));
        lines.push(detect_hint);
        if let Some(m) = state.chat_detect_msg.as_ref() {
            lines.push(Line::from(Span::styled(
                m.clone(),
                Style::default().fg(theme.warn),
            )));
        }
        (title, lines)
    };

    let inner = panel::bento(f, area, Some(title), BoxRole::Neutral, false, theme);
    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    f.render_widget(p, inner);
}

/// The base consent-gate content for the current consent state (without the
/// detect affordance, which the caller appends).
fn consent_gate_lines<'a>(
    state: &AppState,
    theme: &Theme,
    endpoint: Option<String>,
) -> (&'a str, Vec<Line<'a>>) {
    match state.chat_consent {
        ChatConsent::Pending => (
            " Chat — use this endpoint? ",
            vec![
                Line::from(Span::styled(
                    "An LLM endpoint was detected for chat:",
                    Style::default().fg(theme.fg),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    endpoint.unwrap_or_else(|| "(unknown)".into()),
                    Style::default()
                        .fg(theme.accent)
                        .add_modifier(Modifier::BOLD),
                )),
                Line::raw(""),
                Line::from(vec![
                    Span::styled(
                        "[y] ",
                        Style::default().fg(theme.ok).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("use it    ", Style::default().fg(theme.fg)),
                    Span::styled(
                        "[n] ",
                        Style::default().fg(theme.err).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("not now", Style::default().fg(theme.fg)),
                ]),
                Line::raw(""),
                Line::from(Span::styled(
                    "Your request only leaves this machine after you accept.",
                    Style::default().fg(theme.muted),
                )),
            ],
        ),
        ChatConsent::Declined => (
            " Chat — disabled ",
            vec![
                Line::from(Span::styled(
                    "Chat is off. No requests will be sent.",
                    Style::default().fg(theme.fg),
                )),
                Line::raw(""),
                Line::from(vec![
                    Span::styled(
                        "[y] ",
                        Style::default().fg(theme.ok).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        endpoint.map_or_else(|| "enable".into(), |e| format!("enable {e}")),
                        Style::default().fg(theme.fg),
                    ),
                ]),
            ],
        ),
        // Unavailable (or Accepted, which never reaches here).
        _ => (
            " Chat — no endpoint detected ",
            vec![
                Line::from(Span::styled(
                    "No LLM endpoint was detected.",
                    Style::default().fg(theme.fg),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    "To enable chat, point it at an OpenAI-compatible endpoint:",
                    Style::default().fg(theme.muted),
                )),
                Line::from(Span::styled(
                    "  • --chat-url http://host:port  (or tui.chat_url in config)",
                    Style::default().fg(theme.muted),
                )),
                Line::from(Span::styled(
                    "  • OPENAI_BASE_URL in the environment",
                    Style::default().fg(theme.muted),
                )),
                Line::from(Span::styled(
                    "  • or run a local endpoint (vLLM :8000, a rocm serve service)",
                    Style::default().fg(theme.muted),
                )),
            ],
        ),
    }
}

/// Shorten `s` to `max` cells, spending the last one on an ellipsis so the cut
/// is visible.
fn ellipsize(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let keep: String = s.chars().take(max.saturating_sub(1)).collect();
    format!("{keep}…")
}

/// Build the transcript panel title, naming the model the live backend sends
/// to. `panel_width` is the panel's outer width, which bounds the top row.
///
/// Pure, so the narrow-terminal and placeholder cases are unit-testable
/// without a `Frame`.
fn transcript_title(model: Option<&str>, unresolved: bool, panel_width: u16) -> String {
    let Some(model) = model.map(str::trim).filter(|m| !m.is_empty()) else {
        return TITLE_PREFIX.to_string();
    };
    let budget = usize::from(panel_width).saturating_sub(TITLE_FRAME_COST);

    let full = if unresolved {
        format!("{TITLE_PREFIX} — {model}{UNRESOLVED_MODEL_SUFFIX}")
    } else {
        format!("{TITLE_PREFIX} — {model}")
    };
    if full.chars().count() <= budget {
        return full;
    }
    // Truncating the placeholder would strand "local-model" looking like a
    // real name, which is the one thing the suffix exists to prevent.
    if unresolved {
        let short = format!("{TITLE_PREFIX} — {UNRESOLVED_MODEL_SHORT}");
        return if short.chars().count() <= budget {
            short
        } else {
            TITLE_PREFIX.to_string()
        };
    }
    if budget < MIN_NAMED_TITLE {
        return TITLE_PREFIX.to_string();
    }
    // Ask the frame rather than trust the arithmetic: a label it refuses is
    // not drawn at all, so a wrong budget costs the whole title.
    let shortened = ellipsize(&full, budget);
    if panel::title_fits(panel_width, &shortened) {
        shortened
    } else {
        TITLE_PREFIX.to_string()
    }
}

/// Render the scrolling transcript. Empty state shows an actionable hint.
fn draw_transcript(f: &mut Frame, area: Rect, state: &mut AppState, theme: &Theme) {
    let title = transcript_title(
        state.chat_active_model.as_deref(),
        state.chat_model_is_placeholder,
        area.width,
    );
    let inner = panel::bento(f, area, Some(&title), BoxRole::Secondary, false, theme);

    let lines = if state.chat.is_empty() {
        vec![
            Line::from(Span::styled(
                "No messages yet.",
                Style::default().fg(theme.muted),
            )),
            Line::raw(""),
            Line::from(Span::styled(
                "Press i (or Enter) to start typing, Enter to send, Esc to leave insert mode.",
                Style::default().fg(theme.muted),
            )),
        ]
    } else {
        transcript_lines_from_turns(&state.chat, theme)
    };
    let wrap = Wrap { trim: false };
    let unbarred_rows = Paragraph::new(lines.as_slice())
        .wrap(wrap)
        .line_count(inner.width);
    let body_width = if unbarred_rows > usize::from(inner.height) && inner.width >= 2 {
        inner.width - 1
    } else {
        inner.width
    };
    let rendered_rows = Paragraph::new(lines.as_slice())
        .wrap(wrap)
        .line_count(body_width);
    let viewport = TailViewport::measure(
        rendered_rows,
        usize::from(inner.height),
        state.chat_scroll,
        state.chat_follow,
    );
    state.chat_max_scroll = viewport.max_scroll;
    state.chat_scroll = viewport.scroll;
    state.chat_follow = viewport.follow;

    let body = panel::vertical_scrollbar(
        f,
        inner,
        viewport.rendered_rows,
        viewport.viewport_rows,
        usize::from(viewport.scroll),
        theme,
    );
    state.record_scrollbar(
        inner,
        body,
        false,
        viewport.rendered_rows,
        viewport.viewport_rows,
        crate::app::ScrollTarget::Chat,
    );
    let paragraph = Paragraph::new(lines)
        .wrap(wrap)
        .scroll((viewport.scroll, 0));
    f.render_widget(paragraph, body);
}

/// Pure transcript → styled lines mapping. Each turn becomes a role-prefixed,
/// role-colored line. Kept free of `Frame` so it can be unit-tested.
fn transcript_lines_from_turns<'a>(turns: &'a [ChatTurn], theme: &Theme) -> Vec<Line<'a>> {
    let mut lines = Vec::with_capacity(turns.len());
    for turn in turns {
        let (prefix, color) = match turn.role {
            ChatRole::User => ("you  ", theme.accent),
            ChatRole::Agent => ("rocm ", theme.fg),
            ChatRole::Error => ("err  ", theme.err),
            ChatRole::System => ("··   ", theme.muted),
        };
        // Multi-line content (e.g. an answer plus a "⚙ via: …" fired-tools annotation)
        // renders one terminal line per segment; continuation lines are indented
        // to align under the first line's content.
        for (i, seg) in turn.content.split('\n').enumerate() {
            let lead = if i == 0 { prefix } else { "     " };
            lines.push(Line::from(vec![
                Span::styled(
                    lead,
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(seg, Style::default().fg(color)),
            ]));
        }
    }
    lines
}

/// Render the single-row input line. While focused, a caret glyph trails the
/// buffer; otherwise a muted hint invites focus.
fn draw_input(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let health = state.chat_endpoint_health();

    // While a request is in flight the input line is replaced by a spinner and
    // the caret is suppressed: sending is refused until the reply or error turn
    // lands (`AppState::submit_chat` returns early while `chat_sending`). When
    // the backing endpoint isn't ready yet, say so instead of an unexplained
    // spinner.
    //
    // Once the answer starts arriving the transcript above IS the progress
    // indicator, so the waiting spinner stands down and the panel says instead
    // that the turn is not over. A model that is visibly answering also settles
    // the `wait_reason` question (it cannot be unreachable), so streaming is
    // checked first.
    if state.chat_sending {
        let (title, body): (&str, String) = if state.chat_streaming() {
            ("Message (replying…)", STREAMING_HINT.to_owned())
        } else {
            match health.wait_reason() {
                Some(reason) => ("Message (waiting on the model)", format!("⠿ {reason}")),
                None => ("Message (sending…)", "⠿ waiting for the agent…".to_owned()),
            }
        };
        let inner = panel::bento(f, area, Some(title), BoxRole::Warning, false, theme);
        let line = Line::from(Span::styled(body, Style::default().fg(theme.muted)));
        f.render_widget(Paragraph::new(line), inner);
        return;
    }

    // An endpoint that cannot answer has to be visible on arrival at the tab,
    // not only once a message has already been sent into it. The input stays
    // drawn: slash commands are the way back, and typing them must still read
    // normally.
    let down = health.blocks_send();

    // Focused input is the primary actionable surface; idle reads muted.
    let (title, role) = match (down, state.chat_focused) {
        (true, _) => ("Message (model stopped)", BoxRole::Warning),
        (false, true) => ("Message (insert)", BoxRole::Primary),
        (false, false) => ("Message", BoxRole::Muted),
    };
    let inner = panel::bento(f, area, Some(title), role, false, theme);

    let empty_hint = if down {
        "model stopped — /detect to reconnect"
    } else {
        "press i to type…"
    };

    let line = if state.chat_focused {
        Line::from(vec![
            Span::styled(state.chat_input.as_str(), Style::default().fg(theme.fg)),
            Span::styled(CURSOR_GLYPH, Style::default().fg(theme.accent)),
        ])
    } else if state.chat_input.is_empty() {
        Line::from(Span::styled(empty_hint, Style::default().fg(theme.muted)))
    } else {
        Line::from(Span::styled(
            state.chat_input.as_str(),
            Style::default().fg(theme.muted),
        ))
    };

    f.render_widget(Paragraph::new(line), inner);
}

#[cfg(test)]
mod tests {
    use rocm_dash_core::metrics::InstanceStatus;

    use super::*;
    use crate::app::{AppState, ChatTurn};

    #[test]
    fn transcript_lines_one_per_single_line_turn() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.chat.push(ChatTurn::user("hello"));
        s.chat.push(ChatTurn::agent("echo: hello"));
        s.chat.push(ChatTurn::error("boom"));
        let theme = s.theme;
        let lines = transcript_lines_from_turns(&s.chat, &theme);
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn transcript_renders_tool_annotation_on_its_own_line() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        // An agent reply carrying a tool-call surfacing annotation.
        s.chat.push(ChatTurn::agent(
            "GPU-2 is at 87% util, 71°C.\n⚙ via: gpu_status",
        ));
        let theme = s.theme;
        let lines = transcript_lines_from_turns(&s.chat, &theme);
        // The annotation splits into its own line and is visible in the render.
        assert_eq!(lines.len(), 2, "answer + annotation render as two lines");
        assert!(
            format!("{lines:?}").contains("gpu_status"),
            "the fired tool is surfaced in the transcript"
        );
    }

    #[test]
    fn draw_does_not_panic_across_consent_states() {
        use crate::app::ChatConsent;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let render = |s: &mut AppState| {
            let backend = TestBackend::new(80, 24);
            let mut term = Terminal::new(backend).unwrap();
            let theme = s.theme;
            term.draw(|f| draw(f, f.area(), s, &theme)).unwrap();
        };
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;

        // Unavailable empty-state.
        render(&mut s);

        let llm = crate::llm::LlmConfig {
            base_url: "http://127.0.0.1:8000".into(),
            model: "m".into(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        // Pending consent prompt.
        s.set_chat_config(Some(llm.clone()), false);
        render(&mut s);
        // Declined.
        s.chat_consent = ChatConsent::Declined;
        render(&mut s);

        // Accepted: populated transcript + focused input.
        s.set_chat_config(Some(llm), true);
        s.chat_focused = true;
        s.chat_input = "what's GPU-2 doing?".into();
        s.chat.push(ChatTurn::user("hi"));
        s.chat.push(ChatTurn::agent("echo: hi"));
        render(&mut s);
    }

    fn render_str(s: &mut AppState) -> String {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let backend = TestBackend::new(80, 24);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| draw(f, f.area(), s, &theme)).unwrap();
        let buf = term.backend().buffer().clone();
        buf.content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    fn render_at(s: &mut AppState, width: u16, height: u16) -> String {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let backend = TestBackend::new(width, height);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| draw(f, f.area(), s, &theme)).unwrap();
        term.backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    /// An accepted chat whose live backend reports `model`.
    fn chatting_with(model: &str) -> AppState {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "http://127.0.0.1:8000/v1".into(),
                model: model.into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.chat_active_model = Some(model.to_string());
        s
    }

    #[test]
    fn title_names_the_model_the_backend_reports() {
        assert_eq!(
            transcript_title(Some("Llama-3.2-3B"), false, 80),
            "Chat — Llama-3.2-3B"
        );
    }

    #[test]
    fn title_is_bare_when_no_backend_is_built() {
        assert_eq!(transcript_title(None, false, 80), "Chat");
        // A backend that reports an empty or blank id names nothing either.
        assert_eq!(transcript_title(Some(""), false, 80), "Chat");
        assert_eq!(transcript_title(Some("   "), false, 80), "Chat");
    }

    #[test]
    fn title_marks_the_placeholder_as_a_model_the_endpoint_never_named() {
        let title = transcript_title(Some(crate::llm::DEFAULT_CHAT_MODEL), true, 80);
        assert!(
            title.contains(crate::llm::DEFAULT_CHAT_MODEL),
            "the id actually being sent stays visible: {title:?}"
        );
        assert!(
            title.contains("no model"),
            "the placeholder must not read as a real model name: {title:?}"
        );
    }

    #[test]
    fn a_narrowed_placeholder_title_never_strands_the_bare_placeholder() {
        // Wide enough for the short stand-in but not the full suffix. The
        // failure this guards is truncating down to "Chat — local-model",
        // which reads exactly like a model the endpoint named.
        let title = transcript_title(Some(crate::llm::DEFAULT_CHAT_MODEL), true, 30);
        assert!(
            !title.contains(crate::llm::DEFAULT_CHAT_MODEL),
            "a title too narrow for the caveat must drop the id with it: {title:?}"
        );
        assert_eq!(title, "Chat — (model unknown)");
        // Narrower still: nothing honest fits, so claim nothing.
        assert_eq!(
            transcript_title(Some(crate::llm::DEFAULT_CHAT_MODEL), true, 12),
            "Chat"
        );
    }

    #[test]
    fn a_long_model_name_is_shortened_to_the_panel_width() {
        let long = "org/some-extremely-long-model-identifier-v3-instruct-awq";
        let title = transcript_title(Some(long), false, 40);
        assert!(title.starts_with("Chat — org/"), "{title:?}");
        assert!(title.ends_with('…'), "the cut is marked: {title:?}");
    }

    /// The frame drops a label one cell too wide instead of shortening it, so a
    /// title that overruns costs the whole title — including the "Chat" a
    /// reader had before this ever named a model.
    #[test]
    fn every_title_is_one_the_frame_will_actually_draw() {
        let names = [
            "m",
            "Llama-3.2-3B",
            "org/some-extremely-long-model-identifier-v3-instruct-awq",
            crate::llm::DEFAULT_CHAT_MODEL,
        ];
        for name in names {
            for unresolved in [false, true] {
                for width in 0_u16..=120 {
                    let title = transcript_title(Some(name), unresolved, width);
                    assert!(
                        title == TITLE_PREFIX || panel::title_fits(width, &title),
                        "width {width}, model {name:?}, unresolved {unresolved}: \
                         {title:?} is wider than the frame will draw, so no title \
                         renders at all"
                    );
                }
            }
        }
    }

    /// A model whose real name happens to equal the resolver's stand-in is not
    /// unresolved, and must not be captioned as if the endpoint stayed silent.
    #[test]
    fn a_model_named_like_the_placeholder_is_not_captioned_as_unresolved() {
        let title = transcript_title(Some(crate::llm::DEFAULT_CHAT_MODEL), false, 80);
        assert_eq!(title, "Chat — local-model");
        assert!(
            !title.contains("no model"),
            "an explicitly configured model must not carry the caveat: {title:?}"
        );
    }

    #[test]
    fn a_panel_too_narrow_to_name_anything_falls_back_to_the_bare_title() {
        assert_eq!(transcript_title(Some("Llama-3.2-3B"), false, 10), "Chat");
        assert_eq!(transcript_title(Some("Llama-3.2-3B"), false, 0), "Chat");
    }

    /// Pins the cutoff itself, which was otherwise free to move unnoticed.
    ///
    /// The widths are literals on purpose: derived from `MIN_NAMED_TITLE` they
    /// move with it, and the test then passes for every value of the constant
    /// it exists to pin.
    #[test]
    fn the_shortest_named_title_is_the_minimum_and_not_a_cell_less() {
        let long = "org/some-extremely-long-model-identifier-v3-instruct-awq";
        assert!(
            transcript_title(Some(long), false, 15).ends_with('…'),
            "the narrowest panel that still names a model shortens it"
        );
        assert_eq!(
            transcript_title(Some(long), false, 14),
            TITLE_PREFIX,
            "one cell under that, naming it buys too little to be worth the room"
        );
    }

    #[test]
    fn the_model_name_reaches_the_rendered_chat_surface() {
        let mut s = chatting_with("Llama-3.2-3B");
        s.chat.push(ChatTurn::user("hi"));
        let out = render_str(&mut s);
        assert!(
            out.contains("Llama-3.2-3B"),
            "the model answering is named on screen: {out:?}"
        );
    }

    #[test]
    fn the_rendered_name_follows_the_backend_not_the_configured_endpoint() {
        // What `/provider anthropic` leaves behind: `chat_llm` still points at
        // the local endpoint it replaced, while the live backend is elsewhere.
        let mut s = chatting_with("Llama-3.2-3B");
        s.chat_active_model = Some("claude-sonnet-4-6".to_string());
        let out = render_str(&mut s);
        assert!(
            out.contains("claude-sonnet-4-6"),
            "the backend actually answering is named: {out:?}"
        );
        assert!(
            !out.contains("Llama-3.2-3B"),
            "the replaced endpoint's model must not be named: {out:?}"
        );
    }

    #[test]
    fn deliberate_bottom_position_does_not_enable_follow() {
        let viewport = TailViewport::measure(30, 10, 20, false);

        assert_eq!(viewport.scroll, viewport.max_scroll);
        assert!(!viewport.follow);
    }

    #[test]
    fn transcript_segments_remain_borrowed() {
        use std::borrow::Cow;

        let mut s = AppState::new("t".into(), "default-dark".into());
        s.chat.push(ChatTurn::agent("borrow me"));
        let lines = transcript_lines_from_turns(&s.chat, &s.theme);
        assert!(matches!(
            lines[0].spans[1].content,
            Cow::Borrowed("borrow me")
        ));
    }

    #[test]
    fn wrapped_transcript_records_rendered_rows_for_scrolling() {
        let mut s = accepted_chat_at_port(8000);
        s.chat.push(ChatTurn::agent("x".repeat(500)));

        render_at(&mut s, 40, 12);

        let bars = s.scrollbars.borrow();
        let chat_bar = bars
            .iter()
            .find(|bar| bar.target == crate::app::ScrollTarget::Chat)
            .expect("wrapped transcript should overflow and draw a scrollbar");
        assert!(chat_bar.content_len > s.chat.len());
        assert_eq!(s.chat_scroll, s.chat_max_scroll);
    }

    #[test]
    fn chat_render_clamps_scroll_to_last_full_viewport() {
        let mut s = accepted_chat_at_port(8000);
        for i in 0..30 {
            s.chat.push(ChatTurn::agent(format!("message {i}")));
        }
        s.chat_follow = false;
        s.chat_scroll = u16::MAX;

        let out = render_at(&mut s, 80, 24);

        assert_eq!(s.chat_scroll, s.chat_max_scroll);
        assert!(s.chat_follow, "clamping past the bottom restores follow");
        assert!(out.contains("message 29"), "latest message remains visible");
    }

    #[test]
    fn chat_preserves_scrolled_position_but_follows_from_bottom() {
        let mut s = accepted_chat_at_port(8000);
        for i in 0..30 {
            s.chat.push(ChatTurn::agent(format!("message {i}")));
        }
        render_at(&mut s, 80, 24);
        let old_max = s.chat_max_scroll;

        s.chat_follow = false;
        s.chat_scroll = old_max.saturating_sub(3);
        s.chat.push(ChatTurn::agent("new while reviewing"));
        render_at(&mut s, 80, 24);
        assert_eq!(s.chat_scroll, old_max.saturating_sub(3));
        assert!(!s.chat_follow);

        s.chat_follow = true;
        s.chat.push(ChatTurn::agent("new while following"));
        let out = render_at(&mut s, 80, 24);
        assert_eq!(s.chat_scroll, s.chat_max_scroll);
        assert!(out.contains("new while following"));
    }

    #[test]
    fn resize_clamp_to_bottom_reenables_chat_follow() {
        let mut s = accepted_chat_at_port(8000);
        for i in 0..35 {
            s.chat.push(ChatTurn::agent(format!("message {i}")));
        }
        render_at(&mut s, 50, 14);
        s.chat_follow = false;
        s.chat_scroll = s.chat_max_scroll.saturating_sub(2);

        render_at(&mut s, 50, 24);
        assert_eq!(s.chat_scroll, s.chat_max_scroll);
        assert!(s.chat_follow);

        s.chat.push(ChatTurn::agent("latest after resize"));
        let out = render_at(&mut s, 50, 24);
        assert_eq!(s.chat_scroll, s.chat_max_scroll);
        assert!(out.contains("latest after resize"));
    }

    #[test]
    fn gate_shows_detect_affordance_and_message() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        // Unavailable empty-state offers detection.
        assert!(render_str(&mut s).contains("detect a local engine"));
        // After a fruitless detect, the message shows.
        s.set_detect_result(None);
        let out = render_str(&mut s);
        assert!(out.contains("no local engine found"));
        // `rocm serve` leases its port at launch, so no fixed one is promised.
        assert!(!out.contains("11435"), "{out:?}");
    }

    #[test]
    fn detecting_state_renders_progress() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        s.request_detect();
        let out = render_str(&mut s);
        assert!(out.contains("Probing for a local engine"));
        assert!(!out.contains("11435"), "{out:?}");
    }

    #[test]
    fn offer_state_shows_endpoint_and_choices() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        s.set_detect_result(Some(crate::llm::detected_llm_config(
            "http://localhost:13305/v1",
            Some("Llama-3.2-3B"),
        )));
        let out = render_str(&mut s);
        assert!(out.contains("Detected a local engine"));
        assert!(out.contains("localhost:13305"));
        assert!(out.contains("Llama-3.2-3B"));
        assert!(out.contains("use now"));
        assert!(out.contains("use & save"));
    }

    fn accepted_chat_at_port(port: u16) -> AppState {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        let llm = crate::llm::LlmConfig {
            base_url: format!("http://127.0.0.1:{port}/v1"),
            model: "m".into(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        s.set_chat_config(Some(llm), true);
        s
    }

    fn set_backing_instance(s: &mut AppState, port: u16, status: InstanceStatus) {
        use rocm_dash_core::metrics::Instance;
        s.instances.clear();
        s.instances.insert(
            "svc".into(),
            Instance {
                container_id: "svc".into(),
                port: Some(port),
                status,
                ..Default::default()
            },
        );
    }

    #[test]
    fn backend_wait_reason_reflects_instance_status() {
        let mut s = accepted_chat_at_port(8000);
        // No instance visible and none ever seen → the endpoint is a local
        // engine we never tracked, so there is nothing to explain.
        assert_eq!(s.chat_endpoint_health().wait_reason(), None);

        set_backing_instance(&mut s, 8000, InstanceStatus::Starting { phase: None });
        assert!(
            s.chat_endpoint_health()
                .wait_reason()
                .unwrap()
                .contains("starting up")
        );
        set_backing_instance(&mut s, 8000, InstanceStatus::Stopped);
        assert!(
            s.chat_endpoint_health()
                .wait_reason()
                .unwrap()
                .contains("stopped")
        );
        set_backing_instance(&mut s, 8000, InstanceStatus::Error);
        assert!(
            s.chat_endpoint_health()
                .wait_reason()
                .unwrap()
                .contains("error")
        );
        // A live instance needs no explanation.
        set_backing_instance(&mut s, 8000, InstanceStatus::Running);
        assert_eq!(s.chat_endpoint_health().wait_reason(), None);
        set_backing_instance(&mut s, 8000, InstanceStatus::Ready);
        assert_eq!(s.chat_endpoint_health().wait_reason(), None);
    }

    #[test]
    fn backend_wait_reason_matches_bracketed_ipv6_loopback() {
        // A bracketed IPv6 loopback endpoint must still resolve to its backing
        // instance: the shared authority parser strips the brackets so
        // `is_loopback_host` sees `::1`. A hand-rolled `rsplit(':')` used to
        // mangle this (`[::1]` host / `1]` port) and silently disable the reason.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        let llm = crate::llm::LlmConfig {
            base_url: "http://[::1]:8000/v1".into(),
            model: "m".into(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        s.set_chat_config(Some(llm), true);
        set_backing_instance(&mut s, 8000, InstanceStatus::Starting { phase: None });
        assert!(
            s.chat_endpoint_health()
                .wait_reason()
                .unwrap()
                .contains("starting up"),
            "bracketed IPv6 loopback should resolve to its backing instance"
        );
    }

    #[test]
    fn backend_wait_reason_ignores_remote_endpoint_sharing_a_local_port_number() {
        // A remote gateway can happen to use the same port number (e.g. 8000)
        // as a local daemon-tracked instance. Matching by port alone would
        // wrongly borrow that unrelated instance's status; matching requires
        // the endpoint's host to be loopback, so a remote host must fall back
        // to the generic spinner even when a same-port local instance exists.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        let llm = crate::llm::LlmConfig {
            base_url: "https://gateway.example.com:8000/v1".into(),
            model: "m".into(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        s.set_chat_config(Some(llm), true);
        set_backing_instance(&mut s, 8000, InstanceStatus::Starting { phase: None });
        assert_eq!(s.chat_endpoint_health().wait_reason(), None);
    }

    /// Scenario 1, as the user meets it: arriving at the tab after the served
    /// model stopped must show that it is gone, with the conversation still
    /// readable. Before the fix the tab drew an ordinary, ready-looking input
    /// and said nothing until a message had already been sent into it.
    #[test]
    fn idle_input_shows_the_model_stopped_after_serving_ends() {
        use rocm_dash_core::protocol::Event;

        let mut s = accepted_chat_at_port(8000);
        s.chat.push(ChatTurn::user("earlier question"));
        s.apply_event(Event::InstanceDiscovered(
            rocm_dash_core::metrics::Instance {
                container_id: "svc".into(),
                port: Some(8000),
                status: InstanceStatus::Ready,
                ..Default::default()
            },
        ));
        assert!(
            !render_str(&mut s).contains("stopped"),
            "precondition: nothing claims the model is stopped while it serves"
        );

        s.apply_event(Event::InstanceGone {
            container_id: "svc".into(),
        });

        let out = render_str(&mut s);
        assert!(
            out.contains("stopped"),
            "the idle tab must say the model is gone, got:\n{out}"
        );
        assert!(
            out.contains("earlier question"),
            "the conversation stays readable, got:\n{out}"
        );
    }

    #[test]
    fn sending_input_surfaces_startup_reason_not_generic_spinner() {
        let mut s = accepted_chat_at_port(8000);
        s.chat_sending = true;
        set_backing_instance(&mut s, 8000, InstanceStatus::Starting { phase: None });
        let out = render_str(&mut s);
        assert!(
            out.contains("starting up"),
            "shows the specific startup reason"
        );
        assert!(
            !out.contains("waiting for the agent"),
            "not the generic spinner"
        );
    }

    /// Once the answer starts arriving the transcript IS the progress
    /// indicator, so the waiting spinner stands down — but the panel still has
    /// to say the turn is not over, which is the only thing on screen telling
    /// the user the request has not finished.
    ///
    /// About what is DRAWN only. That sending stays refused for as long as
    /// this panel is drawn is `submit_chat`'s doing, pinned by
    /// `chat_submit_ignored_while_request_in_flight` in `app::actions`.
    #[test]
    fn a_streaming_reply_replaces_the_waiting_spinner_with_the_partial_answer() {
        // A remote endpoint, so `wait_reason` has nothing to say and the
        // generic spinner is what the waiting phase shows.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "https://gateway.example.com/v1".into(),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.chat.push(ChatTurn::user("how is gpu 0?"));
        s.chat_sending = true;
        assert!(
            render_str(&mut s).contains("waiting for the agent"),
            "precondition: nothing has arrived yet"
        );

        s.on_chat_delta("GPU 0 is healthy.".to_string());

        let out = render_str(&mut s);
        assert!(
            out.contains("GPU 0 is healthy."),
            "the partial answer is on screen before the reply lands:\n{out}"
        );
        assert!(
            !out.contains("waiting for the agent"),
            "nothing is being waited for once the model is answering:\n{out}"
        );
        assert!(
            out.contains("replying"),
            "the input panel must still say the turn is not over:\n{out}"
        );
    }

    #[test]
    fn sending_input_falls_back_to_generic_spinner_for_remote_endpoint() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = crate::app::ActiveTab::Chat;
        let llm = crate::llm::LlmConfig {
            base_url: "https://gateway.example.com/v1".into(),
            model: "m".into(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        s.set_chat_config(Some(llm), true);
        s.chat_sending = true;
        let out = render_str(&mut s);
        assert!(
            out.contains("waiting for the agent"),
            "generic spinner remains"
        );
    }
}
