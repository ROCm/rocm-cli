// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! User-journey coverage for the `rocm dash` TUI, driven through the public
//! `AppState` API rather than a real terminal: drive real state transitions,
//! then render with ratatui's `TestBackend` and assert on the painted screen.
//! This exercises the journeys a user actually performs (navigate tabs,
//! receive live telemetry, pick a theme, hold a chat exchange) rather than a
//! single static frame, complementing the render-only characterization in
//! `dash_characterization.rs`.
//!
//! The e2e-cucumber suite's `tui_driver.rs` *does* drive a real PTY session —
//! the `dash-NN` scenarios in `tests/e2e-cucumber/features/dash.feature`, as
//! many as that file holds — and this file is the cheaper, non-interactive
//! complement to it, not a substitute for it:
//! real terminal-mode facts (raw mode, alt-screen, signals) are that suite's
//! job, while state-transition journeys are faster to drive and assert here.
//!
//! Note: the key→action reducer (`handle_key`/`apply_action`) is module-private,
//! so its keystroke-level tests live in-module (`src/app/actions.rs`); here we
//! drive the equivalent public state mutations an integration crate can reach.

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use rocm_dash_core::metrics::{GpuMetrics, GpuSystemInfo, Snapshot, SystemMetrics};
use rocm_dash_core::protocol::Event;
use rocm_dash_tui::app::{ActiveTab, AppState, ChatRole, ConnState};
use rocm_dash_tui::llm::LlmConfig;
use rocm_dash_tui::ui;

fn synthetic_snapshot() -> Snapshot {
    Snapshot {
        host: SystemMetrics {
            cpu_overall_pct: 41.0,
            memory_used_mb: 30_000,
            memory_total_mb: 128_000,
            ..Default::default()
        },
        gpus: vec![GpuMetrics {
            device_id: "GPU0".into(),
            vram_used_mb: 50_000,
            vram_total_mb: 192_000,
            gpu_utilization_pct: 66.0,
            temperature_c: 61.0,
            power_w: 410.0,
            power_limit_w: None,
            clock_mhz: Some(2050.0),
        }],
        gpu_system_info: Some(GpuSystemInfo {
            gpu_model: "Instinct MI300X".into(),
            physical_gpu_count: 1,
            logical_gpu_count: 1,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn connected() -> AppState {
    let mut s = AppState::new("test-connect".into(), "default-dark".into());
    s.conn = ConnState::Connected {
        host: "localhost".into(),
        version: "1.0".into(),
    };
    s
}

fn render(state: &mut AppState, cols: u16, rows: u16) -> String {
    let backend = TestBackend::new(cols, rows);
    let mut term = Terminal::new(backend).unwrap();
    term.draw(|f| ui::draw(f, state)).unwrap();
    term.backend()
        .buffer()
        .content()
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect()
}

/// Journey: a user tabs through the whole information architecture; every tab
/// renders its chrome and body without panicking, on real telemetry.
#[test]
fn journey_navigate_all_tabs() {
    let mut s = connected();
    s.apply_event(Event::Snapshot(synthetic_snapshot()));

    for tab in [
        ActiveTab::Home,
        ActiveTab::Rocm,
        ActiveTab::Serving,
        ActiveTab::Observe,
        ActiveTab::Chat,
    ] {
        s.active_tab = tab;
        let out = render(&mut s, 160, 44);
        for label in ["Home", "ROCm", "Serving", "Observe", "Chat"] {
            assert!(
                out.contains(label),
                "tab {tab:?}: tab bar missing {label:?}"
            );
        }
    }
}

/// Journey: live telemetry arrives over the wire and the dashboard reflects it.
/// `apply_event` is the single event→state transition the real loop uses.
#[test]
fn journey_live_telemetry_updates_state() {
    let mut s = connected();
    assert!(s.latest.is_none(), "no telemetry before any event");

    s.apply_event(Event::Snapshot(synthetic_snapshot()));
    let snap = s.latest.as_ref().expect("snapshot applied");
    assert_eq!(snap.gpus.len(), 1);
    assert_eq!(snap.gpus[0].device_id, "GPU0");
    assert!((snap.gpus[0].power_w - 410.0).abs() < f32::EPSILON);

    // The Observe tab paints host/GPU telemetry from that snapshot; assert a
    // value the panel actually shows (node power) rather than scraping for a
    // label that may live on another tab.
    s.active_tab = ActiveTab::Observe;
    let out = render(&mut s, 160, 44);
    assert!(
        out.contains("410.0 W"),
        "Observe tab should reflect telemetry (node power) from the snapshot:\n{out}"
    );
}

/// Journey: a user opens the theme picker and applies a selection — an overlay
/// interaction driven entirely through the public API.
#[test]
fn journey_theme_picker() {
    let mut s = connected();
    let before = s.theme_name.clone();
    s.open_theme_picker();
    // Move the selection down one and apply: the active theme must change to the
    // next theme in the list (the actual state transition, not just "it renders").
    s.theme_picker_move(1);
    let expected = ui::theme::theme_names()[s.theme_picker_sel].to_string();
    assert_ne!(
        expected, before,
        "moving the picker selects a different theme"
    );
    let out_open = render(&mut s, 160, 44);
    assert!(!out_open.is_empty());
    s.apply_theme_pick();
    assert_eq!(
        s.theme_name, expected,
        "applying the pick sets the active theme to the selected one"
    );
    let out_applied = render(&mut s, 160, 44);
    assert!(
        !out_applied.is_empty(),
        "dashboard still renders after theme apply"
    );
}

/// Journey: a user holds a chat exchange — submit a prompt, receive a reply —
/// and the transcript reflects both turns.
#[test]
fn journey_chat_exchange() {
    let mut s = connected();
    s.active_tab = ActiveTab::Chat;

    s.chat_input = "what gpu do i have?".into();
    s.submit_chat();
    assert_eq!(s.chat.len(), 1, "user turn recorded");
    assert!(s.chat_sending, "request marked in flight after submit");
    assert!(s.chat_input.is_empty(), "input cleared on submit");

    s.on_chat_reply("You have an Instinct MI300X.".into());
    assert_eq!(s.chat.len(), 2, "agent turn appended");
    assert!(!s.chat_sending, "in-flight flag cleared on reply");
    // Assert on the transcript state (the reliable signal); the reply only
    // *paints* when an LLM endpoint is configured, which this offline test has
    // not set up. Render to prove the Chat tab still draws without panicking.
    assert_eq!(s.chat[1].content, "You have an Instinct MI300X.");
    let out = render(&mut s, 160, 44);
    assert!(!out.is_empty(), "chat tab renders after a reply turn");
}

/// Journey: a user releases terminal mouse capture to select/copy text, then
/// restores it — the footer must say which state is active, since nothing
/// else in the TUI tells the user why clicks stopped working (ROCMAI-405).
///
/// The toggle is listed in the Esc-menu's global keyboard reference
/// (`help_modal.rs::draw_global_help`), but deliberately **not** in the
/// per-tab `?` overlay (`draw_help`): on the Chat tab (the longest per-tab
/// hint list) at the smallest supported terminal height, that overlay's
/// shared prefix already uses every row the content-sized modal has —
/// `help_modal_fills_every_available_row_when_the_content_cannot_fit` pins
/// that exact row budget, and adding one more hint there pushes `!` off
/// screen (confirmed by re-adding the line and re-running that test, not by
/// inference from a doc comment). The footer is still the only *always
/// visible* documentation of the toggle's current state, which is what this
/// journey checks.
#[test]
fn journey_mouse_capture_toggle_is_reflected_in_the_footer() {
    let mut s = connected();
    assert!(s.mouse_capture_enabled, "mouse capture starts on");

    let on_screen = render(&mut s, 160, 44);
    assert!(
        on_screen.contains("mouse"),
        "footer should hint the mouse-capture key while it's on:\n{on_screen}"
    );
    assert!(
        !on_screen.contains("mouse off"),
        "footer shouldn't claim mouse capture is off while it's on:\n{on_screen}"
    );

    // The toggle itself is driven through `apply_action`/`handle_key`, which
    // are crate-private (tested at the keystroke level in `src/app/actions.rs`);
    // here we drive the public state it mutates, same as every other journey
    // in this file.
    s.mouse_capture_enabled = false;
    let off_screen = render(&mut s, 160, 44);
    assert!(
        off_screen.contains("mouse off"),
        "footer should say mouse capture is off once it's released:\n{off_screen}"
    );
}

/// Journey: the answer is readable while it is still being written.
///
/// This is the acceptance criterion the ticket is actually about, so it is
/// asserted where the user meets it — on the painted screen, BEFORE the reply
/// that finalises the turn arrives. A transcript assertion alone would stay
/// green if the turn were built correctly but never drawn until the end.
#[test]
fn journey_a_reply_is_on_screen_while_it_is_still_arriving() {
    let mut s = connected();
    s.active_tab = ActiveTab::Chat;
    // The transcript only paints for an accepted endpoint; a remote one keeps
    // the in-flight panel on its generic wording rather than a liveness note.
    s.set_chat_config(
        Some(LlmConfig {
            base_url: "https://gateway.example.com/v1".into(),
            model: "m".into(),
            model_named: true,
            api_key: None,
            auth_header: None,
        }),
        true,
    );

    s.chat_input = "what gpu do i have?".into();
    s.submit_chat();
    let waiting = render(&mut s, 160, 44);
    assert!(
        waiting.contains("waiting for the agent"),
        "precondition: the dashboard says it is waiting before anything arrives:\n{waiting}"
    );

    // The model starts answering. Nothing has finalised the turn yet.
    s.on_chat_delta("You have an ".into());
    s.on_chat_delta("Instinct MI300X".into());

    let mid_stream = render(&mut s, 160, 44);
    assert!(
        s.chat_sending,
        "precondition: the request is still in flight, so this frame is mid-stream"
    );
    assert!(
        mid_stream.contains("You have an Instinct MI300X"),
        "the partial answer must be readable before the reply lands:\n{mid_stream}"
    );
    assert!(
        !mid_stream.contains("waiting for the agent"),
        "and the dashboard must stop claiming it is waiting:\n{mid_stream}"
    );

    // The finished reply replaces the streamed text with the annotated whole.
    s.on_chat_reply("You have an Instinct MI300X.\n⚙ via: gpu_status".into());
    assert!(!s.chat_sending, "in-flight flag cleared on reply");
    assert_eq!(s.chat.len(), 2, "the streamed answer stayed one turn");

    let finished = render(&mut s, 160, 44);
    assert!(
        finished.contains("You have an Instinct MI300X."),
        "the finished answer is on screen:\n{finished}"
    );
    assert!(
        finished.contains("via: gpu_status"),
        "and so is the annotation only the finished reply carries:\n{finished}"
    );
}

/// Journey: a chat error is surfaced as a turn, not a panic or silent drop.
#[test]
fn journey_chat_error_is_shown() {
    let mut s = connected();
    s.active_tab = ActiveTab::Chat;
    s.chat_input = "hello".into();
    s.submit_chat();
    s.on_chat_error("backend unreachable".into());
    assert!(!s.chat_sending, "in-flight cleared on error");
    // The error must be SURFACED as an error turn in the transcript, not silently
    // dropped — this is the actual behaviour the journey name claims.
    let last = s.chat.last().expect("an error turn was appended");
    assert_eq!(
        last.role,
        ChatRole::Error,
        "error surfaced as an error turn"
    );
    assert_eq!(last.content, "backend unreachable");
    let out = render(&mut s, 160, 44);
    assert!(
        !out.is_empty(),
        "chat tab still renders after an error turn"
    );
}
