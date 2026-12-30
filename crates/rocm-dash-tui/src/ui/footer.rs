// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The dashboard footer.
//!
//! Each keycap and the label explaining it are laid out as one group, painted
//! whole or not at all — a part-painted label can state the opposite of the
//! truth — and `q`/quit's width is withheld from the budget the other chips
//! compete for, so the one key that leaves the app is never the one an
//! overflow drops.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::Span;
use ratatui::widgets::Paragraph;

use crate::app::{ActiveTab, AppState, ChatConsent, FooterChip, KeyAction, Modal, PaneFocus};
use crate::ui::panel;
use crate::ui::theme::Theme;

/// One footer-legend segment: a key chip (optionally clickable) or plain text.
enum Seg {
    /// A keycap. `Some(action)` => left-clicking it dispatches that action and
    /// the cap is highlighted to signal it is interactive; `None` => a display
    /// keycap (e.g. the `1–4` range) that has no single click target.
    Key(&'static str, Option<KeyAction>),
    /// A plain text separator / label.
    Sep(&'static str),
}

/// Draw the footer legend and return the clickable chip geometry for hit-testing.
pub(super) fn draw_footer(
    f: &mut Frame,
    area: Rect,
    state: &AppState,
    theme: &Theme,
) -> Vec<FooterChip> {
    let is_action_tab = matches!(state.active_tab, ActiveTab::Rocm | ActiveTab::Serving);
    let enter_action = if is_action_tab {
        KeyAction::PaneActivate
    } else {
        KeyAction::OpenDetail
    };
    // "Does a global hotkey reach its normal `handle_key` arm right now, or
    // does something else own the keyboard first?" is answered by
    // `AppState::global_hotkeys_reachable` (the header warning badge gates on it
    // too); its terms are split out here because the footer needs subsets of
    // them separately (`q`'s label and clickability). It mirrors, in order,
    // `event_loop`'s own dispatch: a manager overlay or pending approval owns
    // every key before `handle_key` is ever called (`overlay_or_approval`); a
    // plain `Modal::*` fully returns from its own arm before reaching the
    // global match (`modal_open`); and
    // focused chat text entry absorbs every key except PageUp/PageDown
    // (`chat_typing`, see `handle_key`'s `chat.focused` branch). Any footer
    // chip whose click dispatches a *global* hotkey action must gate on this,
    // or the click can do something the key it displays never could.
    let overlay_or_approval = state.overlay_or_approval();
    let modal_open = state.modal != Modal::None;
    let chat_typing = state.active_tab == ActiveTab::Chat && state.chat_focused;
    let hotkeys_owned_elsewhere = !state.global_hotkeys_reachable();
    // Per-tab navigation hints (`j/k`, `Enter`). Collected separately from the
    // Esc chip they are pushed alongside, so the mouse-capture chip can be
    // spliced in between: see the ordering note where it is pushed.
    let mut nav: Vec<Seg> = Vec::new();
    let mut segs: Vec<Seg> = vec![
        // A real Tab keypress reaches `SwitchTab` only in that same idle
        // state: every modal arm (including `Options`, which remaps Tab to
        // `OptionsTab`) returns before the global match, a manager overlay
        // owns keys entirely, and focused chat text entry consumes Tab as
        // `Nothing` rather than falling through.
        Seg::Key(
            "Tab",
            (!hotkeys_owned_elsewhere).then_some(KeyAction::SwitchTab(state.active_tab.next())),
        ),
        Seg::Sep(" next  "),
        Seg::Key("1–6", None),
        Seg::Sep(" jump  "),
    ];
    // Exactly one Esc chip is shown at all times, and it must match what Esc
    // actually does — the real routing priority (highest first) is: the
    // quit-confirm prompt (issue #145) or a pending chat approval owns every
    // key; then an open manager overlay backs itself out; then a `Modal::*`
    // overlay closes; then a focused/gating Chat tab absorbs Esc; only once
    // none of those apply does Esc fall through to the uniform "menu"
    // fallback (item #35). Mirror that order here so the chip never
    // advertises `menu` while the Esc *key* would actually do something else.
    // A click on the chip itself can no longer disagree with this label for
    // quit-confirm/approval: `resolve_mouse`'s `blocks_body_absolutely()`
    // guard swallows a footer-chip click there before `footer_chip_hit` ever
    // resolves one (issue #145) — this label logic still has to track the
    // manager-overlay case, where a chip click does dispatch.
    if state.blocks_body_absolutely() {
        segs.push(Seg::Key("Esc", None));
        segs.push(Seg::Sep(" cancel  "));
    } else if state
        .logs_view
        .as_ref()
        .is_some_and(crate::ui::logs_view::LogsViewState::info_open)
    {
        segs.push(Seg::Key("Esc", None));
        segs.push(Seg::Sep(" close info  "));
    } else if state.has_open_overlay() && state.active_overlay_at_root() {
        segs.push(Seg::Key("Esc", None));
        segs.push(Seg::Sep(" back out  "));
    } else if state.has_open_overlay()
        && let Some(id) = state.active_job_id()
    {
        let closes = crate::ui::job_console::console_esc_closes(state.jobs.job(id));
        // A manager's job console is showing a job — `closes` mirrors
        // `on_console_key`'s own terminality check (`console_esc_closes`) so
        // the label can't drift from what Esc actually does, matched once
        // here instead of as two separate (and negated) lookups.
        segs.push(Seg::Key("Esc", None));
        if closes && state.console_exit() == crate::ui::job_console::ConsoleExit::Confirmed {
            // Still running under the one owner that asks before leaving (the
            // serve wizard's launch console): Esc opens its detach-confirm
            // modal, so the chip must not say "close" — it would name an
            // immediate effect the key no longer has. Matches that console's
            // own hint ("Esc leave (asks first)").
            segs.push(Seg::Sep(" leave…  "));
        } else if closes {
            // Still running — Esc fully closes the overlay (the job keeps
            // running in the background), matching the console's own footer
            // hint ("Esc close (keeps running)"), not the generic sub-popup
            // "cancel" below.
            segs.push(Seg::Sep(" close  "));
        } else {
            // Finished (or vanished) — `on_console_key` only dismisses the
            // console back to the screen body (the overlay itself stays
            // open); nothing is left to cancel, matching the console's own
            // reworded footer hint ("Enter/Esc dismiss", see
            // `job_console::draw`). This must not fall through to the
            // generic sub-popup "cancel" arm below, which would otherwise
            // contradict that hint.
            segs.push(Seg::Sep(" dismiss  "));
        }
    } else if state.has_open_overlay() {
        // A manager is open but not at its root layer (sub-popup, picker, or
        // approval) — Esc is handled by that layer's own event-loop arm, not
        // by `should_pane_back_out`/`OpenMenu`. `None` keeps the chip
        // non-clickable so it can't dispatch the wrong action.
        segs.push(Seg::Key("Esc", None));
        segs.push(Seg::Sep(" cancel  "));
    } else if state.modal != Modal::None {
        segs.push(Seg::Key("Esc", Some(KeyAction::CloseModal)));
        segs.push(Seg::Sep(" close  "));
    } else if state.active_tab == ActiveTab::Chat
        && state.chat_detect_offer.is_some()
        && state.chat_consent != ChatConsent::Accepted
    {
        segs.push(Seg::Key("Esc", Some(KeyAction::ChatDetectDismiss)));
        segs.push(Seg::Sep(" dismiss  "));
    } else if state.active_tab == ActiveTab::Logs
        && !modal_open
        && state
            .logs_view
            .as_ref()
            .is_some_and(|logs| logs.claims_tab_key(crossterm::event::KeyCode::Esc))
    {
        segs.push(Seg::Key("Esc", None));
        let clear_search = state
            .logs_view
            .as_ref()
            .is_some_and(crate::ui::logs_view::LogsViewState::escape_clears_search);
        let clear_selection = state.logs_view.as_ref().is_some_and(|logs| {
            logs.selection.index.is_some()
                && logs
                    .sources
                    .as_ref()
                    .is_some_and(|sources| !sources.focused)
        });
        segs.push(Seg::Sep(if clear_selection {
            " clear selection  "
        } else if clear_search {
            " clear search  "
        } else {
            " sources  "
        }));
    } else if state.active_tab == ActiveTab::Chat && state.chat_focused {
        segs.push(Seg::Key("Esc", Some(KeyAction::ChatBlur)));
        segs.push(Seg::Sep(" unfocus  "));
    } else {
        // Dispatch `PaneEscape`, not a hardcoded `OpenMenu` — `apply_action`
        // resolves `PaneEscape` against `pane_focus` exactly as a real
        // keypress does (Details → Actions on Rocm/Serving, else the menu),
        // so the chip can't promise "menu" when the key would actually just
        // step the pane back out.
        let steps_out_of_detail = is_action_tab && state.pane_focus == PaneFocus::Detail;
        segs.push(Seg::Key("Esc", Some(KeyAction::PaneEscape)));
        segs.push(Seg::Sep(if steps_out_of_detail {
            " back  "
        } else {
            " menu  "
        }));
        if matches!(
            state.active_tab,
            ActiveTab::Observe | ActiveTab::Rocm | ActiveTab::Serving
        ) {
            nav.push(Seg::Key("j/k", Some(KeyAction::Move(1))));
            nav.push(Seg::Sep(" select  "));
            nav.push(Seg::Key("Enter", Some(enter_action)));
            nav.push(Seg::Sep(if is_action_tab {
                " open  "
            } else {
                " detail  "
            }));
        }
    }
    // ROCMAI-405: release/restore terminal mouse capture. Placed immediately
    // after the Esc chip and *ahead* of every per-tab chip — the navigation
    // hints, Observe's eight guided-action letters, `t`/`?` and the replay
    // keys — because this chip is the only thing in the whole TUI that says
    // whether the mouse is live. When it is released, nothing else explains
    // why clicks and drags stopped working, and the key that restores them is
    // on this chip; a navigation or theme hint the user can rediscover from
    // `?` or the Esc menu is worth less than that. Position is what decides
    // this, because the row drops what overflows: anything placed after the
    // per-tab chips is absent on the tabs that have the most of them, which
    // are also the tabs showing the logs and output this toggle exists to let
    // a user copy. `the_mouse_capture_state_is_fully_visible_on_every_tab_at_the_minimum_supported_width`
    // pins the result.
    //
    // `q`/quit is budgeted out of the row entirely (see `tail` below), so
    // moving this chip forward cannot cost the one chip a user must never be
    // left without.
    //
    // The label reflects `state.mouse_capture_enabled` unconditionally — it
    // is a claim about the terminal's real state, not about whether a click
    // can reach the action right now, so it must stay accurate even while an
    // overlay, approval or focused chat input owns the keyboard (e.g.
    // opening `?` help right after releasing capture must not read back
    // "mouse" as if it were still on). Clickability still gates on
    // `hotkeys_owned_elsewhere` like every other global chip; once capture is
    // actually released, the chip is moot rather than misleading either way,
    // since no mouse event reaches the app at all and only the `m` key can
    // turn it back on.
    segs.push(Seg::Key(
        "m",
        (!hotkeys_owned_elsewhere).then_some(KeyAction::ToggleMouseCapture),
    ));
    segs.push(Seg::Sep(if state.mouse_capture_enabled {
        " mouse  "
    } else {
        " mouse off  "
    }));
    segs.append(&mut nav);
    // Guided-action letter hotkeys — Observe only (telemetry quick-jumps). On
    // ROCm/Serving the Actions list is the single path, so no letter chips.
    //
    // Gated on `overlay_or_approval || modal_open`, not just the former: a
    // real w/e/d/u/i/l/s/b keypress can't reach these `Open*` actions while a
    // manager overlay owns the event loop, a chat approval is pending, *or* a
    // plain `Modal::*` is open (every modal arm in `handle_key` fully returns
    // before this letter-hotkey match, none of them match these letters), but
    // a footer-chip click bypasses all three. Each `Open*` handler starts
    // with `close_overlays()`, which would silently discard whatever overlay,
    // approval, or modal was open — the same class of bug the t/?/q gating
    // below exists to prevent. (`chat_typing` doesn't apply: this whole block
    // is already tab-gated to Observe, and `chat_typing` can only be true on
    // the Chat tab.)
    if state.active_tab == ActiveTab::Observe && !overlay_or_approval && !modal_open {
        segs.push(Seg::Key("w", Some(KeyAction::OpenServeWizard)));
        segs.push(Seg::Sep(" serve  "));
        segs.push(Seg::Key("e", Some(KeyAction::OpenEngineManager)));
        segs.push(Seg::Sep(" engines  "));
        segs.push(Seg::Key("d", Some(KeyAction::OpenExamine)));
        segs.push(Seg::Sep(" examine  "));
        segs.push(Seg::Key("u", Some(KeyAction::OpenUpdate)));
        segs.push(Seg::Sep(" update  "));
        segs.push(Seg::Key("i", Some(KeyAction::OpenInstall)));
        segs.push(Seg::Sep(" install  "));
        segs.push(Seg::Key("l", Some(KeyAction::OpenLogs)));
        segs.push(Seg::Sep(" logs  "));
        segs.push(Seg::Key("s", Some(KeyAction::OpenServices)));
        segs.push(Seg::Sep(" services  "));
        segs.push(Seg::Key("b", Some(KeyAction::OpenBenchRun)));
        segs.push(Seg::Sep(" bench  "));
    }
    // Same reachability argument as the Tab chip above: a real Space/+/-
    // keypress only reaches `ReplayTogglePause`/`ReplaySpeedUp` when nothing
    // else — overlay, approval, modal, or focused chat text entry — owns the
    // key first.
    if state.replay.is_some() && !hotkeys_owned_elsewhere {
        segs.push(Seg::Key("Space", Some(KeyAction::ReplayTogglePause)));
        segs.push(Seg::Sep(" pause  "));
        segs.push(Seg::Key("+/-", Some(KeyAction::ReplaySpeedUp)));
        segs.push(Seg::Sep(" speed  "));
    }
    // While a manager overlay is open it owns every key (the event loop routes
    // each keypress to its `on_key`, never falling through to `apply_action`),
    // so a real `t`/`?`/`q` press can't reach
    // `OpenThemePicker`/`ToggleHelp`/`KeyAction::Quit` there — it cancels the
    // approval, closes the job console, or backs the manager out instead, but
    // it never opens the theme picker, toggles help, or tears down the app the
    // way those actions do. The same is true while an approval is pending:
    // `has_open_overlay()` deliberately excludes `approval` (it's a separate
    // gating layer), so `approval_pending()` has to be checked here too, or
    // these chips would stay clickable and let a mouse click silently discard
    // a pending approval that a real keypress never could.
    //
    // `t`/`?` additionally need `state.modal` itself checked: `OpenThemePicker`/
    // `ToggleHelp` both call `close_overlays()` then unconditionally overwrite
    // `state.modal`, silently replacing whatever plain `Modal::*` is already
    // open (Detail/Menu/Palette/Options/GlobalHelp) — but `handle_key` routes
    // `t`/`?` differently (or not at all) inside every one of those modals'
    // own arms, so a real keypress never reaches those actions there either.
    // And both need `chat_typing` checked: focused chat text entry consumes
    // any `Char` key (including `t`/`?`) as ordinary input, never as a global
    // hotkey — `hotkeys_owned_elsewhere` covers all three conditions.
    // `q`'s label ("close" vs "quit") only depends on `overlay_or_approval` —
    // that's the one condition under which a real `q` still does something
    // (the overlay's own `on_key` backs it out), so `chat_typing` alone must
    // not relabel it "close" with no overlay to close. But `q`'s
    // *clickability* also has to account for `chat_typing`: while typing, a
    // real `q` types the letter rather than reaching `Quit`, so the chip must
    // go non-clickable there too even though it keeps the "quit" label.
    // `modal_open` doesn't affect `q` either way: every modal arm already
    // maps a real `q` to `Quit` (see `handle_key`).
    // `?`/help before `t`/theme: when the row cannot hold both, the key that
    // documents every other key is the one to keep.
    //
    // Both of them still compete for the body budget, so this is an ordering
    // rule and NOT a guarantee that `?` survives. Measured at the minimum
    // supported width (80 columns), and pinned by
    // `which_help_and_theme_chips_survive_at_the_minimum_supported_width`:
    // Home/Chat keep `?  help` in both capture states and `t  theme` only
    // while capture is on; Observe, Rocm and Serving show neither, because
    // their per-tab chips come first. `?` is not given `q`'s reserved budget
    // on purpose — see that test's doc for what reserving it was measured to
    // cost.
    if hotkeys_owned_elsewhere {
        segs.push(Seg::Key("?", None));
        segs.push(Seg::Sep(" help  "));
        segs.push(Seg::Key("t", None));
        segs.push(Seg::Sep(" theme  "));
    } else {
        segs.push(Seg::Key("?", Some(KeyAction::ToggleHelp)));
        segs.push(Seg::Sep(" help  "));
        segs.push(Seg::Key("t", Some(KeyAction::OpenThemePicker)));
        segs.push(Seg::Sep(" theme  "));
    }
    // `q` is drawn last but budgeted FIRST: its width is withheld from the row
    // the chips above compete for, so the one chip a user must never be left
    // without cannot be the one an overflow drops. Before this it was merely
    // *late* in the list, which is not the same thing — on Rocm/Serving it
    // disappeared below 93 columns.
    let mut tail: Vec<Seg> = Vec::new();
    if overlay_or_approval {
        tail.push(Seg::Key("q", None));
        // Trailing double space matches every other chip boundary in this
        // function (e.g. " help  ", " theme  ").
        tail.push(Seg::Sep(" close  "));
    } else {
        tail.push(Seg::Key("q", (!chat_typing).then_some(KeyAction::Quit)));
        tail.push(Seg::Sep(" quit  "));
    }

    // Lay out left-to-right, rendering each segment in its own cell span so the
    // recorded chip geometry matches the painted columns exactly.
    //
    // A keycap and the label that explains it are ONE group, painted whole or
    // not at all. A part-painted label is not merely untidy: it can state the
    // opposite of the truth. `m` + ` mouse off  ` clipped to `m  mouse` is the
    // *on* label, so a released-capture session would read as captured
    // (ROCMAI-405). Groups are tried in order and the first that does not fit
    // ends the row, so a later narrow group never jumps ahead of an earlier
    // wide one. A chip is recorded for hit-testing only once it is painted
    // whole, so `resolve_mouse` is never handed a target off the right edge.
    let mut cx = area.x;
    let row = area.y;
    let max_x = area.x.saturating_add(area.width);
    let mut chips: Vec<FooterChip> = Vec::new();
    // Keycap surface tracks the theme's luminance (a small nudge off the bg)
    // rather than surface_2 (= br_black), which collides with text on light
    // themes. Clickable caps add UNDERLINE as a non-color affordance so
    // interactivity does not rely on hue alone.
    let cap_bg = panel::blend(theme.bg, theme.fg, 0.12);
    let body_limit = max_x.saturating_sub(group_width(&tail)).max(area.x);
    let body_groups = segs.len().div_ceil(2);
    let mut body_overflowed = false;
    for (index, group) in segs.chunks(2).chain(tail.chunks(2)).enumerate() {
        let is_tail = index >= body_groups;
        if body_overflowed && !is_tail {
            continue;
        }
        let limit = if is_tail { max_x } else { body_limit };
        if cx.saturating_add(group_width(group)) > limit {
            if is_tail {
                break;
            }
            body_overflowed = true;
            continue;
        }
        for seg in group {
            let (text, key, action): (&str, bool, Option<KeyAction>) = match seg {
                Seg::Key(cap, act) => (cap, true, *act),
                Seg::Sep(sep) => (sep, false, None),
            };
            let body = if key {
                format!(" {text} ")
            } else {
                text.to_string()
            };
            let width = body.chars().count() as u16;
            let style = match (key, action.is_some()) {
                // Clickable keycap: accent + bold + underline (color-independent cue).
                (true, true) => Style::default()
                    .bg(cap_bg)
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                // Display-only keycap (e.g. 1–4): same surface, muted, no underline.
                (true, false) => Style::default().bg(cap_bg).fg(theme.muted),
                // Separator / label.
                _ => Style::default().fg(theme.muted),
            };
            f.render_widget(
                Paragraph::new(Span::styled(body, style)),
                Rect::new(cx, row, width, 1),
            );
            if let Some(act) = action {
                chips.push(FooterChip {
                    x0: cx,
                    x1: cx + width,
                    y: row,
                    action: act,
                });
            }
            cx = cx.saturating_add(width);
        }
    }
    chips
}

/// Painted width, in cells, of a run of segments — a keycap costs its label
/// plus the one-cell pad on each side that [`draw_footer`] renders it with.
fn group_width(segs: &[Seg]) -> u16 {
    segs.iter()
        .map(|seg| match seg {
            Seg::Key(cap, _) => cap.chars().count() as u16 + 2,
            Seg::Sep(sep) => sep.chars().count() as u16,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::app::{ActiveTab, ChatConsent, KeyAction, Modal, PaneFocus};

    #[test]
    fn footer_shows_esc_menu_chip_when_no_overlay_open() {
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let state = AppState::new("t".into(), "default-dark".into());
        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        // The chip dispatches `PaneEscape`, matching what a real Esc keypress
        // resolves to via `handle_key`'s catch-all — not a hardcoded
        // `OpenMenu` that would diverge from `apply_action`'s `pane_focus`
        // handling on Rocm/Serving.
        let _ = chips
            .iter()
            .find(|c| c.action == KeyAction::PaneEscape)
            .expect("a fallback Esc chip stepping the pane back out must always be present");
    }

    /// The rendered footer row for `state` at `width`, as one string.
    fn footer_row_wide(state: &AppState, width: u16) -> String {
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(width, 1);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            draw_footer(f, f.area(), state, &theme);
        })
        .unwrap();
        (0..width)
            .map(|x| term.backend().buffer().cell((x, 0)).unwrap().symbol())
            .collect()
    }

    /// The rendered row of the footer for `state`, as one string.
    fn footer_row(state: &AppState) -> String {
        footer_row_wide(state, 90)
    }

    /// The narrowest terminal `rocm dash` is laid out for: the e2e dashboard
    /// lane pins an 80x24 PTY, and `help_modal`'s own
    /// `help_modal_shows_every_hint_at_the_minimum_supported_geometry` sizes
    /// the help card against the body rect of exactly that. The footer owes
    /// the same width the same guarantees.
    const MIN_SUPPORTED_COLS: u16 = 80;

    const EVERY_TAB: [ActiveTab; crate::ui::tabs::TAB_LABELS.len()] = [
        ActiveTab::Home,
        ActiveTab::Chat,
        ActiveTab::Logs,
        ActiveTab::Observe,
        ActiveTab::Rocm,
        ActiveTab::Serving,
    ];

    /// The rendered footer row for `tab` at `width`, in the given capture state.
    fn footer_row_at(tab: ActiveTab, width: u16, mouse_capture_enabled: bool) -> String {
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.active_tab = tab;
        state.mouse_capture_enabled = mouse_capture_enabled;
        footer_row_wide(&state, width)
    }

    /// Invariant: at the narrowest supported terminal, every tab shows the
    /// mouse-capture state in full, in both states.
    ///
    /// The footer is the only always-visible place in the TUI that says
    /// whether the mouse is live, so a tab where this chip does not fit is a
    /// tab where a released-capture session has nothing explaining why
    /// clicking stopped working. The chip therefore sits ahead of the per-tab
    /// navigation, guided-action, `?`/`t` and replay chips, all of which name
    /// keys a user can rediscover from the `?` card or the Esc menu.
    #[test]
    fn the_mouse_capture_state_is_fully_visible_on_every_tab_at_the_minimum_supported_width() {
        for tab in EVERY_TAB {
            let on = footer_row_at(tab, MIN_SUPPORTED_COLS, true);
            assert!(
                on.contains(" mouse  "),
                "tab={tab:?} must show the mouse chip at {MIN_SUPPORTED_COLS} cols: {on:?}"
            );
            assert!(
                !on.contains("mouse off"),
                "tab={tab:?} must not claim capture is off while it is on: {on:?}"
            );

            let off = footer_row_at(tab, MIN_SUPPORTED_COLS, false);
            assert!(
                off.contains(" mouse off  "),
                "tab={tab:?} must show the whole released label at \
                 {MIN_SUPPORTED_COLS} cols: {off:?}"
            );
        }
    }

    /// Invariant: the released label is never painted in part. A keycap and
    /// the label explaining it are laid out as one group, drawn whole or not
    /// at all, so there is no width at which `mouse off` degrades into
    /// `mouse` — which is the *on* label, and so would state the exact
    /// opposite of the truth.
    ///
    /// Swept over every width from unusably narrow to very wide, so a layout
    /// change that reintroduces clipping anywhere fails here rather than only
    /// at whichever width someone happened to pick.
    #[test]
    fn a_released_capture_label_is_dropped_whole_rather_than_clipped_into_the_on_label() {
        for tab in EVERY_TAB {
            for width in 20u16..=220 {
                let row = footer_row_at(tab, width, false);
                assert!(
                    !row.contains("mouse") || row.contains("mouse off"),
                    "tab={tab:?} at {width} cols painted a clipped mouse label, which \
                     reads as capture still on: {row:?}"
                );
            }
        }
    }

    /// Invariant: no chip is recorded for hit-testing outside the row it was
    /// drawn in. `resolve_mouse` resolves a click against these rectangles, so
    /// a chip whose columns run past the right edge is a target the user can
    /// never reach — and, worse, one whose visible neighbour's columns it may
    /// overlap. Recording follows painting: a chip is recorded only once the
    /// whole group fits.
    #[test]
    fn no_footer_chip_is_recorded_outside_the_row_it_was_drawn_in() {
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        for tab in EVERY_TAB {
            for width in 20u16..=220 {
                for mouse_capture_enabled in [true, false] {
                    let mut state = AppState::new("t".into(), "default-dark".into());
                    state.active_tab = tab;
                    state.mouse_capture_enabled = mouse_capture_enabled;
                    let mut term = Terminal::new(TestBackend::new(width, 1)).unwrap();
                    let mut chips = Vec::new();
                    term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
                        .unwrap();
                    for chip in &chips {
                        assert!(
                            chip.x1 <= width,
                            "tab={tab:?} at {width} cols recorded {:?} spanning \
                             {}..{}, past the right edge",
                            chip.action,
                            chip.x0,
                            chip.x1
                        );
                    }
                }
            }
        }
    }

    /// Invariant: exactly which of `?  help` and `t  theme` each tab shows at
    /// the minimum supported width, in both capture states.
    ///
    /// The row drops whole groups that do not fit and `?`/`t` sit behind the
    /// per-tab chips, so what survives at 80 columns differs per tab — the
    /// three list-driven tabs show neither. Nothing pinned that before, so the
    /// PR text claiming `?  help` survived on Rocm/Serving at 80 went
    /// unchallenged by any test.
    ///
    /// The table is a set of literals read off a real render at exactly 80
    /// columns, deliberately **not** computed from the layout: a table derived
    /// from `draw_footer` would agree with it for every budget, including a
    /// wrong one.
    ///
    /// `?` is deliberately NOT budgeted out of the row the way `q` is.
    /// Measured by moving the `?`/help group into that reserved tail: it buys
    /// `?  help` on Observe, Rocm and Serving at 80 columns and costs
    /// `j/k  select` on all three — the only on-screen hint for moving the
    /// selection in the list those tabs are built around, and one of the keys
    /// `?` itself documents. `q` earns its reservation because nothing else on
    /// screen leaves the app; `?` does not, because the Esc menu opens help too.
    #[test]
    fn which_help_and_theme_chips_survive_at_the_minimum_supported_width() {
        assert_eq!(
            MIN_SUPPORTED_COLS, 80,
            "the table below was read off a render at exactly 80 columns; \
             re-measure it before moving the minimum supported width"
        );
        // (tab, capture on, shows `?  help`, shows `t  theme`)
        let expected = [
            (ActiveTab::Home, true, true, true),
            (ActiveTab::Home, false, true, false),
            (ActiveTab::Chat, true, true, true),
            (ActiveTab::Chat, false, true, false),
            (ActiveTab::Observe, true, false, false),
            (ActiveTab::Observe, false, false, false),
            (ActiveTab::Rocm, true, false, false),
            (ActiveTab::Rocm, false, false, false),
            (ActiveTab::Serving, true, false, false),
            (ActiveTab::Serving, false, false, false),
        ];
        for (tab, capture_on, shows_help, shows_theme) in expected {
            let row = footer_row_at(tab, MIN_SUPPORTED_COLS, capture_on);
            assert_eq!(
                row.contains("?  help"),
                shows_help,
                "tab={tab:?} capture_on={capture_on}: `?  help` presence at \
                 {MIN_SUPPORTED_COLS} cols must be {shows_help}: {row:?}"
            );
            assert_eq!(
                row.contains("t  theme"),
                shows_theme,
                "tab={tab:?} capture_on={capture_on}: `t  theme` presence at \
                 {MIN_SUPPORTED_COLS} cols must be {shows_theme}: {row:?}"
            );
        }
    }

    /// Invariant: `q`/quit and the whole mouse-capture chip are present across
    /// the width ranges this change claims them at — not only at the single
    /// width the per-tab checks render.
    ///
    /// The clipping sweep above only proves nothing is painted in part and
    /// nothing is recorded past the edge; a layout change that dropped `quit`
    /// or the mouse chip *entirely* at 100 or 150 columns would satisfy it.
    ///
    /// The bounds are the claimed ones written as literals. `q` is measured
    /// present from 10 columns, so 48 is comfortably inside the guarantee
    /// rather than on its edge; the mouse chip is measured from 57 (captured) /
    /// 61 (released), and 80 is the narrowest terminal the dashboard is laid
    /// out for.
    #[test]
    fn quit_and_the_mouse_chip_are_present_at_every_width_they_are_claimed_at() {
        for tab in EVERY_TAB {
            for capture_on in [true, false] {
                for width in 48u16..=220 {
                    let row = footer_row_at(tab, width, capture_on);
                    assert!(
                        row.contains("quit"),
                        "tab={tab:?} capture_on={capture_on} at {width} cols \
                         dropped the quit chip: {row:?}"
                    );
                    if width < MIN_SUPPORTED_COLS {
                        continue;
                    }
                    let label = if capture_on {
                        " mouse  "
                    } else {
                        " mouse off  "
                    };
                    assert!(
                        row.contains(label),
                        "tab={tab:?} capture_on={capture_on} at {width} cols \
                         dropped {label:?}: {row:?}"
                    );
                }
            }
        }
    }

    /// Invariant: `q` is never the chip an overflowing row drops. Its width is
    /// withheld from the budget the chips before it compete for, so nothing
    /// placed ahead of it — the mouse-capture chip included — can displace it.
    /// Checked on every tab at the minimum supported width, in both capture
    /// states, and against the `close`-labelled variant an open overlay gives it.
    #[test]
    fn the_quit_chip_survives_on_every_tab_at_the_minimum_supported_width() {
        use crate::ui::services_manager::ServicesManagerState;

        for tab in EVERY_TAB {
            for mouse_capture_enabled in [true, false] {
                let row = footer_row_at(tab, MIN_SUPPORTED_COLS, mouse_capture_enabled);
                assert!(
                    row.contains("quit"),
                    "quit text missing at {MIN_SUPPORTED_COLS} cols, tab={tab:?}, \
                     mouse_capture_enabled={mouse_capture_enabled}: {row:?}"
                );

                let mut state = AppState::new("t".into(), "default-dark".into());
                state.active_tab = tab;
                state.mouse_capture_enabled = mouse_capture_enabled;
                state.services = Some(ServicesManagerState::default());
                let overlay_row = footer_row_wide(&state, MIN_SUPPORTED_COLS);
                assert!(
                    overlay_row.contains("close"),
                    "the q chip must survive with an overlay open too, tab={tab:?}, \
                     mouse_capture_enabled={mouse_capture_enabled}: {overlay_row:?}"
                );
            }
        }
    }

    /// ROCMAI-405 regression: the mouse-capture label is a claim about the
    /// terminal's real state and must stay accurate even while something
    /// else owns the keyboard (an open overlay, a pending approval, or
    /// focused chat text entry) — only the chip's *clickability* may gate on
    /// that. A version that read the label from `hotkeys_owned_elsewhere`
    /// instead of `state.mouse_capture_enabled` always said "mouse" (the "on"
    /// label) whenever anything else owned the keyboard, even with capture
    /// released — so opening `?` help right after pressing `m` silently told
    /// the user capture was still on.
    #[test]
    fn mouse_label_reflects_real_state_even_while_something_else_owns_the_keyboard() {
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.mouse_capture_enabled = false;
        state.modal = Modal::Help;
        assert!(
            !state.global_hotkeys_reachable(),
            "test setup: a plain modal must own the keyboard here"
        );
        let row = footer_row(&state);
        assert!(
            row.contains("mouse off"),
            "footer must still say mouse capture is off while a modal owns \
             the keyboard: {row:?}"
        );
        assert!(
            !row.contains(" mouse  "),
            "footer must not fall back to the \"on\" label just because \
             nothing can click it right now: {row:?}"
        );
    }

    /// The e2e dashboard steps wait for the literal `Esc  menu` (two spaces) to
    /// know the frame is drawn through the footer with no overlay open, and rely
    /// on the chip reading `close` instead when the main menu is open. This pins
    /// that rendering, so a change to the chip's spacing or wording fails here
    /// and not as a 30 s timeout in the `dash-` scenarios
    /// (`services_manager_closed` in `tests/e2e-cucumber/tests/e2e/dash_steps.rs`).
    #[test]
    fn footer_esc_chip_renders_the_text_the_e2e_dashboard_steps_wait_for() {
        let state = AppState::new("t".into(), "default-dark".into());
        let idle = footer_row(&state);
        assert!(
            idle.contains("Esc  menu"),
            "an idle dashboard's footer must read `Esc  menu`: {idle:?}"
        );

        let mut menu_open = AppState::new("t".into(), "default-dark".into());
        menu_open.modal = Modal::Menu;
        let open = footer_row(&menu_open);
        assert!(
            open.contains("Esc  close") && !open.contains("Esc  menu"),
            "with the main menu open the Esc chip must read `close`, not `menu`: {open:?}"
        );
    }

    #[test]
    fn footer_esc_chip_dispatches_pane_escape_when_detail_focused() {
        // Regression: on Rocm/Serving with `pane_focus == Detail`, the real
        // Esc key steps Details → Actions first (`PaneEscape` in
        // `apply_action`); it does not open the menu. The chip must dispatch
        // the same `PaneEscape` action (not `OpenMenu`) so a click matches
        // the keypress, and its label must say so.
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.active_tab = ActiveTab::Rocm;
        state.pane_focus = PaneFocus::Detail;

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        assert!(
            chips.iter().any(|c| c.action == KeyAction::PaneEscape),
            "Esc chip must dispatch PaneEscape, matching the real key, while Detail is focused"
        );
        assert!(
            !chips.iter().any(|c| c.action == KeyAction::OpenMenu),
            "no chip may claim OpenMenu while Esc would actually step Detail back to Actions"
        );
        let row: String = (0..90)
            .map(|x| term.backend().buffer().cell((x, 0)).unwrap().symbol())
            .collect();
        assert!(
            row.contains("back"),
            "chip label should say the Esc key steps back out of Detail: {row:?}"
        );
    }

    #[test]
    fn footer_esc_chip_is_not_clickable_menu_when_overlay_has_a_sub_popup_open() {
        // Regression: with a manager open but not at its root layer (here, a
        // folder browser sub-popup), `has_open_overlay()` is true but
        // `active_overlay_at_root()` is false. The chip must not fall through
        // to the generic `OpenMenu` arm — that key is actually consumed by the
        // manager's own event-loop arm, which cancels the sub-layer, not the
        // menu. Any chip shown here must be non-clickable (`action == None`)
        // and labeled "cancel" (this sub-popup has no "close means job keeps
        // running" nuance, unlike a job console — see the "close" test below).
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.serve_wizard = Some(crate::ui::serve_wizard::ServeWizardState {
            browser: Some(crate::ui::folder_browser::FolderBrowser::new(
                "t",
                std::env::temp_dir(),
            )),
            ..Default::default()
        });
        assert!(state.has_open_overlay());
        assert!(!state.active_overlay_at_root());

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        for chip in &chips {
            assert_ne!(
                chip.action,
                KeyAction::OpenMenu,
                "no chip may dispatch OpenMenu while a sub-popup owns Esc"
            );
        }
        let row: String = (0..90)
            .map(|x| term.backend().buffer().cell((x, 0)).unwrap().symbol())
            .collect();
        assert!(
            row.contains("Esc  cancel"),
            "sub-popup Esc chip should say cancel: {row:?}"
        );
        // Note: "close" legitimately appears elsewhere in this row (the `q`
        // chip always says "close" while any overlay is open, root or not —
        // see `footer_q_t_help_chips_are_not_clickable_when_a_manager_overlay_is_open`),
        // so the Esc chip's own label must be checked specifically rather
        // than scanning the whole row for the substring.
        assert!(
            !row.contains("Esc  close"),
            "sub-popup Esc chip should not say close: {row:?}"
        );
    }

    #[test]
    fn footer_esc_chip_is_noninteractive_while_quit_confirm_is_pending() {
        // Issue #145 regression: the Esc-chip label chain checked
        // `approval_pending()` but not `quit_confirm_pending()`, so with
        // nothing else open it fell to the generic `PaneEscape` arm — making
        // the chip genuinely clickable (and mislabeled "menu") while the
        // quit-confirm prompt was still open on top of it.
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.open_quit_confirm();
        assert!(!state.has_open_overlay());
        assert_eq!(state.modal, Modal::None);

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        for chip in &chips {
            assert_ne!(
                chip.action,
                KeyAction::PaneEscape,
                "no chip may dispatch PaneEscape while quit-confirm owns Esc"
            );
        }
        let row: String = (0..90)
            .map(|x| term.backend().buffer().cell((x, 0)).unwrap().symbol())
            .collect();
        assert!(
            row.contains("Esc  cancel"),
            "quit-confirm Esc chip should say cancel: {row:?}"
        );
        assert!(
            !row.contains("Esc  menu"),
            "quit-confirm Esc chip must not advertise menu: {row:?}"
        );
    }

    #[test]
    fn footer_esc_chip_labels_close_when_job_console_is_open() {
        // A manager's job console is showing a still-running job — Esc fully
        // closes the overlay there (matching the console's own "Esc close
        // (keeps running)" footer hint), so the dashboard footer chip must say
        // "close", not the generic sub-popup "cancel".
        //
        // Uses the update manager, not the serve wizard: the serve wizard is
        // the one `ConsoleExit::Confirmed` owner and gets its own test below.
        use rocm_dash_core::state::StateEvent;

        let mut state = AppState::new("t".into(), "default-dark".into());
        state.jobs.apply(StateEvent::StartJob {
            id: "job".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        state.update_manager = Some(crate::ui::update_manager::UpdateManagerState {
            active_job: Some("job".into()),
            ..Default::default()
        });
        assert!(state.has_open_overlay());
        assert!(!state.active_overlay_at_root());
        assert!(state.active_job_id().is_some());

        let row = footer_row(&state);
        // The `q` chip always says "close" while any overlay is open, root or
        // not, so an unscoped substring check here would pass even if the Esc
        // chip's own label were wrong — check the Esc chip specifically.
        assert!(
            row.contains("Esc  close"),
            "job console Esc chip should say close: {row:?}"
        );
        assert!(
            !row.contains("Esc  cancel"),
            "job console Esc chip should not say cancel: {row:?}"
        );
    }

    #[test]
    fn footer_esc_chip_does_not_say_close_for_the_serve_wizards_running_console() {
        // The serve wizard turns Esc on a still-running launch into its
        // detach-confirm modal, so "close" would name an effect the key no
        // longer has. The chip must track `AppState::console_exit`, which is
        // the same source the console's own hint reads.
        use rocm_dash_core::state::StateEvent;

        let mut state = AppState::new("t".into(), "default-dark".into());
        state.jobs.apply(StateEvent::StartJob {
            id: "job".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        state.serve_wizard = Some(crate::ui::serve_wizard::ServeWizardState {
            active_job: Some("job".into()),
            ..Default::default()
        });
        assert_eq!(
            state.console_exit(),
            crate::ui::job_console::ConsoleExit::Confirmed
        );

        let row = footer_row(&state);
        assert!(
            row.contains("Esc  leave…"),
            "serve-wizard running console Esc chip should advertise the \
             confirmation: {row:?}"
        );
        assert!(
            !row.contains("Esc  close"),
            "the chip must not promise an immediate close: {row:?}"
        );

        // Once the launch is finished the wizard closes immediately again, so
        // the generic labels come back.
        state.jobs.apply(StateEvent::JobDone {
            id: "job".into(),
            code: 0,
        });
        assert_eq!(
            state.console_exit(),
            crate::ui::job_console::ConsoleExit::Immediate
        );
        let done = footer_row(&state);
        assert!(
            done.contains("Esc  dismiss") && !done.contains("Esc  leave…"),
            "a finished launch is dismissed, not confirmed: {done:?}"
        );
    }

    #[test]
    fn footer_esc_chip_labels_dismiss_when_job_console_shows_a_finished_job() {
        // Once the job console's job has finished, Esc only dismisses the
        // console back to the screen body (the overlay itself stays open) —
        // `on_console_key` never returns `Closed` for a terminal job. The
        // footer chip must not claim "close" here, and must not fall through
        // to the generic sub-popup "cancel" label either — that would
        // contradict the console's own reworded footer hint ("Enter/Esc
        // dismiss", see `job_console::draw`). It gets a dedicated "dismiss"
        // label instead.
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        use rocm_dash_core::state::StateEvent;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.jobs.apply(StateEvent::StartJob {
            id: "job".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        state.jobs.apply(StateEvent::JobDone {
            id: "job".into(),
            code: 0,
        });
        state.serve_wizard = Some(crate::ui::serve_wizard::ServeWizardState {
            active_job: Some("job".into()),
            ..Default::default()
        });
        assert!(state.has_open_overlay());
        assert!(!state.active_overlay_at_root());
        assert!(state.active_job_id().is_some());

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            let _ = draw_footer(f, f.area(), &state, &theme);
        })
        .unwrap();

        let row: String = (0..90)
            .map(|x| term.backend().buffer().cell((x, 0)).unwrap().symbol())
            .collect();
        assert!(
            row.contains("Esc  dismiss"),
            "finished-job console Esc chip should say dismiss: {row:?}"
        );
        // Note: "close" legitimately appears elsewhere in this row (the `q`
        // chip always says "close" while any overlay is open — see
        // `footer_q_t_help_chips_are_not_clickable_when_a_manager_overlay_is_open`),
        // so the Esc chip's own label must be checked specifically rather
        // than scanning the whole row for the substring.
        assert!(
            !row.contains("Esc  close"),
            "finished-job console Esc chip should not say close: {row:?}"
        );
        assert!(
            !row.contains("Esc  cancel"),
            "finished-job console Esc chip should not say cancel: {row:?}"
        );
    }

    #[test]
    fn footer_q_t_help_chips_are_not_clickable_when_a_manager_overlay_is_open() {
        // Regression: while any manager overlay is open it owns every key
        // (the event loop routes each keypress to the manager's own `on_key`,
        // never falling through to `apply_action`), so a real `q`/`t`/`?`
        // press can never reach `KeyAction::Quit`/`OpenThemePicker`/
        // `ToggleHelp` there — it only cancels/closes the overlay. A click on
        // any of these footer chips must not diverge from that: it must not
        // tear down the app (killing a still-running job via `kill_on_drop`)
        // or swap the theme / pop the help overlay on top of the manager when
        // the key itself never would.
        use crate::ui::services_manager::ServicesManagerState;
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.services = Some(ServicesManagerState::default());
        assert!(state.has_open_overlay());

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        for chip in &chips {
            assert_ne!(
                chip.action,
                KeyAction::Quit,
                "no chip may dispatch Quit while a manager overlay owns `q`"
            );
            assert_ne!(
                chip.action,
                KeyAction::OpenThemePicker,
                "no chip may dispatch OpenThemePicker while a manager overlay owns `t`"
            );
            assert_ne!(
                chip.action,
                KeyAction::ToggleHelp,
                "no chip may dispatch ToggleHelp while a manager overlay owns `?`"
            );
            assert_ne!(
                chip.action,
                KeyAction::ToggleMouseCapture,
                "no chip may dispatch ToggleMouseCapture while a manager overlay owns `m`"
            );
        }
        let row: String = (0..90)
            .map(|x| term.backend().buffer().cell((x, 0)).unwrap().symbol())
            .collect();
        assert!(
            row.contains("close"),
            "q chip should say close while an overlay is open: {row:?}"
        );
        assert!(
            !row.contains("quit"),
            "q chip should not say quit while an overlay is open: {row:?}"
        );
    }

    #[test]
    fn footer_q_t_help_chips_are_not_clickable_when_an_approval_is_pending() {
        // Regression: `has_open_overlay()` deliberately excludes `approval`
        // (it's a separate gating layer with its own routing — see its doc
        // comment), so a pending approval alone must still gate these chips.
        // Keyboard input has a dedicated `state.approval.is_some()` arm ahead
        // of general key dispatch that routes every key to `approval_key`;
        // a footer-chip click bypasses that dispatch entirely and would
        // otherwise silently discard the pending approval (or, for `q`, tear
        // the app down without ever recording a verdict).
        use crate::app::PendingApproval;
        use crate::ui::approval::{ApprovalChoice, ApprovalRequest};
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.approval = Some(PendingApproval {
            req: ApprovalRequest::new("run it", vec!["echo hi".into()]),
            choice: ApprovalChoice::default(),
            name: "tool".into(),
            arguments: serde_json::Value::Null,
        });
        assert!(!state.has_open_overlay());

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        for chip in &chips {
            assert_ne!(
                chip.action,
                KeyAction::Quit,
                "no chip may dispatch Quit while an approval is pending"
            );
            assert_ne!(
                chip.action,
                KeyAction::OpenThemePicker,
                "no chip may dispatch OpenThemePicker while an approval is pending"
            );
            assert_ne!(
                chip.action,
                KeyAction::ToggleHelp,
                "no chip may dispatch ToggleHelp while an approval is pending"
            );
            assert_ne!(
                chip.action,
                KeyAction::ToggleMouseCapture,
                "no chip may dispatch ToggleMouseCapture while an approval is pending"
            );
        }
    }

    #[test]
    fn observe_guided_action_chips_are_hidden_while_an_overlay_or_approval_owns_input() {
        // Regression: the w/e/d/u/i/l/s/b Observe-tab hotkey chips are the one
        // footer group that used to be pushed unconditionally, unlike every
        // other chip this file gates. A real w/e/d/u/i/l/s/b keypress can
        // never reach an `Open*` action while a manager overlay or a pending
        // approval owns the event loop (same reachability argument as the
        // q/t/? chips above) — but every `Open*` handler starts with
        // `close_overlays()`, which would silently discard whatever was open
        // (including an approval, with no verdict ever recorded) if a click
        // on one of these chips reached it anyway.
        use crate::app::PendingApproval;
        use crate::ui::approval::{ApprovalChoice, ApprovalRequest};
        use crate::ui::services_manager::ServicesManagerState;
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let open_actions = [
            KeyAction::OpenServeWizard,
            KeyAction::OpenEngineManager,
            KeyAction::OpenExamine,
            KeyAction::OpenUpdate,
            KeyAction::OpenInstall,
            KeyAction::OpenLogs,
            KeyAction::OpenServices,
            KeyAction::OpenBenchRun,
        ];
        let assert_no_open_chip = |state: &AppState, why: &str| {
            let backend = TestBackend::new(160, 1);
            let mut term = Terminal::new(backend).unwrap();
            let mut chips = Vec::new();
            term.draw(|f| chips = draw_footer(f, f.area(), state, &theme))
                .unwrap();
            for chip in &chips {
                assert!(
                    !open_actions.contains(&chip.action),
                    "no chip may dispatch {:?} {why}",
                    chip.action
                );
            }
        };

        let mut overlay_state = AppState::new("t".into(), "default-dark".into());
        overlay_state.active_tab = ActiveTab::Observe;
        overlay_state.services = Some(ServicesManagerState::default());
        assert!(overlay_state.has_open_overlay());
        assert_no_open_chip(&overlay_state, "while a manager overlay is open");

        let mut approval_state = AppState::new("t".into(), "default-dark".into());
        approval_state.active_tab = ActiveTab::Observe;
        approval_state.approval = Some(PendingApproval {
            req: ApprovalRequest::new("run it", vec!["echo hi".into()]),
            choice: ApprovalChoice::default(),
            name: "tool".into(),
            arguments: serde_json::Value::Null,
        });
        assert!(!approval_state.has_open_overlay());
        assert_no_open_chip(&approval_state, "while an approval is pending");

        let mut idle_state = AppState::new("t".into(), "default-dark".into());
        idle_state.active_tab = ActiveTab::Observe;
        // Wide enough for all eight guided-action chips to be painted *whole*.
        // A chip is only recorded for hit-testing once it fits: a chip whose
        // columns run past the right edge cannot be clicked, so recording one
        // there would hand `resolve_mouse` a target the user can never hit.
        let backend = TestBackend::new(210, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &idle_state, &theme))
            .unwrap();
        for action in open_actions {
            assert!(
                chips.iter().any(|c| c.action == action),
                "{action:?} chip must still be clickable on an idle Observe tab"
            );
        }
    }

    #[test]
    fn footer_t_help_chips_are_not_clickable_while_a_plain_modal_is_open() {
        // Regression: `OpenThemePicker`/`ToggleHelp` both call `close_overlays()`
        // then unconditionally overwrite `state.modal` (`open_theme_picker`,
        // and `ToggleHelp`'s handler) — but neither `has_open_overlay()` nor
        // `approval_pending()` is true while a plain `Modal::*` (e.g. Detail)
        // is open, so before this fix these chips stayed clickable and a click
        // would silently replace the open modal with ThemePicker/Help, which a
        // real keypress there can't do (`handle_key`'s `Modal::Detail` arm maps
        // `?` to `CloseModal` and doesn't match `t` at all).
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.modal = Modal::Detail;
        assert!(!state.has_open_overlay() && !state.approval_pending());

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        for chip in &chips {
            assert_ne!(
                chip.action,
                KeyAction::OpenThemePicker,
                "no chip may dispatch OpenThemePicker while a plain modal is open"
            );
            assert_ne!(
                chip.action,
                KeyAction::ToggleHelp,
                "no chip may dispatch ToggleHelp while a plain modal is open"
            );
            assert_ne!(
                chip.action,
                KeyAction::ToggleMouseCapture,
                "no chip may dispatch ToggleMouseCapture while a plain modal is open"
            );
            assert!(
                !matches!(chip.action, KeyAction::SwitchTab(_)),
                "no chip may dispatch SwitchTab while a plain modal is open \
                 (Modal::Detail doesn't remap Tab at all, so a real Tab \
                 keypress there is swallowed as Nothing)"
            );
        }
        // `q` is unaffected: every modal arm already maps a real `q` to `Quit`
        // (see `handle_key`), so the chip must stay clickable and correctly
        // labeled, not silently fall back to the overlay's "close" label.
        assert!(
            chips.iter().any(|c| c.action == KeyAction::Quit),
            "q chip must still dispatch Quit while only a plain modal is open"
        );
    }

    #[test]
    fn observe_guided_action_chips_are_hidden_while_a_plain_modal_is_open() {
        // Regression: `observe_guided_action_chips_are_hidden_while_an_overlay_or_approval_owns_input`
        // only covered the manager-overlay and pending-approval cases, missing
        // a plain `Modal::*` (e.g. `Detail`) — every modal arm in `handle_key`
        // fully returns before the w/e/d/u/i/l/s/b match, so a real keypress
        // never reaches an `Open*` action there either, but before this fix
        // the chips stayed clickable and their `Open*` handler's
        // `close_overlays()` would silently discard the open modal.
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let open_actions = [
            KeyAction::OpenServeWizard,
            KeyAction::OpenEngineManager,
            KeyAction::OpenExamine,
            KeyAction::OpenUpdate,
            KeyAction::OpenInstall,
            KeyAction::OpenLogs,
            KeyAction::OpenServices,
            KeyAction::OpenBenchRun,
        ];

        let mut state = AppState::new("t".into(), "default-dark".into());
        state.active_tab = ActiveTab::Observe;
        state.modal = Modal::Detail;
        assert!(!state.has_open_overlay() && !state.approval_pending());

        let backend = TestBackend::new(160, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();
        for chip in &chips {
            assert!(
                !open_actions.contains(&chip.action),
                "no chip may dispatch {:?} while a plain modal is open",
                chip.action
            );
        }
    }

    #[test]
    fn footer_global_hotkey_chips_are_not_clickable_while_chat_is_focused() {
        // Regression: focused chat text entry consumes every `Char` key
        // (including `t`/`?`/`q`, and — via the catch-all `_ => Nothing` arm —
        // `Tab`) as ordinary input, never as a global hotkey (see
        // `handle_key`'s `chat.focused` branch). Before this fix, `Tab`/`t`/`?`
        // stayed clickable while composing a chat message, and clicking them
        // would switch tabs or open the theme picker / help overlay out from
        // under the user mid-sentence — something no keystroke there could do.
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let mut state = AppState::new("t".into(), "default-dark".into());
        state.active_tab = ActiveTab::Chat;
        state.chat_consent = ChatConsent::Accepted;
        state.chat_focused = true;

        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &state, &theme))
            .unwrap();

        for chip in &chips {
            assert!(
                !matches!(
                    chip.action,
                    KeyAction::SwitchTab(_)
                        | KeyAction::OpenThemePicker
                        | KeyAction::ToggleHelp
                        | KeyAction::Quit
                        | KeyAction::ToggleMouseCapture
                ),
                "no chip may dispatch {:?} while chat is focused",
                chip.action
            );
        }
        // `q`'s label stays "quit" here (unlike the overlay/approval case,
        // there is no overlay to "close" while merely typing) even though the
        // chip itself is non-clickable.
        let row: String = (0..90)
            .map(|x| term.backend().buffer().cell((x, 0)).unwrap().symbol())
            .collect();
        assert!(
            row.contains("quit"),
            "q chip should still say quit while chat is focused: {row:?}"
        );
        assert!(
            !row.contains("close"),
            "q chip should not say close while chat is focused (no overlay to close): {row:?}"
        );
    }

    #[test]
    fn footer_replay_chips_are_not_clickable_while_an_overlay_or_modal_owns_input() {
        // Same reachability argument as the Tab/t/?/q chips: a real
        // Space/+/- keypress only reaches `ReplayTogglePause`/`ReplaySpeedUp`
        // when nothing else owns the key first.
        use crate::app::ReplayState;
        use crate::replay::ReplayController;
        use crate::ui::services_manager::ServicesManagerState;
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let theme = Theme::from_name("default-dark");
        let replay_actions = [KeyAction::ReplayTogglePause, KeyAction::ReplaySpeedUp];
        let assert_no_replay_chip = |state: &AppState, why: &str| {
            let backend = TestBackend::new(90, 1);
            let mut term = Terminal::new(backend).unwrap();
            let mut chips = Vec::new();
            term.draw(|f| chips = draw_footer(f, f.area(), state, &theme))
                .unwrap();
            for chip in &chips {
                assert!(
                    !replay_actions.contains(&chip.action),
                    "no chip may dispatch {:?} {why}",
                    chip.action
                );
            }
        };

        let mut overlay_state = AppState::new("t".into(), "default-dark".into());
        overlay_state.replay = Some(ReplayState::new(ReplayController::for_test()));
        overlay_state.services = Some(ServicesManagerState::default());
        assert!(overlay_state.has_open_overlay());
        assert_no_replay_chip(&overlay_state, "while a manager overlay is open");

        let mut modal_state = AppState::new("t".into(), "default-dark".into());
        modal_state.replay = Some(ReplayState::new(ReplayController::for_test()));
        modal_state.modal = Modal::Detail;
        assert_no_replay_chip(&modal_state, "while a plain modal is open");

        let mut idle_state = AppState::new("t".into(), "default-dark".into());
        idle_state.replay = Some(ReplayState::new(ReplayController::for_test()));
        let backend = TestBackend::new(90, 1);
        let mut term = Terminal::new(backend).unwrap();
        let mut chips = Vec::new();
        term.draw(|f| chips = draw_footer(f, f.area(), &idle_state, &theme))
            .unwrap();
        for action in replay_actions {
            assert!(
                chips.iter().any(|c| c.action == action),
                "{action:?} chip must still be clickable while idle and replaying"
            );
        }
    }
}
