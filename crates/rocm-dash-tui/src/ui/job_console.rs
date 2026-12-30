// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Job console widget.
//!
//! Renders a [`JobState`] from the reducer: a status header, the streamed
//! output ring, and key hints. This is the shared "running job" surface for
//! operational screens.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use rocm_dash_core::state::{JobState, JobStatus, SideEffect, State, StateEvent};

use crate::app::{ScrollTarget, ScrollbarHandle, TailViewport};
use crate::ui::exec::display_args;
use crate::ui::log_lines::{LogLineSelection, styled_line};
use crate::ui::log_search::LogSearch;
use crate::ui::panel::{centered_rect, draw_popup_frame};
use crate::ui::theme::{Theme, readable_text_on};
use crate::ui::widgets::shortcut_key;

/// What a console keypress means to the owning screen.
///
/// The shared seam every operational overlay routes its `active_job` keys through, so the
/// Ctrl+C/`q`/Esc-Enter behavior is defined once instead of per screen.
#[derive(Debug)]
pub enum ConsoleOutcome {
    /// Ctrl+C cancelled the running job — the caller runs these effects.
    Cancelled(Vec<SideEffect>),
    /// `q` (on any job) or Esc (on a still-running one) — the caller leaves
    /// the console. What leaving *does* is the caller's call; the two
    /// possibilities are named by [`ConsoleExit`].
    Closed,
    /// Esc/Enter on a terminal job — the caller dismisses the console (returns
    /// to the screen body), and may clear any transient message.
    Dismissed,
    /// Not a console key — the caller may handle it (e.g. a screen-specific
    /// re-run shortcut).
    Unhandled,
}

/// Owner-specific hints and presentation for the shared console. Logs has an
/// inline header and a selectable body, while job managers use the popup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleExit<'a> {
    /// Leaving is immediate and the job keeps running in the background. Every
    /// manager except the one below.
    Immediate,
    /// Leaving opens the owner's confirmation modal first, because leaving a
    /// launch that is still starting can hide a near-immediate failure. Only
    /// `ui::serve_wizard`'s running launch console does this.
    Confirmed,
    /// Return to the Logs source list.
    LogViewer,
    /// Service logs have their own header.
    ServiceLogViewer {
        selection: LogLineSelection,
        search: &'a LogSearch,
    },
    /// Activity has its own header and search keys.
    ActivityViewer {
        clear_search: bool,
        selection: LogLineSelection,
    },
}

/// Whether Esc on `job` leaves the console entirely (a
/// [`ConsoleOutcome::Closed`]), rather than merely dismissing it back to the
/// screen body.
///
/// `true` when the job is still running; `false` once it's finished or
/// missing. Shared by [`on_console_key`], the dashboard footer's Esc-chip
/// label and `AppState::console_exit` so they can't drift out of sync. Note
/// that "leaves the console" is not the same as "closes the overlay" for a
/// [`ConsoleExit::Confirmed`] owner, which asks first.
pub fn console_esc_closes(job: Option<&JobState>) -> bool {
    job.is_some_and(|j| !j.is_terminal())
}

/// Stop the job a console is showing — the single teardown for a console job.
///
/// Flips the reducer's shared cancel flag (which `crate::jobs::run_job` polls
/// and answers by killing the child) and marks the job `Cancelled`. Two callers:
/// the `Ctrl+C` arm of [`on_console_key`] below, and the serve wizard's
/// focused-host leave, where returning from the overlay would otherwise tear the
/// window's runtime down and kill the child implicitly through `kill_on_drop`.
/// An overlay that must stop its job before closing calls this instead of
/// open-coding a second `CancelJob` apply or leaning on that drop.
pub fn cancel_job(job_id: &str, jobs: &mut State) -> Vec<SideEffect> {
    jobs.apply(StateEvent::CancelJob(job_id.to_string()))
}

/// Interpret a key while a job console is showing `job_id`. Pure except for the
/// `CancelJob` reducer apply (which only mutates the in-memory job model).
pub fn on_console_key(job_id: &str, jobs: &mut State, key: KeyEvent) -> ConsoleOutcome {
    // Ctrl+C is matched on the raw key, lowercase only: terminals commonly
    // bind Ctrl+Shift+C to copy (see `app::terminal::is_ctrl_c`). Lifted out of
    // the match below because that one folds case, which would make a
    // Ctrl+Shift+C meant for the clipboard cancel the job instead.
    if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
        return ConsoleOutcome::Cancelled(cancel_job(job_id, jobs));
    }
    match shortcut_key(key.code) {
        // `q` is always answered with `Closed`, never swallowed, so the user is
        // never trapped mid-job. The invariant is about the key reaching the
        // owner, not about what the owner then does: a `ConsoleExit::Immediate`
        // owner leaves at once and the job keeps running in the background,
        // while the one `ConsoleExit::Confirmed` owner (`ui::serve_wizard`'s
        // still-starting launch) turns this into its detach-confirm modal, from
        // which one more key leaves. Nothing here is conditional on the owner —
        // that asymmetry lives entirely in the caller.
        KeyCode::Char('q') => ConsoleOutcome::Closed,
        // Esc on a still-running job means the same as `q` above — the
        // conventional "get me out" key, so the user is never trapped during a
        // long step (e.g. a managed serve readiness wait).
        KeyCode::Esc if console_esc_closes(jobs.job(job_id)) => ConsoleOutcome::Closed,
        // On a finished (or vanished) job, Esc/Enter dismiss the console back to
        // the screen body.
        KeyCode::Esc | KeyCode::Enter if !console_esc_closes(jobs.job(job_id)) => {
            ConsoleOutcome::Dismissed
        }
        _ => ConsoleOutcome::Unhandled,
    }
}

/// Human-readable status label + the color it should render in.
fn status_label(job: &JobState, theme: &Theme) -> (String, ratatui::style::Color) {
    (job.status.label(), theme.job_status_color(&job.status))
}

/// Rows the output body keeps once the scrollbars have taken theirs.
///
/// This is what the tail must be measured against. `area.height` is one row
/// too many whenever a horizontal bar is drawn — routine, because install and
/// serve logs print lines wider than the console — and a tail measured against
/// it parks the newest line in the row the bar occupies. In the band where the
/// output is exactly one line taller than the body, measuring against
/// `area.height` is worse than hiding a line: no vertical bar is drawn either
/// (the content "fits"), so the bound is zero and that line cannot be reached
/// at all.
///
/// Each bar's presence depends on the room the other left — a vertical bar
/// narrows the body, which can push a wide line out of reach and bring the
/// horizontal one in — so the two are resolved together rather than in draw
/// order.
///
/// One pass is enough, and the reason is narrower than "it converges".
/// Predicting the vertical bar against the *undivided* height can only be
/// wrong in one direction and in one band: when the output is exactly as tall
/// as the undivided body, so the prediction says no bar and the drawn body —
/// a row shorter, if a horizontal bar appears — needs one. In that band the
/// unpredicted vertical bar narrows the width by a single column, and the
/// horizontal bar's own test (`content_w > width`) already held at the wider
/// value, so it holds at the narrower one too. The horizontal outcome, which
/// is all this function returns, is therefore the same either way.
fn body_rows(area: Rect, lines: usize, content_w: usize) -> u16 {
    let vbody = Rect {
        width: area.width
            - u16::from(crate::ui::panel::vertical_bar_drawn(
                area,
                lines,
                area.height as usize,
            )),
        ..area
    };
    area.height
        - u16::from(crate::ui::panel::horizontal_bar_drawn(
            vbody,
            content_w,
            vbody.width as usize,
        ))
}

/// Where a console is scrolled to, and whether it is still chasing the tail.
///
/// The three travel together because they are one answer: a following console
/// derives its vertical offset from the content rather than keeping its own,
/// so handing the renderer the offset without the flag would let it draw a
/// position that is already stale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleScroll {
    /// First visible output line.
    pub vertical: u16,
    /// First visible column — log lines wider than the console pan sideways
    /// rather than wrapping.
    pub horizontal: u16,
    /// Whether the vertical axis is still pinned to the newest output line.
    pub follow: bool,
}

/// What a console frame measured about its own vertical axis, for the caller
/// to store back onto `AppState`.
///
/// The console pans over a buffer that grows underneath it, so the offset it
/// should render at is not knowable until the body has been laid out — only
/// this function knows how many rows the body kept after the header, the footer
/// and the popup frame took theirs. Rather than have the caller re-derive that
/// geometry and risk the two drifting apart, the frame reports what it used.
#[derive(Debug)]
pub struct ConsoleFrame {
    /// Scrollbars drawn this frame, for the caller to record so a mouse
    /// click/drag can hit-test them.
    pub handles: Vec<ScrollbarHandle>,
    /// Whether a body was laid out at all, and so whether the three values
    /// below mean anything. False when the popup had no room, where the
    /// caller must leave its stored view alone: any bound invented here
    /// becomes the one the next keypress clamps against, and a bound that
    /// happens to equal the stored offset reads as "at the tail" and resumes
    /// a reader's deliberately paused console.
    pub measured: bool,
    pub viewport_rows: usize,
    /// The vertical offset actually rendered at — the incoming one, or the tail
    /// if the console was following.
    pub scroll: u16,
    /// Largest vertical offset that still fills the body.
    pub max_scroll: u16,
    /// Whether the console is still pinned to the newest output line.
    pub follow: bool,
}

/// Render the job console centered over `area`.
///
/// While `scroll.follow` holds, the incoming vertical offset is overridden with
/// the tail, which is what keeps a streaming job's latest line on screen
/// without the user scrolling. `tick_count` drives the running-job progress
/// spinner. `exit` is what the owning overlay does when the user leaves, which
/// the footer hint depends on.
pub fn draw_job_console(
    f: &mut Frame,
    area: Rect,
    job: &JobState,
    scroll: ConsoleScroll,
    tick_count: u64,
    exit: ConsoleExit<'_>,
    theme: &Theme,
) -> ConsoleFrame {
    let inner = if matches!(
        exit,
        ConsoleExit::LogViewer
            | ConsoleExit::ServiceLogViewer { .. }
            | ConsoleExit::ActivityViewer { .. }
    ) {
        area
    } else {
        let popup = centered_rect(90, 84, 140, 40, area);
        let title = format!("{} {}", job.cmd, display_args(&job.args));
        draw_popup_frame(f, popup, title.trim(), theme)
    };
    if inner.height == 0 {
        return ConsoleFrame {
            handles: Vec::new(),
            measured: false,
            viewport_rows: 0,
            scroll: scroll.vertical,
            max_scroll: scroll.vertical,
            follow: scroll.follow,
        };
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(u16::from(!matches!(
                exit,
                ConsoleExit::ServiceLogViewer { .. } | ConsoleExit::ActivityViewer { .. }
            ))),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(inner);

    // Header: while running, a compact chip + animated braille spinner + parsed
    // percentage (already visually distinct via motion). Once the job reaches a
    // terminal state, render a full-width colored banner instead — a small chip
    // is easy to miss against a whole popup of scrolled output.
    let (label, color) = status_label(job, theme);
    let is_terminal = job.is_terminal();
    let mut header = Vec::new();
    if is_terminal {
        // Redundant by construction now that both branches share `is_terminal()` —
        // kept as a cheap regression guard against a future edit splitting the two
        // checks back apart, not because this can fail today.
        debug_assert!(
            job.is_terminal(),
            "terminal banner only renders for finished jobs"
        );
        let glyph = job.status.glyph();
        header.push(Span::styled(
            format!(" {glyph} {label} "),
            Style::default()
                .fg(readable_text_on(color))
                .add_modifier(Modifier::BOLD),
        ));
    } else {
        header.push(Span::styled(
            " status ",
            Style::default()
                .fg(readable_text_on(color))
                .bg(color)
                .add_modifier(Modifier::BOLD),
        ));
        header.push(Span::raw(" "));
        header.push(Span::styled(
            format!("{} ", crate::ui::spinner::spinner_frame(tick_count)),
            Style::default().fg(theme.accent),
        ));
        header.push(Span::styled(
            label,
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ));
        // The most recent line carrying a percentage wins (later output is more
        // current than earlier); silently omit the figure when none is present.
        if let Some(pct) = job
            .output
            .iter()
            .rev()
            .find_map(|l| crate::ui::spinner::parse_progress_pct(l))
        {
            header.push(Span::styled(
                format!("  {pct}%"),
                Style::default()
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD),
            ));
        }
    }
    let header_para = Paragraph::new(Line::from(header));
    let header_para = if is_terminal {
        header_para.style(Style::default().bg(color))
    } else {
        header_para
    };
    f.render_widget(header_para, rows[0]);

    // Body: streamed output lines, with a scrollbar when the ring overflows the
    // viewport so the user can see there's more above/below.
    let selection = match exit {
        ConsoleExit::ServiceLogViewer { selection, .. }
        | ConsoleExit::ActivityViewer { selection, .. } => Some(selection),
        _ => None,
    };
    let search = match exit {
        ConsoleExit::ServiceLogViewer { search, .. } => Some(search),
        _ => None,
    };
    let mut selected = None;
    let mut content_w = 0;
    let lines: Vec<Line> = job
        .output
        .iter()
        .enumerate()
        .filter(|(_, line)| search.is_none_or(|search| search.matches(line)))
        .enumerate()
        .map(|(row, (index, line))| {
            content_w = content_w.max(line.chars().count());
            let highlighted = selection.is_some_and(|selection| selection.index == Some(index));
            if highlighted {
                selected = Some(row);
            }
            if selection.is_some() {
                styled_line(line, highlighted, theme)
            } else {
                Line::styled(line, Style::default().fg(theme.fg))
            }
        })
        .collect();
    let line_count = lines.len();
    // Resolve the vertical offset against the body we are about to render
    // into, before anything is drawn with it: a following console renders at
    // the tail, and every consumer below — the scrollbar thumb, the paragraph,
    // the handle the mouse hit-tests — has to agree on the same offset, or the
    // bar and the text disagree about where the view is. Lines are not wrapped
    // here (the console pans horizontally instead), so one output line is one
    // row.
    let viewport_rows = usize::from(body_rows(rows[1], line_count, content_w));
    let mut view = TailViewport::measure(line_count, viewport_rows, scroll.vertical, scroll.follow);
    if let Some(index) = selected
        && viewport_rows > 0
    {
        let earliest = index.saturating_sub(viewport_rows - 1);
        let offset = usize::from(view.scroll).clamp(earliest, index);
        view.scroll = (offset as u16).min(view.max_scroll);
        view.follow = false;
    }
    let vbody = crate::ui::panel::vertical_scrollbar(
        f,
        rows[1],
        view.rendered_rows,
        view.viewport_rows,
        usize::from(view.scroll),
        theme,
    );
    let body = crate::ui::panel::horizontal_scrollbar(
        f,
        vbody,
        content_w,
        vbody.width as usize,
        scroll.horizontal as usize,
        theme,
    );
    let body_text = if lines.is_empty() && search.is_some_and(LogSearch::active) {
        Paragraph::new("No matching lines").style(Style::default().fg(theme.muted))
    } else {
        Paragraph::new(lines).scroll((view.scroll, scroll.horizontal))
    };
    f.render_widget(body_text, body);

    // Report the drawn bars so the caller can hit-test mouse clicks/drags.
    let handles = [
        ScrollbarHandle::new(
            rows[1],
            vbody,
            false,
            view.rendered_rows,
            view.viewport_rows,
            ScrollTarget::Console,
        ),
        ScrollbarHandle::new(
            vbody,
            body,
            true,
            content_w,
            vbody.width as usize,
            ScrollTarget::ConsoleH,
        ),
    ];

    // Footer: key hints. While running, Esc leaves the console and Ctrl+C
    // cancels — advertise both so the user is never left feeling trapped during
    // a long step (e.g. a managed serve's readiness wait). What leaving does
    // differs by owner, so the hint is picked from `exit` rather than hard-coded
    // to the common case: saying "keeps running" over a console whose Esc opens
    // a confirmation would describe behaviour the key no longer has.
    let running = matches!(job.status, JobStatus::Running);
    let exit_hint = match (running, exit) {
        (_, ConsoleExit::LogViewer) => "Esc sources",
        (_, ConsoleExit::ServiceLogViewer { search, .. }) if search.escape_clears() => {
            "/ search · Esc clear search"
        }
        (_, ConsoleExit::ServiceLogViewer { .. }) => "/ search · Esc sources",
        (
            _,
            ConsoleExit::ActivityViewer {
                clear_search: true, ..
            },
        ) => "/ search · Esc clear search",
        (
            _,
            ConsoleExit::ActivityViewer {
                clear_search: false,
                ..
            },
        ) => "/ search · Esc sources",
        (true, ConsoleExit::Immediate) => "Esc close (keeps running)",
        (true, ConsoleExit::Confirmed) => "Esc leave (asks first)",
        (false, _) => "Enter/Esc dismiss",
    };
    // A running console the user has scrolled back from stops moving while the
    // job keeps writing, which is indistinguishable from a job that has stalled.
    // Say which it is, and name the key that gets back to the live end. Only
    // while running: on a finished job nothing more is coming, so "paused" would
    // describe a wait that is not happening.
    //
    // Ordered by what it costs to lose, because this line is not wrapped and a
    // narrow terminal truncates its tail: the popup is 90% of the width capped
    // at 140, so an 80-column terminal leaves about 70 columns and the paused
    // wording is the longer of the two. `Ctrl+C cancel` therefore comes before
    // the exit prose — losing the only on-screen way to stop a running job is
    // the worst thing the truncation can take — and the scroll hint, which a
    // reader who has already scrolled has demonstrably found, comes last.
    let hints = if let Some(selection) = selection {
        if selection.index.is_some() && running {
            format!("{} · Ctrl+C cancel", selection.hints())
        } else if selection.index.is_some() {
            selection.hints().to_owned()
        } else if running && !view.follow {
            format!(
                "{exit_hint} · {} · End to follow · Ctrl+C cancel",
                selection.hints()
            )
        } else if running {
            format!(
                "{exit_hint} · {} · Ctrl+C cancel · wheel / PgUp·PgDn scroll",
                selection.hints()
            )
        } else {
            format!(
                "{exit_hint} · {} · wheel / PgUp·PgDn scroll",
                selection.hints()
            )
        }
    } else if running && !view.follow {
        format!("paused · Ctrl+C cancel · End to follow · {exit_hint} · wheel / PgUp·PgDn scroll")
    } else if running {
        format!("Ctrl+C cancel · {exit_hint} · wheel / PgUp·PgDn scroll")
    } else {
        format!("{exit_hint} · wheel / PgUp·PgDn scroll")
    };
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            hints,
            Style::default().fg(theme.muted),
        ))),
        rows[2],
    );

    ConsoleFrame {
        handles: handles.into_iter().flatten().collect(),
        measured: true,
        viewport_rows: view.viewport_rows,
        scroll: view.scroll,
        max_scroll: view.max_scroll,
        follow: view.follow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_support::press as k;
    use rocm_dash_core::state::{State, StateEvent};

    fn theme() -> Theme {
        Theme::from_name("default")
    }

    #[test]
    fn console_key_outcomes() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "sleep".into(),
            args: vec!["1".into()],
        });
        // Ctrl+C cancels (returns effects). Assert the job's status too, not
        // just the outcome variant: `cancel_job` is the single teardown every
        // console job goes through, so a version of it that stopped applying
        // `CancelJob` would still return `Cancelled(_)` here and leave the job
        // running underneath.
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert!(matches!(
            on_console_key("j", &mut s, ctrl_c),
            ConsoleOutcome::Cancelled(_)
        ));
        assert_eq!(
            s.job("j").map(|j| &j.status),
            Some(&rocm_dash_core::state::JobStatus::Cancelled),
            "Ctrl+C must actually cancel the job, not only report that it did"
        );
        // `q` yields `Closed` regardless of job state. What the owning overlay
        // then does is its own choice (see `ConsoleExit`): all but one leave at
        // once, the serve wizard's still-starting launch asks first.
        assert!(matches!(
            on_console_key("j", &mut s, k(KeyCode::Char('q'))),
            ConsoleOutcome::Closed
        ));
        // Caps Lock `Q` closes the same way.
        assert!(matches!(
            on_console_key(
                "j",
                &mut s,
                KeyEvent::new(KeyCode::Char('Q'), KeyModifiers::SHIFT)
            ),
            ConsoleOutcome::Closed
        ));
        // Ctrl+Shift+C is the terminal's copy, never a cancel.
        let ctrl_shift_c = KeyEvent::new(
            KeyCode::Char('C'),
            KeyModifiers::CONTROL | KeyModifiers::SHIFT,
        );
        assert!(matches!(
            on_console_key("j", &mut s, ctrl_shift_c),
            ConsoleOutcome::Unhandled
        ));
        // Esc on a RUNNING job yields `Closed` too — same handoff as `q`.
        let mut s2 = State::default();
        s2.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "x".into(),
            args: vec![],
        });
        assert!(matches!(
            on_console_key("j", &mut s2, k(KeyCode::Esc)),
            ConsoleOutcome::Closed
        ));
        // Enter on a RUNNING job stays Unhandled (avoids accidental dismissal).
        assert!(matches!(
            on_console_key("j", &mut s2, k(KeyCode::Enter)),
            ConsoleOutcome::Unhandled
        ));
        // Esc on a TERMINAL job dismisses.
        s2.apply(StateEvent::JobDone {
            id: "j".into(),
            code: 0,
        });
        assert!(matches!(
            on_console_key("j", &mut s2, k(KeyCode::Esc)),
            ConsoleOutcome::Dismissed
        ));
        // A missing job id is treated as terminal → Esc dismisses.
        assert!(matches!(
            on_console_key("gone", &mut s2, k(KeyCode::Enter)),
            ConsoleOutcome::Dismissed
        ));
    }

    #[test]
    fn console_esc_closes_tracks_job_terminality() {
        // Direct coverage for the seam itself: `on_console_key` and the
        // footer's Esc-chip label both call through `console_esc_closes`, so
        // a regression here would silently desync the two without this test.
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "x".into(),
            args: vec![],
        });
        assert!(console_esc_closes(s.job("j")));
        s.apply(StateEvent::JobDone {
            id: "j".into(),
            code: 0,
        });
        assert!(!console_esc_closes(s.job("j")));
        assert!(!console_esc_closes(None));
    }

    #[test]
    fn status_labels_track_lifecycle() {
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        let t = theme();
        assert_eq!(status_label(s.job("j").unwrap(), &t).0, "running");
        s.apply(StateEvent::JobDone {
            id: "j".into(),
            code: 0,
        });
        assert_eq!(status_label(s.job("j").unwrap(), &t).0, "done");
    }

    #[test]
    fn status_label_delegates_to_shared_job_status_helpers() {
        // Guards `job_console::status_label` specifically: it must return the
        // literal label/color the shared `JobStatus`/`Theme` helpers define,
        // not a hand-rolled match of its own. This does not exercise
        // `tabs/home` or `dock` — those have their own render-level
        // regression tests (`activity_feed_colors_match_shared_job_status_color`,
        // `logs_dock_tints_nonzero_exit_as_warn_not_ok`).
        let t = theme();
        let cases: [(JobStatus, &str, ratatui::style::Color); 5] = [
            (JobStatus::Running, "running", t.accent),
            (JobStatus::Done { code: 0 }, "done", t.ok),
            (JobStatus::Done { code: 7 }, "exited (7)", t.warn),
            (
                JobStatus::Failed {
                    message: "boom".into(),
                },
                "failed: boom",
                t.err,
            ),
            (JobStatus::Cancelled, "cancelled", t.muted),
        ];
        for (status, expected_label, expected_color) in cases {
            let job = JobState {
                run: 1,
                cmd: "x".into(),
                args: Vec::new(),
                status,
                output: std::collections::VecDeque::default(),
                cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            };
            let (label, color) = status_label(&job, &t);
            assert_eq!(label, expected_label);
            assert_eq!(color, expected_color);
        }
    }

    #[test]
    fn terminal_status_fills_full_width_banner() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let t = theme();
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        s.apply(StateEvent::JobDone {
            id: "j".into(),
            code: 0,
        });
        let job = s.job("j").unwrap();

        let backend = TestBackend::new(100, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            draw_job_console(
                f,
                f.area(),
                job,
                ConsoleScroll {
                    vertical: 0,
                    horizontal: 0,
                    follow: true,
                },
                0,
                ConsoleExit::Immediate,
                &t,
            );
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let filled = buf
            .content()
            .iter()
            .filter(|c| c.style().bg == Some(t.ok))
            .count();
        assert!(
            filled > 50,
            "expected a done job to paint a full-width header banner, only {filled} cells colored"
        );
        let out: String = buf
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(out.contains('✓'), "done banner missing glyph: {out:?}");
    }

    #[test]
    fn running_console_hint_names_the_owners_exit_not_a_fixed_one() {
        // The hint is the console's own promise about Esc. For an
        // `Immediate` owner that promise is "close (keeps running)"; for the
        // one `Confirmed` owner it must NOT say that, because Esc there opens
        // a question instead. Both wordings are checked from the same job, so
        // a hint hard-coded back to either case fails on the other row.
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let t = theme();
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        let job = s.job("j").unwrap();

        let render = |exit: ConsoleExit| {
            let backend = TestBackend::new(100, 30);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| {
                draw_job_console(
                    f,
                    f.area(),
                    job,
                    ConsoleScroll {
                        vertical: 0,
                        horizontal: 0,
                        follow: true,
                    },
                    0,
                    exit,
                    &t,
                );
            })
            .unwrap();
            let out: String = term
                .backend()
                .buffer()
                .content()
                .iter()
                .map(ratatui::buffer::Cell::symbol)
                .collect();
            out
        };

        let immediate = render(ConsoleExit::Immediate);
        assert!(
            immediate.contains("Esc close (keeps running)"),
            "an immediate owner still promises a plain close: {immediate:?}"
        );

        let confirmed = render(ConsoleExit::Confirmed);
        assert!(
            confirmed.contains("Esc leave (asks first)"),
            "a confirming owner must advertise the question: {confirmed:?}"
        );
        assert!(
            !confirmed.contains("keeps running"),
            "the stale 'close (keeps running)' wording must not survive here: {confirmed:?}"
        );
    }

    #[test]
    fn running_status_keeps_compact_chip() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let t = theme();
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        let job = s.job("j").unwrap();

        let backend = TestBackend::new(100, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            draw_job_console(
                f,
                f.area(),
                job,
                ConsoleScroll {
                    vertical: 0,
                    horizontal: 0,
                    follow: true,
                },
                0,
                ConsoleExit::Immediate,
                &t,
            );
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let filled = buf
            .content()
            .iter()
            .filter(|c| c.style().bg == Some(t.accent))
            .count();
        assert!(
            filled < 20,
            "a running job should keep the compact status chip, not a full-width banner: {filled} cells colored"
        );
    }

    #[test]
    fn nonzero_exit_gets_a_distinct_glyph_from_success() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let t = theme();
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "echo".into(),
            args: vec!["hi".into()],
        });
        s.apply(StateEvent::JobDone {
            id: "j".into(),
            code: 1,
        });
        let job = s.job("j").unwrap();

        let backend = TestBackend::new(100, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            draw_job_console(
                f,
                f.area(),
                job,
                ConsoleScroll {
                    vertical: 0,
                    horizontal: 0,
                    follow: true,
                },
                0,
                ConsoleExit::Immediate,
                &t,
            );
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        let out: String = buf
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(
            !out.contains('✓'),
            "a nonzero exit banner should not reuse the success glyph: {out:?}"
        );
        assert!(
            out.contains('!'),
            "a nonzero exit banner should carry a distinct glyph: {out:?}"
        );
    }

    /// A job with `lines` output lines, still running.
    fn streaming_job(lines: usize) -> State {
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "rocm".into(),
            args: vec!["logs".into()],
        });
        for i in 0..lines {
            s.apply(StateEvent::JobLine {
                id: "j".into(),
                line: format!("line {i}"),
            });
        }
        s
    }

    /// Draw one console frame over an 80x30 terminal and return both the screen
    /// text and what the frame measured.
    fn render_console(job: &JobState, vertical: u16, follow: bool) -> (String, ConsoleFrame) {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let t = theme();
        let backend = TestBackend::new(80, 30);
        let mut term = Terminal::new(backend).unwrap();
        let mut frame = None;
        term.draw(|f| {
            frame = Some(draw_job_console(
                f,
                f.area(),
                job,
                ConsoleScroll {
                    vertical,
                    horizontal: 0,
                    follow,
                },
                0,
                ConsoleExit::Immediate,
                &t,
            ));
        })
        .unwrap();
        let out: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        (out, frame.expect("draw ran"))
    }

    /// A job whose lines are too wide for the console, forcing a horizontal
    /// scrollbar — which takes a row off the body.
    fn wide_streaming_job(lines: usize) -> State {
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "rocm".into(),
            args: vec!["install".into()],
        });
        for i in 0..lines {
            s.apply(StateEvent::JobLine {
                id: "j".into(),
                line: format!("line {i} {}", "x".repeat(200)),
            });
        }
        s
    }

    #[test]
    fn a_horizontal_scrollbar_does_not_hide_the_line_the_console_is_following() {
        // The horizontal bar takes a row off the body, so a tail measured
        // against the undivided area parks the newest line underneath it.
        // Wide lines are the norm for install and serve logs, which is to say
        // this is the common case rather than an edge one.
        let s = wide_streaming_job(200);
        let job = s.job("j").unwrap();

        let (out, frame) = render_console(job, 0, true);

        assert!(frame.follow, "fixture check: this frame is following");
        assert!(
            out.contains("line 199 "),
            "the newest line must survive the horizontal bar taking a row: {out:?}"
        );
    }

    #[test]
    fn the_vertical_bar_is_counted_when_deciding_the_horizontal_one() {
        // `body_rows` subtracts the vertical bar's column before asking
        // whether the content is wider than the body. Skipping that term is
        // invisible at most geometries and wrong in a narrow band: content
        // exactly as wide as the undivided body fits by that measure, but not
        // once the vertical bar has taken its column — so the horizontal bar
        // appears, takes a row nobody budgeted for, and the newest line goes
        // under it. 80x30 gives a 70-column body, so 70-character lines sit
        // exactly on that boundary.
        let mut s = State::default();
        s.apply(StateEvent::StartJob {
            id: "j".into(),
            cmd: "rocm".into(),
            args: vec!["install".into()],
        });
        for i in 0..200 {
            // Pad to exactly 70 columns, the body's width before the vertical
            // bar takes one of them.
            s.apply(StateEvent::JobLine {
                id: "j".into(),
                line: format!("{:<70}", format!("line {i}")),
            });
        }
        let job = s.job("j").unwrap();

        let (out, frame) = render_console(job, 0, true);

        assert!(frame.follow, "fixture check: this frame is following");
        assert!(
            out.contains("line 199"),
            "the newest line must survive a horizontal bar the vertical one provoked: {out:?}"
        );
    }

    #[test]
    fn output_one_line_past_the_body_stays_reachable() {
        // The nastier half of the same defect. With the output just one line
        // taller than the body, measuring against the undivided area makes
        // the content look like it fits: no vertical bar is drawn, the bound
        // is 0, and the last line is both off screen and unreachable — worse
        // than the pre-follow behaviour, which at least let it be scrolled to.
        // The body is 26 rows at 80x30, less one for the horizontal bar.
        let s = wide_streaming_job(26);
        let job = s.job("j").unwrap();

        let (out, frame) = render_console(job, 0, true);

        assert!(
            frame.max_scroll > 0,
            "content taller than the body must leave somewhere to scroll"
        );
        assert!(
            out.contains("line 25 "),
            "the last line must be on screen when following: {out:?}"
        );
    }

    #[test]
    fn a_console_with_no_room_to_draw_keeps_the_readers_place() {
        // The zero-height early return hands its three values straight to
        // `AppState`. Returning a bound of 0 there would equal a scrolled
        // offset only by coincidence, and returning `max_scroll: 0` with a
        // non-zero offset would let the next `set_console_scroll` decide the
        // reader is at the tail — a deliberately paused console silently
        // resuming because the window got too small to draw.
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let s = streaming_job(100);
        let job = s.job("j").unwrap();
        let t = theme();
        let mut term = Terminal::new(TestBackend::new(4, 2)).unwrap();
        let mut frame = None;
        term.draw(|f| {
            frame = Some(draw_job_console(
                f,
                f.area(),
                job,
                ConsoleScroll {
                    vertical: 7,
                    horizontal: 0,
                    follow: false,
                },
                0,
                ConsoleExit::Immediate,
                &t,
            ));
        })
        .unwrap();
        let frame = frame.expect("draw ran");

        assert!(frame.handles.is_empty(), "nothing was laid out to hit-test");
        assert!(
            !frame.measured,
            "a frame that laid nothing out must not claim a measurement — \
             the caller writes the bound back on the strength of this flag"
        );
        assert_eq!(frame.scroll, 7, "the reader's place is handed back intact");
        assert!(
            !frame.follow,
            "a window too small to draw must not resume following"
        );
    }

    #[test]
    fn a_streaming_console_shows_its_newest_line_without_being_scrolled() {
        // ROCMAI-1476 scenario 1. The console opens at offset 0 and nothing but
        // this moves it, so a buffer deeper than the body used to leave the
        // newest line permanently off screen while the job was still writing.
        let s = streaming_job(200);
        let job = s.job("j").unwrap();

        let (out, _) = render_console(job, 0, true);

        assert!(
            out.contains("line 199"),
            "a following console must show the newest line: {out:?}"
        );
        assert!(
            !out.contains("line 0 "),
            "and it must have moved off the start of the buffer: {out:?}"
        );
    }

    #[test]
    fn a_console_scrolled_back_holds_its_place_while_output_keeps_arriving() {
        // ROCMAI-1476 scenario 2: following is not allowed to fight the reader.
        let mut s = streaming_job(100);
        let held = {
            let job = s.job("j").unwrap();
            let (out, frame) = render_console(job, 20, false);
            assert!(out.contains("line 20"), "renders where asked: {out:?}");
            assert_eq!(frame.scroll, 20);
            assert!(!frame.follow);
            frame.scroll
        };

        for i in 100..160 {
            s.apply(StateEvent::JobLine {
                id: "j".into(),
                line: format!("line {i}"),
            });
        }
        let job = s.job("j").unwrap();
        let (out, frame) = render_console(job, held, false);

        assert_eq!(frame.scroll, 20, "60 new lines must not move the reader");
        assert!(out.contains("line 20"), "still reading the same place");
        assert!(
            !out.contains("line 159"),
            "the tail has not yanked the view"
        );
    }

    #[test]
    fn a_paused_console_says_so_and_names_the_key_that_resumes() {
        // ROCMAI-1476 scenario 2's other half. A console the reader scrolled
        // back from stops moving while the job keeps writing, which looks
        // exactly like a job that has hung — so it has to say which it is.
        let s = streaming_job(100);
        let job = s.job("j").unwrap();

        let (paused, _) = render_console(job, 20, false);
        assert!(
            paused.contains("paused · Ctrl+C cancel · End to follow"),
            "a paused console must say so and name the key: {paused:?}"
        );

        let (following, frame) = render_console(job, 0, true);
        assert!(frame.follow, "fixture check: this frame is following");
        assert!(
            !following.contains("paused"),
            "a following console must not claim to be paused: {following:?}"
        );
        assert!(
            following.contains("Esc close (keeps running)"),
            "the exit promise survives the new wording: {following:?}"
        );
    }

    #[test]
    fn neither_footer_wording_loses_the_cancel_key_at_a_narrow_width() {
        // The footer is one unwrapped line, so a narrow terminal truncates its
        // tail. `Ctrl+C cancel` is the only on-screen way to stop a running
        // job, and the paused wording is the longer of the two — so it is the
        // one that drops it, in exactly the state where the reader is already
        // confused about whether the job is still alive. 80 columns is an
        // ordinary terminal and leaves the popup about 70.
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let s = streaming_job(100);
        let job = s.job("j").unwrap();
        let t = theme();

        let render = |follow: bool, cols: u16| {
            let mut term = Terminal::new(TestBackend::new(cols, 30)).unwrap();
            term.draw(|f| {
                draw_job_console(
                    f,
                    f.area(),
                    job,
                    ConsoleScroll {
                        vertical: 20,
                        horizontal: 0,
                        follow,
                    },
                    0,
                    ConsoleExit::Immediate,
                    &t,
                );
            })
            .unwrap();
            let out: String = term
                .backend()
                .buffer()
                .content()
                .iter()
                .map(ratatui::buffer::Cell::symbol)
                .collect();
            out
        };

        // Down past where the exit prose stops fitting, which is the point of
        // the ordering: a sweep that only covers widths where everything fits
        // asserts nothing about truncation at all.
        for cols in [30, 40, 50, 70, 80, 100] {
            for follow in [true, false] {
                let out = render(follow, cols);
                assert!(
                    out.contains("Ctrl+C cancel"),
                    "the cancel key must survive at {cols} columns (follow={follow}): {out:?}"
                );
            }
        }
    }

    #[test]
    fn the_footer_describes_the_frame_that_was_drawn_not_the_offset_it_was_handed() {
        // The two disagree exactly when the viewport grew while the reader was
        // paused: `TailViewport` re-arms following and renders the tail, so a
        // footer reading the incoming flag would say "paused" over a frame
        // that is demonstrably tracking the newest line.
        let s = streaming_job(100);
        let job = s.job("j").unwrap();

        let (out, frame) = render_console(job, u16::MAX, false);

        assert!(frame.follow, "an offset past the bound re-arms following");
        assert!(
            !out.contains("paused"),
            "the footer must describe the frame it drew: {out:?}"
        );
    }

    #[test]
    fn a_finished_console_never_claims_to_be_paused() {
        // Nothing more is coming, so "paused · End to follow" would describe a
        // wait that is not happening. The dismiss hint is what belongs here.
        let mut s = streaming_job(100);
        s.apply(StateEvent::JobDone {
            id: "j".into(),
            code: 0,
        });
        let job = s.job("j").unwrap();

        let (out, _) = render_console(job, 20, false);

        assert!(
            !out.contains("paused"),
            "a finished job has no tail to fall behind: {out:?}"
        );
        assert!(out.contains("Enter/Esc dismiss"), "{out:?}");
    }

    #[test]
    fn returning_to_the_tail_resumes_following() {
        // ROCMAI-1476 scenario 3, at the render seam: a frame handed an offset
        // past the bound reports itself following again, which is what makes
        // the next appended line pull the view down.
        let s = streaming_job(100);
        let job = s.job("j").unwrap();

        let (_, frame) = render_console(job, u16::MAX, false);

        assert_eq!(frame.scroll, frame.max_scroll);
        assert!(frame.follow, "clamping onto the tail resumes following");
    }

    #[test]
    fn the_tail_fills_the_body_rather_than_stranding_one_line_at_the_top() {
        // ROCMAI-1476 scenario 4. The old bound was the line count, so the
        // bottom of the scroll put the last line on the body's first row with
        // an empty console under it.
        let s = streaming_job(100);
        let job = s.job("j").unwrap();

        let (out, frame) = render_console(job, 0, true);

        let bar = frame
            .handles
            .iter()
            .find(|h| h.target == ScrollTarget::Console)
            .expect("100 lines overflow the body, so a bar is drawn");
        assert_eq!(
            usize::from(frame.max_scroll) + bar.viewport_len,
            bar.content_len,
            "at the bound the remaining lines exactly fill the body — a bound \
             of content-1 would leave the body all but empty",
        );
        // And the user can see that: a console at its tail shows a body's worth
        // of lines, not a single line stranded on the first row.
        let shown = (0..100usize)
            .filter(|i| out.contains(&format!("line {i} ")))
            .count();
        assert!(
            shown >= bar.viewport_len - 1,
            "the tail should fill the body, only {shown} of {} rows carry a line: {out:?}",
            bar.viewport_len,
        );
    }
}
