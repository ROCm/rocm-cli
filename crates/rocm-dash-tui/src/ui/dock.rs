// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Wide-layout triptych rails.
//!
//! When the terminal is wide enough, `ui::draw` splits the body into a left GPU
//! wall, the existing center tab body, and a persistent right dock. The right
//! dock is LOGS or CONTEXT/DETAIL — NEVER a chat composer (user directive). The
//! mock's interactive-composer rail is deliberately not ported; only the
//! read-only LOGS and CONTEXT rails are.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

#[cfg(test)]
use rocm_dash_core::metrics::InstanceStatus;

use crate::app::{ActiveTab, AppState};
use crate::ui::format;
use crate::ui::gradient::GradientGauge;
use crate::ui::panel::{self, BoxRole};
use crate::ui::sparkline::BrailleSparkline;
use crate::ui::theme::{Theme, log_body_tone};

/// Minimum terminal size for the wide triptych. Below this the dash stays
/// single-column (byte-for-byte the pre-Phase-6 layout).
pub const WIDE_COLS: u16 = 180;
pub const WIDE_ROWS: u16 = 45;
/// Left GPU-wall width and right-dock width in the wide layout.
pub const RAIL_W: u16 = 40;
pub const DOCK_W: u16 = 52;

/// Whether `area` qualifies for the wide triptych.
#[must_use]
pub const fn is_wide(cols: u16, rows: u16) -> bool {
    cols >= WIDE_COLS && rows >= WIDE_ROWS
}

/// Draw the right dock appropriate for `tab`: a live LOGS stream for the
/// operational tabs (Observe/ROCm/Serving), a CONTEXT rail for Home/Chat.
pub fn draw_right_dock(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    match state.active_tab {
        ActiveTab::Observe | ActiveTab::Rocm | ActiveTab::Serving => {
            logs_dock(f, area, state, theme);
        }
        ActiveTab::Home | ActiveTab::Chat | ActiveTab::Logs => context_rail(f, area, state, theme),
    }
}

/// The persistent left rail: a wall of GPU instrument cards from live snapshot
/// telemetry (port of the mock `gpu_wall`, read-only).
pub fn gpu_wall(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let gpus = state.latest.as_ref().map_or(&[][..], |s| s.gpus.as_slice());
    let title = format!("GPUs · {}", gpus.len());
    let inner = panel::bento(f, area, Some(&title), BoxRole::Secondary, false, theme);
    if inner.height == 0 {
        return;
    }
    if gpus.is_empty() {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "no GPU telemetry",
                Style::default().fg(theme.muted),
            ))),
            inner,
        );
        return;
    }
    let per = 4u16; // 3 content rows + 1 gap
    for (i, g) in gpus.iter().enumerate() {
        let y = inner.y + i as u16 * per;
        if y + 3 > inner.y + inner.height {
            f.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    format!("… +{} more", gpus.len() - i),
                    Style::default().fg(theme.muted),
                ))),
                Rect::new(inner.x, y, inner.width, 1),
            );
            break;
        }
        let util = f64::from(g.gpu_utilization_pct);
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("● GPU{i}"),
                Style::default().fg(theme.ok),
            ))),
            Rect::new(inner.x, y, inner.width, 1),
        );
        f.render_widget(
            GradientGauge::new(util / 100.0)
                .stops(theme.ok, theme.warn, theme.err)
                .track_bg(theme.surface_2)
                .label(&format::pct(util as f32))
                .label_fg(theme.fg),
            Rect::new(inner.x, y + 1, inner.width, 1),
        );
        // A zero total means VRAM size is unmeasured (e.g. a multi-adapter
        // Windows host), not 0% used: show the same "—" the Home hero does.
        let vram = if g.vram_total_mb > 0 {
            format::pct((g.vram_used_mb as f64 / g.vram_total_mb as f64 * 100.0) as f32)
        } else {
            "—".to_string()
        };
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("VRAM {vram}"),
                Style::default().fg(theme.muted),
            ))),
            Rect::new(inner.x, y + 2, inner.width, 1),
        );
    }
}

/// Live LOGS dock: the most recent job-console lines across `AppState.jobs`
/// (reuses the existing job output ring — no new data source).
pub fn logs_dock(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let title = if state.dock_logs_scroll > 0 {
        format!("LOGS · ↑{}", state.dock_logs_scroll)
    } else {
        "LOGS".to_string()
    };
    let inner = panel::bento(f, area, Some(&title), BoxRole::Muted, false, theme);
    if inner.height == 0 {
        return;
    }
    // Full chronological buffer across jobs (jobs sorted by id for a stable
    // order so the scroll offset is deterministic frame-to-frame).
    let mut jobs: Vec<_> = state.jobs.jobs.iter().collect();
    jobs.sort_by(|a, b| a.0.cmp(b.0));
    let mut lines: Vec<Line> = Vec::new();
    for (_, job) in jobs {
        // `Running` deliberately stays neutral here: unlike the small status
        // badges in the console header and Home's activity feed,
        // `job_status_color`'s accent tone would wash an entire in-flight
        // job's streamed output in saturated cyan for as long as it runs —
        // the common case while a user is actually reading LOGS. Terminal
        // statuses (done/warn/failed/cancelled) still take the shared color.
        let color = theme.tone_color(log_body_tone(&job.status));
        for l in &job.output {
            lines.push(Line::from(Span::styled(
                l.clone(),
                Style::default().fg(color),
            )));
        }
    }
    if lines.is_empty() {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "no job output yet — start an action to stream logs",
                Style::default().fg(theme.muted),
            ))),
            inner,
        );
        return;
    }

    // Window the buffer to the dock height, anchored to the tail. `dock_logs_scroll`
    // counts lines UP from the newest; clamp it so we never scroll past the top.
    let cap = inner.height as usize;
    let total = lines.len();
    let max_scroll = total.saturating_sub(cap);
    let scroll = (state.dock_logs_scroll as usize).min(max_scroll);
    let end = total - scroll;
    let start = end.saturating_sub(cap);
    let window: Vec<Line> = lines[start..end].to_vec();
    // `start` is the first visible line from the top — the scrollbar position.
    let body = panel::vertical_scrollbar(f, inner, total, cap, start, theme);
    state.record_scrollbar(
        inner,
        body,
        false,
        total,
        cap,
        crate::app::ScrollTarget::DockLogs,
    );
    f.render_widget(Paragraph::new(window), body);
}

/// CONTEXT rail: RUNNING SERVICES / GPU STATE / RECENT TOOLS read from
/// instances / snapshot / jobs (read-only). This is the agent-grounding pane —
/// not a composer.
pub fn context_rail(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let inner = panel::bento(f, area, Some("CONTEXT"), BoxRole::Primary, false, theme);
    if inner.height == 0 {
        return;
    }
    let header = |t: &'static str| {
        Line::from(Span::styled(
            t,
            Style::default()
                .fg(theme.muted)
                .add_modifier(Modifier::BOLD),
        ))
    };
    let mut lines: Vec<Line> = vec![header("RUNNING SERVICES")];
    let running = format::running_instances(state);
    if running.is_empty() {
        lines.push(Line::from(Span::styled(
            "  none",
            Style::default().fg(theme.muted),
        )));
    } else {
        for i in running.iter().take(4) {
            let port = i.port.map_or_else(String::new, |p| format!(" :{p}"));
            let (glyph, color, stage) = if i.status.is_serving() {
                ("● ", theme.ok, String::new())
            } else {
                (
                    "◌ ",
                    theme.warn,
                    format!(" {}", format::stage_text(i.status)),
                )
            };
            lines.push(Line::from(vec![
                Span::styled(glyph, Style::default().fg(color)),
                Span::styled(i.model_name.clone(), Style::default().fg(theme.fg)),
                Span::styled(format!("{port}{stage}"), Style::default().fg(theme.muted)),
            ]));
        }
    }
    lines.push(Line::raw(""));
    lines.push(header("GPU STATE"));
    // Same rule the sparkline below uses: a snapshot with no GPUs has nothing
    // to report, and folding over an empty list would print a measured-looking
    // "peak util 0.0%" for a host that never reported one.
    if let Some(s) = state.latest.as_ref().filter(|s| !s.gpus.is_empty()) {
        let util = s
            .gpus
            .iter()
            .map(|g| f64::from(g.gpu_utilization_pct))
            .fold(0.0, f64::max);
        lines.push(Line::from(Span::styled(
            format!("  peak util {}", format::pct(util as f32)),
            Style::default().fg(theme.fg),
        )));
    } else {
        lines.push(Line::from(Span::styled(
            "  no telemetry",
            Style::default().fg(theme.muted),
        )));
    }
    lines.push(Line::raw(""));
    lines.push(header("RECENT TOOLS"));
    let mut tools = state
        .jobs
        .jobs
        .values()
        .map(|j| j.cmd.clone())
        .collect::<Vec<_>>();
    tools.truncate(4);
    if tools.is_empty() {
        lines.push(Line::from(Span::styled(
            "  none yet",
            Style::default().fg(theme.muted),
        )));
    } else {
        for t in tools {
            lines.push(Line::from(Span::styled(
                format!("  {t}"),
                Style::default().fg(theme.fg),
            )));
        }
    }
    // A small live trace so the rail has motion when telemetry is present.
    // `gpu_history` owns the GPU-less skip: without it a host with no GPU
    // draws a flat 0% trace instead of an empty one.
    let util_hist: Vec<u64> = crate::ui::widgets::gpu_history(state.history.iter(), |s| {
        s.gpus
            .iter()
            .map(|g| f64::from(g.gpu_utilization_pct))
            .fold(0.0, f64::max)
    });
    let body = inner.height.saturating_sub(lines.len() as u16);
    f.render_widget(Paragraph::new(lines), inner);
    if body >= 1 && !util_hist.is_empty() {
        f.render_widget(
            BrailleSparkline::new(&util_hist)
                .max(100)
                .style(Style::default().fg(theme.accent))
                .gradient(theme.ok, theme.warn, theme.err),
            Rect::new(inner.x, inner.y + inner.height - 1, inner.width, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use rocm_dash_core::metrics::{GpuMetrics, Instance, Snapshot};

    fn flat(term: &Terminal<TestBackend>) -> String {
        term.backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    /// Foreground color of the cell where `needle` starts, in the row that
    /// contains it. Locates the exact cell by mapping `needle`'s byte offset
    /// back through each cell's symbol length, rather than matching a single
    /// character (which could land on an unrelated cell earlier in the row,
    /// e.g. in surrounding chrome).
    ///
    /// Takes the *first* row containing `needle`; safe as long as callers use
    /// a needle unique to one row in the rendered buffer (true of every
    /// current call site).
    fn fg_at_substring(term: &Terminal<TestBackend>, needle: &str) -> ratatui::style::Color {
        let buf = term.backend().buffer();
        let width = buf.area().width as usize;
        let row = buf
            .content()
            .chunks(width)
            .find(|row| {
                row.iter()
                    .map(ratatui::buffer::Cell::symbol)
                    .collect::<String>()
                    .contains(needle)
            })
            .expect("rendered log line not found");
        let symbols: Vec<&str> = row.iter().map(ratatui::buffer::Cell::symbol).collect();
        let joined = symbols.concat();
        let byte_offset = joined.find(needle).expect("log line text not found in row");
        let mut acc = 0;
        let col = symbols
            .iter()
            .position(|s| {
                let start = acc;
                acc += s.len();
                byte_offset >= start && byte_offset < acc
            })
            .expect("start of log line text not found in row");
        row[col].fg
    }

    #[test]
    fn is_wide_extents() {
        assert!(!is_wide(160, 44));
        assert!(!is_wide(200, 40));
        assert!(is_wide(180, 45));
    }

    #[test]
    fn logs_dock_shows_logs_and_no_composer() {
        let s = AppState::new("t".into(), "default-dark".into());
        let backend = TestBackend::new(DOCK_W, 20);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| logs_dock(f, f.area(), &s, &theme)).unwrap();
        let out = flat(&term);
        assert!(out.contains("LOGS"), "logs title missing: {out:?}");
        // The dock must never be a chat composer.
        assert!(!out.contains("Message"), "composer leaked into dock");
        assert!(!out.contains("press i to type"), "composer prompt in dock");
    }

    #[test]
    fn logs_dock_scroll_windows_the_buffer() {
        use rocm_dash_core::state::StateEvent;
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.jobs.apply(StateEvent::StartJob {
            id: "logs".into(),
            cmd: "rocm".into(),
            args: vec!["logs".into()],
        });
        for i in 0..30 {
            s.jobs.apply(StateEvent::JobLine {
                id: "logs".into(),
                line: format!("LINE{i:02}"),
            });
        }
        let theme = s.theme;
        let render = |st: &AppState| {
            let backend = TestBackend::new(DOCK_W, 12);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| logs_dock(f, f.area(), st, &theme)).unwrap();
            flat(&term)
        };
        // Pinned to the tail: the newest line shows, an early line does not.
        let tail = render(&s);
        assert!(tail.contains("LINE29"), "tail shows newest: {tail:?}");
        assert!(!tail.contains("LINE00"), "tail hides oldest");
        // Scrolled all the way up: the oldest line comes into view, newest off.
        s.last_dock_area = Some(Rect::new(0, 0, DOCK_W, 12));
        s.scroll_dock(100);
        let up = render(&s);
        assert!(up.contains("LINE00"), "scroll-up reveals oldest: {up:?}");
        assert!(!up.contains("LINE29"), "newest scrolled off");
        assert!(up.contains('↑'), "title shows the scroll offset");
    }

    #[test]
    fn logs_dock_tints_nonzero_exit_as_warn_not_ok() {
        // Regression guard for the bug this PR fixes: `logs_dock` used to map
        // every `Done{code}` to `theme.ok` (green), so a job that exited
        // nonzero showed green log lines while every other renderer flagged
        // it as a warn state. Render through the real `logs_dock` path (not
        // just the shared color helper in isolation) so a reintroduced
        // hand-rolled match here would fail this test.
        use rocm_dash_core::state::StateEvent;
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.jobs.apply(StateEvent::StartJob {
            id: "build".into(),
            cmd: "rocm".into(),
            args: vec!["build".into()],
        });
        s.jobs.apply(StateEvent::JobLine {
            id: "build".into(),
            line: "warned line".into(),
        });
        s.jobs.apply(StateEvent::JobDone {
            id: "build".into(),
            code: 1,
        });
        let theme = s.theme;
        let backend = TestBackend::new(DOCK_W, 12);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| logs_dock(f, f.area(), &s, &theme)).unwrap();

        let fg = fg_at_substring(&term, "warned line");
        assert_eq!(fg, theme.warn, "nonzero-exit job line should be theme.warn");
        assert_ne!(fg, theme.ok, "nonzero-exit job line must not be theme.ok");
    }

    #[test]
    fn logs_dock_keeps_running_job_neutral_not_accent() {
        // `Running` is deliberately special-cased to `theme.fg` in `logs_dock`
        // (unlike the small status badges in the console header and Home's
        // activity feed, which use the shared `job_status_color()` accent):
        // washing an entire streamed log body in saturated cyan for the whole
        // duration a job runs — the common case while LOGS is actually being
        // read — would hurt readability. Lock in that choice so a future
        // switch back to the shared helper here doesn't silently regress it.
        use rocm_dash_core::state::StateEvent;
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.jobs.apply(StateEvent::StartJob {
            id: "build".into(),
            cmd: "rocm".into(),
            args: vec!["build".into()],
        });
        s.jobs.apply(StateEvent::JobLine {
            id: "build".into(),
            line: "still running line".into(),
        });
        let theme = s.theme;
        let backend = TestBackend::new(DOCK_W, 12);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| logs_dock(f, f.area(), &s, &theme)).unwrap();

        let fg = fg_at_substring(&term, "still running line");
        assert_eq!(fg, theme.fg, "in-flight job line should stay neutral");
        assert_ne!(
            fg, theme.accent,
            "in-flight job line must not use the shared accent tone"
        );
    }

    #[test]
    fn logs_dock_tints_cancelled_as_muted() {
        // Regression guard for the other intentional color change in this
        // PR: `logs_dock` now maps `Cancelled` to `theme.muted` instead of
        // the previous neutral `theme.fg`. Render through the real
        // `logs_dock` path so a reintroduced hand-rolled match here would
        // fail this test, not just the cross-file helper-comparison test.
        use rocm_dash_core::state::StateEvent;
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.jobs.apply(StateEvent::StartJob {
            id: "build".into(),
            cmd: "rocm".into(),
            args: vec!["build".into()],
        });
        s.jobs.apply(StateEvent::JobLine {
            id: "build".into(),
            line: "cancelled line".into(),
        });
        s.jobs.apply(StateEvent::CancelJob("build".into()));
        let theme = s.theme;
        let backend = TestBackend::new(DOCK_W, 12);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| logs_dock(f, f.area(), &s, &theme)).unwrap();

        let fg = fg_at_substring(&term, "cancelled line");
        assert_eq!(fg, theme.muted, "cancelled job line should be theme.muted");
        assert_ne!(
            fg, theme.fg,
            "cancelled job line must not stay the old neutral theme.fg"
        );
    }

    #[test]
    fn a_gpu_less_host_reports_no_telemetry_rather_than_a_measured_zero() {
        // Both halves of the GPU STATE section: the peak-util line and the
        // trace under it. Folding over an empty `gpus` list yields 0, and the
        // widget draws a baseline for every sample it is handed, so without
        // the skip a host with no GPU reads as one idling at 0%.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.latest = Some(Snapshot::default());
        for _ in 0..8 {
            s.history.push_back(Snapshot::default());
        }
        let backend = TestBackend::new(DOCK_W, 24);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| context_rail(f, f.area(), &s, &theme))
            .unwrap();
        let out = flat(&term);
        assert!(
            out.contains("no telemetry"),
            "a GPU-less host should report nothing: {out:?}"
        );
        assert!(
            !out.contains("peak util"),
            "a GPU-less host reported a measured peak: {out:?}"
        );
        // The trace under it, too: the widget draws a baseline for any sample
        // it is handed, so an unfiltered series would paint one here.
        assert!(
            !out.chars().any(|c| ('\u{2800}'..='\u{28ff}').contains(&c)),
            "a GPU-less host drew a trace: {out:?}"
        );
    }

    #[test]
    fn a_gpu_bearing_history_still_draws_its_trace() {
        // The other side of the same filter: real GPU snapshots must survive
        // it, so reverting the call site to an unfiltered fold is not the only
        // thing this catches.
        let mut s = AppState::new("t".into(), "default-dark".into());
        let with_gpu = || Snapshot {
            gpus: vec![GpuMetrics {
                gpu_utilization_pct: 60.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        s.latest = Some(with_gpu());
        for _ in 0..8 {
            s.history.push_back(with_gpu());
        }
        let backend = TestBackend::new(DOCK_W, 24);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| context_rail(f, f.area(), &s, &theme))
            .unwrap();
        let out = flat(&term);
        assert!(out.contains("peak util"), "no peak util line: {out:?}");
        assert!(
            !out.contains("no telemetry"),
            "a GPU-bearing host was reported as having none: {out:?}"
        );
    }

    #[test]
    fn context_rail_shows_sections() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.instances.insert(
            "id".into(),
            Instance {
                container_id: "id".into(),
                model_name: "Qwen3-72B".into(),
                status: InstanceStatus::Running,
                port: Some(8000),
                ..Default::default()
            },
        );
        let backend = TestBackend::new(DOCK_W, 24);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| context_rail(f, f.area(), &s, &theme))
            .unwrap();
        let out = flat(&term);
        assert!(
            out.contains("RUNNING SERVICES"),
            "missing services: {out:?}"
        );
        assert!(out.contains("GPU STATE"), "missing gpu state");
        assert!(out.contains("Qwen3-72B"), "running service not listed");
        assert!(!out.contains("Message"), "composer leaked into dock");
    }

    #[test]
    fn context_rail_lists_starting_service_with_stage_after_serving() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        for (id, name, status) in [
            ("a", "A-Starting", InstanceStatus::Starting { phase: None }),
            ("b", "Z-Serving", InstanceStatus::Ready),
        ] {
            s.instances.insert(
                id.into(),
                Instance {
                    container_id: id.into(),
                    model_name: name.into(),
                    status,
                    ..Default::default()
                },
            );
        }
        let backend = TestBackend::new(DOCK_W, 24);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| context_rail(f, f.area(), &s, &theme))
            .unwrap();
        let out = flat(&term);
        assert!(out.contains("starting"), "stage missing: {out:?}");
        let (serving, starting) = (out.find("Z-Serving"), out.find("A-Starting"));
        assert!(serving < starting && serving.is_some(), "order: {out:?}");
    }

    #[test]
    fn gpu_wall_renders_or_empty() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.latest = Some(Snapshot {
            gpus: vec![GpuMetrics {
                device_id: "GPU0".into(),
                gpu_utilization_pct: 50.0,
                vram_used_mb: 40_000,
                vram_total_mb: 192_000,
                ..Default::default()
            }],
            ..Default::default()
        });
        let backend = TestBackend::new(RAIL_W, 20);
        let mut term = Terminal::new(backend).unwrap();
        let theme = s.theme;
        term.draw(|f| gpu_wall(f, f.area(), &s, &theme)).unwrap();
        let out = flat(&term);
        assert!(out.contains("GPUs"), "gpu wall title missing: {out:?}");
    }

    #[test]
    fn gpu_wall_shows_placeholder_for_unmeasured_vram() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.latest = Some(Snapshot {
            gpus: vec![GpuMetrics {
                device_id: "GPU0".into(),
                vram_used_mb: 0,
                vram_total_mb: 0,
                ..Default::default()
            }],
            ..Default::default()
        });
        let mut term = Terminal::new(TestBackend::new(RAIL_W, 20)).unwrap();
        let theme = s.theme;
        term.draw(|f| gpu_wall(f, f.area(), &s, &theme)).unwrap();
        let out = flat(&term);
        assert!(out.contains("VRAM —"), "placeholder missing: {out:?}");
        assert!(!out.contains("VRAM 0.0%"), "fake zero shown: {out:?}");
    }

    #[test]
    fn gpu_wall_shows_percentage_for_measured_vram() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.latest = Some(Snapshot {
            gpus: vec![GpuMetrics {
                device_id: "GPU0".into(),
                vram_used_mb: 4_000,
                vram_total_mb: 16_000,
                ..Default::default()
            }],
            ..Default::default()
        });
        let mut term = Terminal::new(TestBackend::new(RAIL_W, 20)).unwrap();
        let theme = s.theme;
        term.draw(|f| gpu_wall(f, f.area(), &s, &theme)).unwrap();
        assert!(flat(&term).contains("VRAM 25.0%"));
    }
}
