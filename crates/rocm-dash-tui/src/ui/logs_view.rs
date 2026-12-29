// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Read-only activity and managed-service logs, displayed through the shared job console.

use std::sync::atomic::{AtomicU64, Ordering};

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};

use rocm_dash_core::metrics::{Instance, InstanceStatus};
use rocm_dash_core::service_logs::{
    DASH_ACTIVITY_OPTION, DASH_LOG_STREAM_OPTION, ServiceLogEvent, ServiceLogInfo,
};
use rocm_dash_core::state::{JOB_OUTPUT_RING_CAP, SideEffect, State, StateEvent};

use crate::app::wrap_cursor;
use crate::ui::exec::resolve_exe;
use crate::ui::job_console::{ConsoleOutcome, cancel_job, on_console_key};
use crate::ui::log_activity::ActivityViewer;
use crate::ui::log_lines::LogLineSelection;
use crate::ui::log_search::LogSearch;
use crate::ui::panel::{self, BoxRole};
use crate::ui::theme::Theme;
use crate::ui::widgets::apply_char_key;

/// Overlay state. `None` on `AppState` means the overlay is closed.
#[derive(Debug, Clone, Default)]
pub struct LogsViewState {
    /// Optional space-separated search terms.
    pub query: String,
    /// In-flight (or just-finished) `rocm logs` job id.
    pub active_job: Option<String>,
    pub sources: Option<LogSources>,
    pub service: Option<ServiceViewer>,
    pub activity: Option<ActivityViewer>,
    pub load_activity: bool,
    pub(crate) mouse: LogsMouseLayout,
    pub(crate) selection: LogLineSelection,
    pub(crate) viewport_rows: usize,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LogsMouseLayout {
    source_rows: Rect,
    first_source: usize,
    pub(crate) output: Rect,
    pub(crate) open_info: Option<Rect>,
    pub(crate) close_info: Option<Rect>,
}

pub(super) fn draw_log_panel(
    f: &mut Frame,
    area: Rect,
    title: Line<'_>,
    can_open_info: bool,
    focused: bool,
    theme: &Theme,
) -> (Rect, Option<Rect>) {
    let action =
        can_open_info.then(|| Span::styled("i open info", Style::default().fg(theme.muted)));
    panel::focus_bento(f, area, title, action, focused, theme)
}

pub(super) fn draw_info_action(f: &mut Frame, area: Rect, label: &str, theme: &Theme) -> Rect {
    let area = Rect {
        width: area.width.min(label.len() as u16),
        ..area
    };
    f.render_widget(
        Paragraph::new(label).style(Style::default().fg(theme.muted)),
        area,
    );
    area
}

#[derive(Debug, Clone)]
pub struct ServiceViewer {
    name: String,
    info: Option<ServiceLogInfo>,
    error: Option<String>,
    pub(crate) info_open: bool,
    pub(crate) search: LogSearch,
}

impl ServiceViewer {
    pub(crate) fn title(&self, running: bool, follow: bool, theme: &Theme) -> Line<'_> {
        let (engine, status) = self.info.as_ref().map_or(("", ""), |info| {
            (info.engine.as_str(), info.status.as_str())
        });
        let status = match status {
            "ready" => InstanceStatus::Ready,
            "running" => InstanceStatus::Running,
            "starting" | "recovering" => InstanceStatus::Starting { phase: None },
            "stopped" => InstanceStatus::Stopped,
            "failed" => InstanceStatus::Error,
            _ => InstanceStatus::Unknown,
        };
        let mode = if !running {
            if self.error.is_some() {
                "Error"
            } else {
                "Ended"
            }
        } else if self.info.is_none() {
            "Connecting"
        } else if follow {
            "Following"
        } else {
            "Paused"
        };
        let engine = if engine.is_empty() {
            String::new()
        } else {
            format!(" ∙ {engine}")
        };
        Line::from(vec![
            Span::styled(
                "● ",
                Style::default().fg(theme.instance_status_color(status)),
            ),
            Span::styled(
                &self.name,
                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{engine} ({mode})"),
                Style::default().fg(theme.border),
            ),
        ])
    }

    pub(crate) const fn has_info(&self) -> bool {
        self.info.is_some() || self.error.is_some()
    }

    pub(crate) fn draw_info(&self, f: &mut Frame, theme: &Theme) -> Rect {
        let area = panel::centered_rect(86, 85, 110, 16, f.area());
        f.render_widget(Clear, area);
        let inner = panel::popup(f, area, "Service info", theme);
        let rows = Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).split(inner);
        let mut lines = Vec::new();
        if let Some(info) = &self.info {
            lines.extend([
                format!("Service: {}", info.service),
                format!("Engine: {}", info.engine),
                format!("Status: {}", info.status),
                format!("Endpoint: {}", info.endpoint),
                String::new(),
                "Log locations".to_string(),
                format!("Details file: {}", info.details_file),
                format!("Log file: {}", info.log_file),
            ]);
        }
        if let Some(error) = &self.error {
            lines.push(error.clone());
        }
        f.render_widget(
            Paragraph::new(lines.join("\n")).wrap(Wrap { trim: false }),
            rows[0],
        );
        draw_info_action(f, rows[1], "Esc close info", theme)
    }
}

#[derive(Debug, Clone)]
pub struct LogSources {
    services: Vec<String>,
    selected: usize,
    pub(crate) focused: bool,
}

impl LogSources {
    const fn move_selection(&mut self, delta: isize) {
        self.selected = wrap_cursor(self.selected, delta, 1 + self.services.len());
    }
}

impl LogsViewState {
    pub(crate) fn with_sources<'a>(instances: impl Iterator<Item = &'a Instance>) -> Self {
        let mut services: Vec<_> = instances
            .filter(|instance| instance.managed)
            .map(|instance| instance.container_id.clone())
            .collect();
        services.sort_unstable();
        services.dedup();
        Self {
            sources: Some(LogSources {
                selected: 0,
                services,
                focused: false,
            }),
            load_activity: true,
            ..Self::default()
        }
    }

    pub(crate) fn info_open(&self) -> bool {
        self.service.as_ref().is_some_and(|viewer| viewer.info_open)
            || self
                .activity
                .as_ref()
                .is_some_and(|viewer| viewer.info_open)
    }

    pub(crate) fn escape_clears_search(&self) -> bool {
        self.activity
            .as_ref()
            .is_some_and(ActivityViewer::escape_clears_search)
            || self
                .service
                .as_ref()
                .is_some_and(|viewer| viewer.search.escape_clears())
    }

    pub(crate) fn searching(&self) -> bool {
        self.activity
            .as_ref()
            .is_some_and(|viewer| viewer.search.editing)
            || self
                .service
                .as_ref()
                .is_some_and(|viewer| viewer.search.editing)
    }

    pub(crate) fn service_query(&self) -> Option<&str> {
        self.service
            .as_ref()
            .map(|viewer| viewer.search.query.trim())
    }

    pub(crate) fn line_matches(&self, line: &str) -> bool {
        self.service
            .as_ref()
            .is_none_or(|viewer| viewer.search.matches(line))
    }

    pub(crate) const fn prefer_service(&mut self) {
        if let Some(sources) = &mut self.sources
            && !sources.services.is_empty()
        {
            sources.selected = 1;
            sources.focused = true;
            self.load_activity = false;
        }
    }

    pub(crate) fn start_pending_activity(&mut self, jobs: &mut State) -> Vec<SideEffect> {
        if !std::mem::take(&mut self.load_activity) {
            return Vec::new();
        }
        let id = new_log_job_id();
        let effects = jobs.apply(StateEvent::StartJob {
            id: id.clone(),
            cmd: resolve_exe(),
            args: vec!["logs".into(), format!("--{DASH_ACTIVITY_OPTION}")],
        });
        self.activity = Some(ActivityViewer::default());
        self.active_job = Some(id);
        effects
    }

    pub(crate) fn claims_tab_key(&self, code: KeyCode) -> bool {
        if matches!(code, KeyCode::Tab | KeyCode::BackTab) {
            return false;
        }
        if self.searching() {
            return true;
        }
        if code == KeyCode::Char('m') && self.sources.is_some() {
            return false;
        }
        if self.sources.as_ref().is_some_and(|sources| sources.focused) {
            return matches!(
                code,
                KeyCode::Up | KeyCode::Down | KeyCode::Left | KeyCode::Right | KeyCode::Enter
            ) || (self.active_job.is_some() && matches!(code, KeyCode::Esc));
        }
        self.active_job.is_none() || !matches!(code, KeyCode::Char('1'..='6' | 'q' | '?' | ':'))
    }

    pub(crate) fn process_job_event(
        &mut self,
        event: StateEvent,
        jobs: &mut State,
    ) -> Option<StateEvent> {
        if let Some(viewer) = &mut self.activity {
            let belongs_to_activity = match &event {
                StateEvent::JobLine { id, .. }
                | StateEvent::JobErr { id, .. }
                | StateEvent::JobDone { id, .. } => self.active_job.as_ref() == Some(id),
                _ => false,
            };
            if belongs_to_activity {
                return viewer.process_event(event, jobs);
            }
        }
        let Some(viewer) = &mut self.service else {
            return Some(event);
        };
        match event {
            StateEvent::JobLine { id, line } if self.active_job.as_ref() == Some(&id) => {
                match serde_json::from_str::<ServiceLogEvent>(&line) {
                    Ok(ServiceLogEvent::Info(info)) => {
                        viewer.info = Some(info);
                        None
                    }
                    Ok(ServiceLogEvent::Line(line)) => {
                        if jobs.job(&id).is_some_and(|job| {
                            !job.is_terminal() && job.output.len() == JOB_OUTPUT_RING_CAP
                        }) {
                            self.selection.advance_ring();
                        }
                        Some(StateEvent::JobLine { id, line })
                    }
                    Err(_) => {
                        viewer.error = Some(line);
                        None
                    }
                }
            }
            StateEvent::JobErr { id, message } if self.active_job.as_ref() == Some(&id) => {
                viewer.error = Some(message.clone());
                Some(StateEvent::JobErr { id, message })
            }
            _ => Some(event),
        }
    }

    fn open_source(&mut self, jobs: &mut State) -> Vec<SideEffect> {
        let Some(sources) = &mut self.sources else {
            return Vec::new();
        };
        sources.focused = false;
        if let Some(service) = sources
            .selected
            .checked_sub(1)
            .and_then(|i| sources.services.get(i))
            .cloned()
        {
            let service_arg = format!("--service={service}");
            if self
                .active_job
                .as_deref()
                .and_then(|id| jobs.job(id))
                .is_some_and(|job| job.args.get(1) == Some(&service_arg))
            {
                return Vec::new();
            }
            self.release_viewer(jobs);
            return run_service_logs(self, jobs, service, service_arg);
        }
        if self.activity.is_none() {
            self.release_viewer(jobs);
            self.load_activity = true;
        }
        Vec::new()
    }

    pub(crate) fn on_mouse(&mut self, jobs: &mut State, event: MouseEvent) -> Vec<SideEffect> {
        let pos = (event.column, event.row).into();
        let hit = |area: Option<Rect>| area.is_some_and(|area| area.contains(pos));
        let click = event.kind == MouseEventKind::Down(MouseButton::Left);
        if self.info_open() {
            if click && hit(self.mouse.close_info) {
                if let Some(viewer) = &mut self.service {
                    viewer.info_open = false;
                }
                if let Some(viewer) = &mut self.activity {
                    viewer.info_open = false;
                }
            }
            return Vec::new();
        }

        let searching = self.searching();
        let Some(sources) = &mut self.sources else {
            return Vec::new();
        };
        if self.mouse.source_rows.contains(pos) {
            match event.kind {
                MouseEventKind::Down(MouseButton::Left) => {
                    let index =
                        self.mouse.first_source + usize::from(event.row - self.mouse.source_rows.y);
                    if index <= sources.services.len() {
                        sources.selected = index;
                        return self.open_source(jobs);
                    }
                }
                MouseEventKind::ScrollUp | MouseEventKind::ScrollDown if !searching => {
                    sources.focused = true;
                    self.selection = LogLineSelection::default();
                    sources.move_selection(if event.kind == MouseEventKind::ScrollUp {
                        -1
                    } else {
                        1
                    });
                }
                _ => {}
            }
        } else if click && hit(self.mouse.open_info) {
            sources.focused = false;
            if let Some(viewer) = &mut self.service {
                viewer.info_open = true;
            }
            if let Some(viewer) = &mut self.activity {
                viewer.info_open = true;
            }
        } else if click && self.mouse.output.contains(pos) {
            sources.focused = false;
        }
        Vec::new()
    }

    pub(crate) fn release_viewer(&mut self, jobs: &mut State) {
        self.selection = LogLineSelection::default();
        self.viewport_rows = 0;
        if let Some(id) = &self.active_job
            && (self.service.is_some() || self.activity.is_some())
        {
            cancel_job(id, jobs);
            jobs.jobs.remove(id);
            self.active_job = None;
            self.service = None;
            self.activity = None;
        }
    }
}

pub(crate) fn draw_sources(
    f: &mut Frame,
    area: Rect,
    sources: &LogSources,
    mouse: &mut LogsMouseLayout,
    theme: &Theme,
) -> Rect {
    let sources_width = (area.width / 3).min(24);
    let columns = Layout::horizontal([Constraint::Length(sources_width), Constraint::Min(0)])
        .spacing(2)
        .split(area);
    let title = Line::styled(
        "Sources",
        Style::default()
            .fg(if sources.focused {
                theme.fg
            } else {
                theme.muted
            })
            .add_modifier(Modifier::BOLD),
    );
    let (inner, _) = panel::focus_bento(f, columns[0], title, None, sources.focused, theme);
    let rows = Layout::vertical([Constraint::Min(0), Constraint::Length(2)]).split(inner);
    let inactive_color = if sources.focused {
        theme.fg
    } else {
        theme.border
    };
    let names = std::iter::once("ROCm activity").chain(sources.services.iter().map(String::as_str));
    let lines: Vec<_> = names
        .enumerate()
        .map(|(index, name)| {
            let selected = index == sources.selected;
            let marker = if selected { "▸ " } else { "  " };
            let style = if selected {
                Style::default()
                    .fg(theme.accent)
                    .add_modifier(if sources.focused {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    })
            } else {
                Style::default().fg(inactive_color)
            };
            Line::styled(format!("{marker}{name}"), style)
        })
        .collect();
    let first = sources
        .selected
        .saturating_sub(usize::from(rows[0].height.saturating_sub(1)))
        .min(usize::from(u16::MAX));
    mouse.source_rows = rows[0];
    mouse.first_source = first;
    mouse.output = columns[1];
    f.render_widget(Paragraph::new(lines).scroll((first as u16, 0)), rows[0]);
    let hint = if sources.services.is_empty() {
        "No managed services"
    } else {
        "↑↓ select · ↵ open"
    };
    let hint_color = if sources.focused {
        theme.muted
    } else {
        theme.border
    };
    f.render_widget(
        Paragraph::new(format!("{hint}\n←→ switch panes")).style(Style::default().fg(hint_color)),
        rows[1],
    );
    columns[1]
}

/// Handle a key while the overlay is open.
pub fn on_key(
    logs: &mut Option<LogsViewState>,
    jobs: &mut State,
    key: KeyEvent,
) -> Vec<SideEffect> {
    let Some(l) = logs.as_mut() else {
        return Vec::new();
    };

    if let (Some(viewer), Some(id)) = (&mut l.activity, &l.active_job)
        && (viewer.info_open || viewer.search.editing)
    {
        viewer.on_key(jobs, id, key.code);
        return Vec::new();
    }

    if let Some(viewer) = &mut l.service {
        if viewer.info_open {
            if matches!(key.code, KeyCode::Esc | KeyCode::Char('i')) {
                viewer.info_open = false;
            }
            return Vec::new();
        }
        if viewer.search.editing {
            viewer.search.on_key(key.code);
            return Vec::new();
        }
        if key.code == KeyCode::Char('i') && (viewer.info.is_some() || viewer.error.is_some()) {
            viewer.info_open = true;
            return Vec::new();
        }
    }

    if let Some(sources) = &mut l.sources {
        match key.code {
            KeyCode::Left => {
                sources.focused = true;
                l.selection = LogLineSelection::default();
                return Vec::new();
            }
            KeyCode::Right if !sources.focused => return Vec::new(),
            KeyCode::Up | KeyCode::Down if sources.focused => {
                sources.move_selection(if key.code == KeyCode::Up { -1 } else { 1 });
                return Vec::new();
            }
            KeyCode::Right | KeyCode::Enter if sources.focused => return l.open_source(jobs),
            _ => {}
        }
    }

    if let (Some(viewer), Some(id)) = (&mut l.activity, &l.active_job) {
        if key.code == KeyCode::Esc && !viewer.escape_clears_search() {
            if let Some(sources) = &mut l.sources {
                sources.focused = true;
            }
        } else {
            if key.code == KeyCode::Char('/') {
                l.selection = LogLineSelection::default();
            }
            viewer.on_key(jobs, id, key.code);
        }
        return Vec::new();
    }

    if let Some(viewer) = &mut l.service {
        if viewer.search.on_key(key.code) {
            l.selection = LogLineSelection::default();
            return Vec::new();
        }
        if key.code == KeyCode::Esc
            && let Some(sources) = &mut l.sources
        {
            sources.focused = true;
            return Vec::new();
        }
    }

    if let Some(job_id) = l.active_job.clone() {
        match on_console_key(&job_id, jobs, key) {
            ConsoleOutcome::Cancelled(fx) => return fx,
            ConsoleOutcome::Closed => {
                l.release_viewer(jobs);
                *logs = None;
            }
            ConsoleOutcome::Dismissed => {
                l.release_viewer(jobs);
                l.active_job = None;
                if let Some(sources) = &mut l.sources {
                    sources.focused = true;
                }
            }
            ConsoleOutcome::Unhandled => {}
        }
        return Vec::new();
    }

    // Search box (read-only-with-input archetype): Esc closes; printable chars
    // — including `q` — are captured as search text, not treated as a close key
    // (the same form-field tradeoff as serve_wizard's Model field). From the
    // running console, `q` closes via on_console_key above.
    match key.code {
        KeyCode::Esc => *logs = None,
        KeyCode::Enter => return run_logs(l, jobs),
        code => {
            apply_char_key(&mut l.query, code);
        }
    }
    Vec::new()
}

/// The `rocm logs` argv for the current query (read-only).
fn logs_args(query: &str) -> Vec<String> {
    let mut args = vec!["logs".to_string()];
    let terms: Vec<&str> = query.split_whitespace().collect();
    if !terms.is_empty() {
        args.push("--search".to_string());
        args.extend(terms.into_iter().map(str::to_string));
    }
    args
}

/// Spawn `rocm logs` (read-only). A stable id replaces any prior console.
fn run_logs(l: &mut LogsViewState, jobs: &mut State) -> Vec<SideEffect> {
    let cmd = resolve_exe();
    let id = "logs".to_string();
    let fx = jobs.apply(StateEvent::StartJob {
        id: id.clone(),
        cmd,
        args: logs_args(&l.query),
    });
    // Single stable id → a no-op means re-attach to the running console.
    l.active_job = Some(id);
    fx
}

fn new_log_job_id() -> String {
    // Late output from a cancelled viewer must not reach a reopened viewer.
    static VIEWERS: AtomicU64 = AtomicU64::new(0);
    format!("logs-view/{}", VIEWERS.fetch_add(1, Ordering::Relaxed))
}

fn run_service_logs(
    l: &mut LogsViewState,
    jobs: &mut State,
    name: String,
    service_arg: String,
) -> Vec<SideEffect> {
    let id = new_log_job_id();
    let effects = jobs.apply(StateEvent::StartJob {
        id: id.clone(),
        cmd: resolve_exe(),
        args: vec![
            "logs".into(),
            service_arg,
            "--follow".into(),
            format!("--{DASH_LOG_STREAM_OPTION}"),
        ],
    });
    l.service = Some(ServiceViewer {
        name,
        info: None,
        error: None,
        info_open: false,
        search: LogSearch::default(),
    });
    l.active_job = Some(id);
    effects
}

/// Render the activity search box or the source selection prompt.
pub fn draw_logs_view(f: &mut Frame, area: Rect, l: &LogsViewState, _jobs: &State, theme: &Theme) {
    let inner = if let Some(sources) = &l.sources {
        draw_log_panel(
            f,
            area,
            Line::styled(
                "Logs",
                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
            ),
            false,
            !sources.focused,
            theme,
        )
        .0
    } else {
        panel::bento(
            f,
            area,
            Some("Logs — recent ROCm CLI activity"),
            BoxRole::Primary,
            false,
            theme,
        )
    };
    if inner.height == 0 {
        return;
    }

    if l.sources.as_ref().is_some_and(|sources| sources.focused) {
        f.render_widget(
            Paragraph::new("Select a source and press Enter to open it."),
            inner,
        );
        return;
    }
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(1)])
        .split(inner);

    let query_display = if l.query.is_empty() {
        "(optional: type words to search, or just Enter for recent)".to_string()
    } else {
        l.query.clone()
    };
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("search: ", Style::default().fg(theme.muted)),
            Span::styled(
                query_display,
                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
            ),
        ])),
        rows[0],
    );

    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            if l.sources.is_some() {
                "type to search · Enter view · Esc sources"
            } else {
                "type to search · Enter view · Esc close"
            },
            Style::default().fg(theme.muted),
        ))),
        rows[1],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_support::press as key;
    use crossterm::event::KeyCode;

    #[test]
    fn unfocused_sources_dim_everything_except_the_selected_item() {
        use ratatui::{Terminal, backend::TestBackend};

        let theme = Theme::default_dark();
        let mut terminal = Terminal::new(TestBackend::new(100, 20)).unwrap();
        let mut sources = LogSources {
            services: vec!["demo".into(), "other".into()],
            selected: 1,
            focused: true,
        };
        for focused in [true, false] {
            sources.focused = focused;
            terminal
                .draw(|frame| {
                    draw_sources(
                        frame,
                        frame.area(),
                        &sources,
                        &mut LogsMouseLayout::default(),
                        &theme,
                    );
                })
                .unwrap();
            let cells = terminal.backend().buffer();
            assert_eq!(cells[(3, 0)].symbol(), "S");
            assert_eq!(cells[(0, 0)].symbol(), "╭");
            assert_eq!(
                cells[(0, 0)].fg,
                if focused {
                    panel::blend(theme.accent, theme.fg, 0.30)
                } else {
                    theme.border
                }
            );
            let other_color = if focused { theme.fg } else { theme.border };
            assert_eq!(cells[(5, 2)].fg, other_color);
            assert_eq!(cells[(5, 3)].fg, theme.accent);
            assert_eq!(cells[(5, 4)].fg, other_color);
            assert_eq!(
                cells[(3, 17)].fg,
                if focused { theme.muted } else { theme.border }
            );
        }
    }

    #[test]
    fn service_header_mutes_engine_and_view_mode() {
        use ratatui::{Terminal, backend::TestBackend};

        let theme = Theme::default_dark();
        let mut terminal = Terminal::new(TestBackend::new(100, 20)).unwrap();
        let viewer = ServiceViewer {
            name: "demo".into(),
            info: Some(ServiceLogInfo {
                service: "demo".into(),
                engine: "vllm".into(),
                status: "ready".into(),
                endpoint: String::new(),
                details_file: String::new(),
                log_file: String::new(),
            }),
            error: None,
            info_open: false,
            search: LogSearch::default(),
        };
        terminal
            .draw(|frame| {
                let (inner, open_info) = draw_log_panel(
                    frame,
                    frame.area(),
                    viewer.title(true, true, &theme),
                    viewer.has_info(),
                    true,
                    &theme,
                );
                assert!(inner.y > 0);
                assert_eq!(open_info.unwrap().y, 0);
            })
            .unwrap();
        let cells = terminal.backend().buffer();
        assert_eq!(cells[(0, 0)].fg, panel::blend(theme.accent, theme.fg, 0.30));
        assert_eq!(cells[(3, 0)].fg, theme.ok);
        assert_eq!(cells[(5, 0)].fg, theme.fg);
        assert_eq!(cells[(12, 0)].symbol(), "v");
        assert_eq!(cells[(12, 0)].fg, theme.border);
        assert_eq!(cells[(18, 0)].symbol(), "F");
        assert_eq!(cells[(18, 0)].fg, theme.border);
    }

    #[test]
    fn logs_args_recent_when_no_query() {
        assert_eq!(logs_args(""), vec!["logs"]);
        assert_eq!(logs_args("   "), vec!["logs"]);
    }

    #[test]
    fn logs_args_search_splits_terms() {
        assert_eq!(
            logs_args("error  serve"),
            vec!["logs", "--search", "error", "serve"]
        );
    }

    #[test]
    fn typing_builds_query_then_enter_runs_read_only() {
        let mut l = Some(LogsViewState::default());
        let mut jobs = State::default();
        for c in "vllm".chars() {
            on_key(&mut l, &mut jobs, key(KeyCode::Char(c)));
        }
        assert_eq!(l.as_ref().unwrap().query, "vllm");
        let fx = on_key(&mut l, &mut jobs, key(KeyCode::Enter));
        assert_eq!(fx.len(), 1, "read-only spawn, no approval");
        assert!(matches!(fx[0], SideEffect::SpawnJob { .. }));
        assert_eq!(l.as_ref().unwrap().active_job.as_deref(), Some("logs"));
    }

    #[test]
    fn switching_sources_cancels_only_the_old_viewer() {
        let services = ["one", "two"].map(|id| Instance {
            managed: true,
            container_id: id.into(),
            ..Instance::default()
        });
        let mut viewer = LogsViewState::with_sources(services.iter());
        viewer.prefer_service();
        let mut logs = Some(viewer);
        let mut jobs = State::default();
        let first = on_key(&mut logs, &mut jobs, key(KeyCode::Right));
        let [
            SideEffect::SpawnJob {
                id, args, cancel, ..
            },
        ] = first.as_slice()
        else {
            panic!("expected a log viewer");
        };
        assert_eq!(
            args,
            &[
                "logs",
                "--service=one",
                "--follow",
                &format!("--{DASH_LOG_STREAM_OPTION}")
            ]
        );
        on_key(&mut logs, &mut jobs, key(KeyCode::Left));
        assert!(on_key(&mut logs, &mut jobs, key(KeyCode::Right)).is_empty());
        assert!(!cancel.load(Ordering::Relaxed));

        on_key(&mut logs, &mut jobs, key(KeyCode::Left));
        on_key(&mut logs, &mut jobs, key(KeyCode::Down));
        let second = on_key(&mut logs, &mut jobs, key(KeyCode::Enter));
        let [
            SideEffect::SpawnJob {
                id: next_id,
                args,
                cancel: next_cancel,
                ..
            },
        ] = second.as_slice()
        else {
            panic!("expected a log viewer for the second service");
        };
        assert_eq!(
            args,
            &[
                "logs",
                "--service=two",
                "--follow",
                &format!("--{DASH_LOG_STREAM_OPTION}")
            ]
        );
        assert_ne!(id, next_id);
        assert!(cancel.load(Ordering::Relaxed));
        assert!(jobs.job(id).is_none());
        assert!(!next_cancel.load(Ordering::Relaxed));

        on_key(&mut logs, &mut jobs, key(KeyCode::Esc));
        assert!(logs.as_ref().unwrap().sources.as_ref().unwrap().focused);
        assert!(!next_cancel.load(Ordering::Relaxed));

        on_key(&mut logs, &mut jobs, key(KeyCode::Down));
        on_key(&mut logs, &mut jobs, key(KeyCode::Enter));
        assert!(logs.as_ref().unwrap().load_activity);
        assert!(next_cancel.load(Ordering::Relaxed));
        assert!(jobs.job(next_id).is_none());
    }

    #[test]
    fn backspace_edits_the_query() {
        let mut l = Some(LogsViewState::default());
        let mut jobs = State::default();
        for c in "vl".chars() {
            on_key(&mut l, &mut jobs, key(KeyCode::Char(c)));
        }
        on_key(&mut l, &mut jobs, key(KeyCode::Backspace));
        assert_eq!(l.as_ref().unwrap().query, "v");
    }

    #[test]
    fn esc_closes_when_idle_and_q_types_into_query() {
        let mut l = Some(LogsViewState::default());
        let mut jobs = State::default();
        // `q` is a search character here, not a close key (Esc closes).
        on_key(&mut l, &mut jobs, key(KeyCode::Char('q')));
        assert_eq!(l.as_ref().unwrap().query, "q");
        on_key(&mut l, &mut jobs, key(KeyCode::Esc));
        assert!(l.is_none());
    }

    #[test]
    fn q_closes_overlay_while_job_runs() {
        let mut l = Some(LogsViewState::default());
        let mut jobs = State::default();
        on_key(&mut l, &mut jobs, key(KeyCode::Enter));
        on_key(&mut l, &mut jobs, key(KeyCode::Char('q')));
        assert!(l.is_none(), "q closes the overlay from the console view");
    }

    #[test]
    fn second_enter_while_running_reattaches_to_console() {
        // Single stable id: a second view while the prior job still runs re-uses
        // the same console (read-only re-attach, like examine) — never an error.
        let mut l = Some(LogsViewState::default());
        let mut jobs = State::default();
        on_key(&mut l, &mut jobs, key(KeyCode::Enter));
        assert_eq!(l.as_ref().unwrap().active_job.as_deref(), Some("logs"));
        // Dismiss is unreachable while running; simulate re-entry from a fresh
        // overlay against the same still-running job.
        let mut l2 = Some(LogsViewState::default());
        let fx = on_key(&mut l2, &mut jobs, key(KeyCode::Enter));
        assert!(fx.is_empty(), "no second spawn for the running id");
        assert_eq!(
            l2.as_ref().unwrap().active_job.as_deref(),
            Some("logs"),
            "re-attaches to the live console"
        );
        assert_eq!(jobs.jobs.len(), 1);
    }

    #[test]
    fn snapshot_shows_search_box() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(94, 14);
        let mut term = Terminal::new(backend).unwrap();
        let l = LogsViewState::default();
        let jobs = State::default();
        term.draw(|f| draw_logs_view(f, f.area(), &l, &jobs, &theme))
            .unwrap();
        let out: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(out.contains("Logs"));
        assert!(out.contains("search"));
    }
}
