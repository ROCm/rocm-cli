// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Search and details for the dashboard's bounded activity snapshot.

use crate::ui::log_search::LogSearch;
use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use rocm_dash_core::service_logs::ActivitySnapshot;
use rocm_dash_core::state::{State, StateEvent};

use crate::ui::{logs_view, panel, theme::Theme};

#[derive(Debug, Clone, Default)]
pub struct ActivityViewer {
    snapshot: Option<ActivitySnapshot>,
    error: Option<String>,
    pub(crate) search: LogSearch,
    pub(crate) info_open: bool,
}

impl ActivityViewer {
    pub(crate) fn process_event(
        &mut self,
        event: StateEvent,
        jobs: &mut State,
    ) -> Option<StateEvent> {
        match event {
            StateEvent::JobLine { id, line } => {
                match serde_json::from_str::<ActivitySnapshot>(&line) {
                    Ok(snapshot) => {
                        self.snapshot = Some(snapshot);
                        self.replace_output(jobs, &id);
                    }
                    Err(_) => self.error = Some(line),
                }
                None
            }
            StateEvent::JobErr { ref message, .. } => {
                self.error = Some(message.clone());
                Some(event)
            }
            StateEvent::JobDone { .. } if self.snapshot.is_none() && self.error.is_none() => {
                self.error = Some("The activity reader returned no snapshot.".into());
                Some(event)
            }
            _ => Some(event),
        }
    }

    fn replace_output(&self, jobs: &mut State, id: &str) {
        let (Some(job), Some(snapshot)) = (jobs.jobs.get_mut(id), &self.snapshot) else {
            return;
        };
        job.output = snapshot
            .entries
            .iter()
            .filter(|entry| self.search.matches(&entry.text))
            .map(|entry| format!("{}  {}", entry.source.label(), entry.text))
            .collect();
    }

    pub(crate) fn escape_clears_search(&self) -> bool {
        self.search.escape_clears()
    }

    pub(crate) fn on_key(&mut self, jobs: &mut State, id: &str, code: KeyCode) {
        if self.info_open {
            if matches!(code, KeyCode::Esc | KeyCode::Char('i')) {
                self.info_open = false;
            }
        } else if self.search.on_key(code) {
            self.replace_output(jobs, id);
        } else if code == KeyCode::Char('i') && self.has_info() {
            self.info_open = true;
        }
    }

    pub(crate) fn title(&self, count: usize, theme: &Theme) -> Line<'_> {
        let label = if self.error.is_some() && self.snapshot.is_none() {
            "Unable to load".into()
        } else if self.snapshot.is_none() {
            "Loading".into()
        } else if self.search.active() {
            let label = if count == 1 { "match" } else { "matches" };
            format!("{count} {label}")
        } else if count == 0 {
            "No recent entries".into()
        } else {
            "Recent snapshot".into()
        };
        Line::from(vec![
            Span::styled(
                "ROCm activity",
                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" ∙ {label}"), Style::default().fg(theme.muted)),
        ])
    }

    pub(crate) const fn has_info(&self) -> bool {
        self.snapshot.is_some() || self.error.is_some()
    }

    pub(crate) fn draw_search(&self, f: &mut Frame, area: Rect, theme: &Theme) -> Rect {
        if self.search.editing {
            return self.search.draw(f, area, theme);
        }
        area
    }

    pub(crate) fn draw_info(&self, f: &mut Frame, count: usize, theme: &Theme) -> Rect {
        let area = panel::centered_rect(86, 85, 110, 16, f.area());
        f.render_widget(Clear, area);
        let inner = panel::popup(f, area, "Activity info", theme);
        let rows = Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).split(inner);
        let mut lines = Vec::new();
        if let Some(snapshot) = &self.snapshot {
            let query = if self.search.query.trim().is_empty() {
                "none"
            } else {
                self.search.query.trim()
            };
            lines.extend([
                "Sources: ROCm CLI events and saved CLI / TUI command output".into(),
                format!("Search: {query}"),
                format!(
                    "Matches: {count} of {} loaded lines",
                    snapshot.entries.len()
                ),
                String::new(),
                "Log locations".into(),
                format!("CLI events: {}", snapshot.lifecycle_file),
                format!("CLI commands: {}", snapshot.cli_directory),
                format!("TUI commands: {}", snapshot.tui_directory),
            ]);
        }
        if let Some(error) = &self.error {
            lines.push(error.clone());
        }
        f.render_widget(
            Paragraph::new(lines.join("\n")).wrap(Wrap { trim: false }),
            rows[0],
        );
        logs_view::draw_info_action(f, rows[1], "Esc close info", theme)
    }
}
