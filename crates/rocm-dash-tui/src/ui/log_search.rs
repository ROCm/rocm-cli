// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Shared search field for the activity and managed-service log viewers.

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::widgets::Paragraph;

use super::{theme::Theme, widgets::apply_char_key};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LogSearch {
    pub(super) query: String,
    pub(crate) editing: bool,
}

impl LogSearch {
    pub(crate) fn active(&self) -> bool {
        !self.query.trim().is_empty()
    }

    pub(crate) fn escape_clears(&self) -> bool {
        self.editing || self.active()
    }

    pub(crate) fn matches(&self, line: &str) -> bool {
        let query = self.query.trim().as_bytes();
        query.is_empty()
            || line
                .as_bytes()
                .windows(query.len())
                .any(|part| part.eq_ignore_ascii_case(query))
    }

    pub(super) fn on_key(&mut self, code: KeyCode) -> bool {
        if code == KeyCode::Esc && self.escape_clears() {
            *self = Self::default();
        } else if self.editing {
            if code == KeyCode::Enter {
                self.editing = false;
            } else {
                apply_char_key(&mut self.query, code);
            }
        } else if code == KeyCode::Char('/') {
            self.editing = true;
        } else {
            return false;
        }
        true
    }

    pub(super) fn draw(&self, f: &mut Frame, area: Rect, theme: &Theme) -> Rect {
        if !self.escape_clears() {
            return area;
        }
        let rows = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).split(area);
        let label = if self.editing {
            format!("Search: {}  ·  Enter apply · Esc clear", self.query)
        } else {
            format!("Filter: {}  ·  / edit · Esc clear", self.query.trim())
        };
        f.render_widget(
            Paragraph::new(label).style(Style::default().fg(theme.accent)),
            rows[0],
        );
        rows[1]
    }
}
