// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Presentation of log lines and their keyboard selection.

use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};

use super::{panel, theme::Theme};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyResult {
    Terminal,
    TmuxBuffer,
    TmuxAndTerminal,
    Failed,
    Empty,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LogLineSelection {
    pub(crate) index: Option<usize>,
    pub(crate) copy_result: Option<CopyResult>,
}

impl LogLineSelection {
    pub(crate) fn advance_ring(&mut self) {
        self.index = self.index.and_then(|index| index.checked_sub(1));
        if self.index.is_none() {
            self.copy_result = None;
        }
    }

    pub(super) const fn hints(self) -> &'static str {
        match (self.index, self.copy_result) {
            (Some(_), Some(CopyResult::Terminal)) => {
                "Copy sent · ↑↓ select · Enter copy · Esc clear · End follow"
            }
            (Some(_), Some(CopyResult::TmuxBuffer)) => {
                "Copied to tmux · inspect with tmux show-buffer · Esc clear"
            }
            (Some(_), Some(CopyResult::TmuxAndTerminal)) => {
                "Copied to tmux · clipboard sent · tmux show-buffer"
            }
            (Some(_), Some(CopyResult::Failed)) => {
                "Copy failed · ↑↓ select · Enter retry · Esc clear"
            }
            (Some(_), Some(CopyResult::Empty)) => "Empty line · ↑↓ select · Enter copy · Esc clear",
            (Some(_), None) => "↑↓ select · Enter copy · Esc clear · End follow",
            (None, _) => "↑↓ select a line",
        }
    }
}

pub(super) fn styled_line<'a>(text: &'a str, selected: bool, theme: &Theme) -> Line<'a> {
    let normal = Style::default().fg(theme.fg);
    let mut line = if let Some((marker, color)) = level_marker(text, theme) {
        let start = marker.as_ptr() as usize - text.as_ptr() as usize;
        Line::from(vec![
            Span::styled(&text[..start], normal),
            Span::styled(
                marker,
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(&text[start + marker.len()..], normal),
        ])
    } else {
        Line::styled(text, normal)
    };
    if selected {
        line = line.bg(panel::blend(theme.bg, theme.accent, 0.22));
    }
    line
}

fn level_marker<'a>(text: &'a str, theme: &Theme) -> Option<(&'a str, Color)> {
    let mut prefix = text.trim_start();
    if let Some(rest) = prefix
        .strip_prefix("CLI  ")
        .or_else(|| prefix.strip_prefix("TUI  "))
    {
        prefix = rest.trim_start();
    }
    // vLLM worker prefixes put the engine severity after "(APIServer pid=123)".
    if let Some((process, rest)) = prefix.split_once(')')
        && let Some((name, pid)) = process
            .strip_prefix('(')
            .and_then(|tag| tag.split_once(" pid="))
        && !name.is_empty()
        && !name.contains(char::is_whitespace)
        && !pid.is_empty()
        && pid.bytes().all(|byte| byte.is_ascii_digit())
    {
        prefix = rest.trim_start();
    }

    let mut tokens = prefix.split_ascii_whitespace();
    let mut token = tokens.next()?;
    for _ in 0..2 {
        let time = token.trim_matches(['[', ']']);
        if !time.as_bytes().first().is_some_and(u8::is_ascii_digit)
            || !time
                .bytes()
                .all(|byte| byte.is_ascii_digit() || b"-:.,+/TZ".contains(&byte))
        {
            break;
        }
        token = tokens.next()?;
    }
    let raw = token.strip_suffix(':').unwrap_or(token);
    let level = raw
        .strip_prefix("level=")
        .or_else(|| {
            raw.strip_prefix('[')
                .and_then(|level| level.strip_suffix(']'))
        })
        .or_else(|| {
            raw.bytes()
                .all(|byte| byte.is_ascii_uppercase())
                .then_some(raw)
        })?;
    let color = match level {
        "INFO" | "info" => theme.accent,
        "WARN" | "WARNING" | "warn" | "warning" => theme.warn,
        "ERROR" | "CRITICAL" | "FATAL" | "error" | "critical" | "fatal" => theme.err,
        "DEBUG" | "TRACE" | "debug" | "trace" => theme.muted,
        _ => return None,
    };
    Some((token, color))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_detection_stops_at_the_message() {
        let theme = Theme::default_dark();
        for (line, expected) in [
            ("12:34:56 [INFO] started", Some("[INFO]")),
            ("(APIServer pid=42) WARNING 12-29 warning", Some("WARNING")),
            (
                "CLI  42 level=error category=service message=failed",
                Some("level=error"),
            ),
            ("CLI  [WARN] service: retrying", Some("[WARN]")),
            ("12:34:56 ready because [ERROR] was handled", None),
            ("TUI  error appeared in the command output", None),
            ("[INFO not a level marker", None),
        ] {
            assert_eq!(
                level_marker(line, &theme).map(|(marker, _)| marker),
                expected,
                "{line}"
            );
        }
    }

    #[test]
    fn ring_eviction_preserves_the_selected_line_until_it_expires() {
        let mut cursor = LogLineSelection {
            index: Some(1),
            copy_result: Some(CopyResult::Terminal),
        };
        cursor.advance_ring();
        assert_eq!(cursor.index, Some(0));
        cursor.advance_ring();
        assert_eq!(cursor, LogLineSelection::default());
    }
}
