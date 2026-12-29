// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Copy a selected log line using the current terminal's clipboard transport.

use std::io;
use std::process::Stdio;
use std::time::Duration;

use crossterm::{clipboard::CopyToClipboard, event::KeyCode, execute};
use tokio::{io::AsyncWriteExt, process::Command, time::timeout};

use crate::ui::log_lines::{CopyResult, LogLineSelection};

use super::terminal::{SHUTTING_DOWN, lock_terminal_writer};
use super::{ActiveTab, AppState, Modal};

pub(super) fn claims_key(state: &AppState, code: KeyCode) -> bool {
    state.active_tab == ActiveTab::Logs
        && state.modal == Modal::None
        && state.logs_view.as_ref().is_some_and(|logs| {
            logs.sources
                .as_ref()
                .is_some_and(|sources| !sources.focused)
                && !logs.info_open()
                && !logs.searching()
                && logs
                    .active_job
                    .as_deref()
                    .and_then(|id| state.jobs.job(id))
                    .is_some_and(|job| !job.output.is_empty())
                && (matches!(code, KeyCode::Up | KeyCode::Down)
                    || (logs.selection.index.is_some()
                        && matches!(code, KeyCode::Esc | KeyCode::End | KeyCode::Enter)))
        })
}

pub(super) async fn handle_key(state: &mut AppState, code: KeyCode) {
    let Some(logs) = &mut state.logs_view else {
        return;
    };
    let Some(job) = logs.active_job.as_deref().and_then(|id| state.jobs.job(id)) else {
        return;
    };
    match code {
        KeyCode::Up | KeyCode::Down if logs.viewport_rows > 0 => {
            let rows: Vec<_> = job
                .output
                .iter()
                .enumerate()
                .filter_map(|(index, line)| logs.line_matches(line).then_some(index))
                .collect();
            let Some(last) = rows.len().checked_sub(1) else {
                return;
            };
            let bottom = usize::from(state.console_scroll) + logs.viewport_rows - 1;
            let delta = if code == KeyCode::Up { -1 } else { 1 };
            let next = logs
                .selection
                .index
                .and_then(|index| rows.binary_search(&index).ok())
                .map_or(bottom, |row| row.saturating_add_signed(delta));
            logs.selection.index = Some(rows[next.min(last)]);
            logs.selection.copy_result = None;
            state.console_follow = false;
        }
        KeyCode::Enter => {
            if let Some(line) = logs.selection.index.and_then(|index| job.output.get(index)) {
                logs.selection.copy_result = Some(copy_log_line(line).await);
            }
        }
        KeyCode::Esc => logs.selection = LogLineSelection::default(),
        KeyCode::End => {
            logs.selection = LogLineSelection::default();
            state.console_follow = true;
        }
        _ => {}
    }
}

async fn copy_log_line(text: &str) -> CopyResult {
    let text: String = text
        .chars()
        .filter(|ch| !ch.is_control() || *ch == '\t')
        .collect();
    if text.is_empty() {
        return CopyResult::Empty;
    }
    if let Some(pane) = std::env::var_os("TMUX_PANE").filter(|pane| !pane.is_empty()) {
        return timeout(Duration::from_secs(1), copy_in_tmux(&pane, &text))
            .await
            .unwrap_or(CopyResult::Failed);
    }
    let _writer = lock_terminal_writer();
    if SHUTTING_DOWN.load(std::sync::atomic::Ordering::Acquire) {
        return CopyResult::Failed;
    }
    if execute!(io::stdout(), CopyToClipboard::to_clipboard_from(text)).is_ok() {
        CopyResult::Terminal
    } else {
        CopyResult::Failed
    }
}

async fn copy_in_tmux(pane: &std::ffi::OsStr, text: &str) -> CopyResult {
    let client = Command::new("tmux")
        .args(["display-message", "-p", "-t"])
        .arg(pane)
        .arg("#{client_name}\t#{client_termfeatures}")
        .kill_on_drop(true)
        .output()
        .await
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok());
    if let Some((client, features)) = client
        .as_deref()
        .and_then(|line| line.trim_end().split_once('\t'))
        && !client.is_empty()
        && features.split(',').any(|feature| feature == "clipboard")
    {
        // tmux splits argv at trailing semicolons. Escape that delimiter so the
        // last byte reaches set-buffer unchanged as literal clipboard data.
        let value = text.strip_suffix(';').map(|text| format!("{text}\\;"));
        let copied = Command::new("tmux")
            .args([
                "set-buffer",
                "-w",
                "-t",
                client,
                "--",
                value.as_deref().unwrap_or(text),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .status()
            .await
            .is_ok_and(|status| status.success());
        if copied {
            return CopyResult::TmuxAndTerminal;
        }
    }
    // A detached session, or a line too large for argv, can still use tmux paste.
    let Ok(mut child) = Command::new("tmux")
        .args(["load-buffer", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
    else {
        return CopyResult::Failed;
    };
    if let Some(mut stdin) = child.stdin.take()
        && stdin.write_all(text.as_bytes()).await.is_ok()
        && stdin.shutdown().await.is_ok()
    {
        drop(stdin);
        if child.wait().await.is_ok_and(|status| status.success()) {
            return CopyResult::TmuxBuffer;
        }
    }
    CopyResult::Failed
}
