// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Install overlay.
//!
//! A compact form that builds a `rocm install sdk …` invocation (TheRock ROCm
//! wheels). Dry-run is read-only and spawns straight through the job-bridge; a
//! real install is mutating and routes through the approval gate first. The
//! install folder is picked with the [`FolderBrowser`]. Streaming-install
//! archetype, zero thread::spawn/try_recv.

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use rocm_dash_core::state::{SideEffect, State, StateEvent};

use crate::ui::approval::{
    ApprovalChoice, ApprovalRequest, ApprovalVerdict, approval_key, draw_approval,
};
use crate::ui::exec::{display_args, exe_label, resolve_exe};
use crate::ui::folder_browser::{FolderBrowser, FolderOutcome, draw_folder_browser};
use crate::ui::job_console::{ConsoleOutcome, on_console_key};
use crate::ui::panel::{self, BoxRole};
use crate::ui::theme::Theme;
use crate::ui::widgets::apply_char_key;

/// Package formats — mirrors `apps/rocm` `InstallFormat` (clap value-enum).
pub const FORMATS: &[&str] = &["wheel", "tarball"];

/// Default install channel (mirrors the `rocm install sdk --channel` default).
const DEFAULT_CHANNEL: &str = "release";

/// Form fields, in vertical order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Channel,
    Format,
    Prefix,
    DryRun,
    Launch,
}

pub const FIELDS: &[Field] = &[
    Field::Channel,
    Field::Format,
    Field::Prefix,
    Field::DryRun,
    Field::Launch,
];

/// An approved-but-not-yet-run mutating install.
#[derive(Debug, Clone)]
pub struct PendingInstall {
    pub cmd: String,
    pub args: Vec<String>,
    pub request: ApprovalRequest,
    pub choice: ApprovalChoice,
}

/// Overlay state. `None` on `AppState` means the overlay is closed.
#[derive(Debug, Clone)]
pub struct InstallManagerState {
    pub field: usize,
    pub channel: String,
    pub format_idx: usize,
    pub prefix: String,
    pub dry_run: bool,
    pub browser: Option<FolderBrowser>,
    pub approval: Option<PendingInstall>,
    pub active_job: Option<String>,
    pub message: Option<String>,
}

impl Default for InstallManagerState {
    fn default() -> Self {
        Self {
            field: 0,
            channel: DEFAULT_CHANNEL.to_string(),
            format_idx: 0,
            prefix: String::new(),
            // Default to dry-run: the safe, read-only first step.
            dry_run: true,
            browser: None,
            approval: None,
            active_job: None,
            message: None,
        }
    }
}

impl InstallManagerState {
    fn current_field(&self) -> Field {
        FIELDS[self.field.min(FIELDS.len() - 1)]
    }

    fn move_field(&mut self, delta: isize) {
        let max = FIELDS.len().cast_signed() - 1;
        self.field = (self.field.cast_signed() + delta).clamp(0, max) as usize;
    }

    fn cycle(&mut self) {
        match self.current_field() {
            Field::Format => {
                self.format_idx = (self.format_idx + 1) % FORMATS.len();
            }
            Field::DryRun => self.dry_run = !self.dry_run,
            _ => {}
        }
    }

    /// Type or backspace into the focused text field; other fields ignore it.
    fn edit_text(&mut self, code: KeyCode) {
        let buf = match self.current_field() {
            Field::Channel => &mut self.channel,
            Field::Prefix => &mut self.prefix,
            _ => return,
        };
        apply_char_key(buf, code);
    }

    /// Build the `rocm install sdk …` argv, or an error message.
    pub(crate) fn build_args(&self) -> Result<Vec<String>, String> {
        let channel = self.channel.trim();
        if channel.is_empty() {
            return Err("channel is required (e.g. release)".to_string());
        }
        let mut args = vec![
            "install".to_string(),
            "sdk".to_string(),
            "--channel".to_string(),
            channel.to_string(),
            "--format".to_string(),
            FORMATS[self.format_idx.min(FORMATS.len() - 1)].to_string(),
        ];
        // The crate's rule is "byte-exact where the folder browser is the only
        // writer; trimmed where a human types". This field is both — the
        // browser fills it, and `edit_text` lets it be edited — so it is
        // trimmed, like `channel` above and like every other typed field in
        // this form. `onboarding::build_install_args` is the other side of that
        // rule: nothing but the browser can write its prefix, so it stays exact.
        //
        // The tradeoff is deliberate and worth stating, because it is a real
        // loss: a directory whose name genuinely ends in whitespace (legal on
        // Linux) and is picked through the browser will be staged trimmed, and
        // the install goes elsewhere. That is accepted here because the same
        // whitespace is far more often a typo or a paste artefact on a field a
        // user types into, and silently installing to a path with an invisible
        // trailing space is the worse of the two failures.
        let prefix = self.prefix.trim();
        if !prefix.is_empty() {
            args.push("--prefix".to_string());
            args.push(prefix.to_string());
        }
        if self.dry_run {
            args.push("--dry-run".to_string());
        } else {
            // The dashboard spawns `rocm` with null stdin, so a real install
            // that would displace the active default runtime cannot answer the
            // confirmation prompt and would refuse. Approve the replacement so
            // the dashboard install proceeds; the dry-run preview never mutates,
            // so it needs no flag.
            //
            // Not `--yes`: that also approves running `sudo` for required system
            // packages. This child has no stdin to answer a password prompt
            // with, and the dashboard owns the terminal in raw mode, so a sudo
            // prompt reaching `/dev/tty` would stall behind the TUI.
            args.push("--approve-replacing-active-default".to_string());
            // A finished install prints only a short summary unless asked for
            // more, and this form shows the install's own output as it runs, so
            // it asks for the details. The dry run already prints its whole
            // plan. The approval card in `request_launch` shows this same argv.
            args.push("--verbose".to_string());
        }
        Ok(args)
    }
}

/// Handle a key while the overlay is open.
pub fn on_key(
    install: &mut Option<InstallManagerState>,
    jobs: &mut State,
    key: KeyEvent,
) -> Vec<SideEffect> {
    let Some(i) = install.as_mut() else {
        return Vec::new();
    };

    // 1) Folder browser (install prefix) has focus.
    if let Some(fb) = i.browser.as_mut() {
        match fb.on_key(key.code) {
            FolderOutcome::Chosen(path) => {
                i.prefix = path.to_string_lossy().into_owned();
                i.browser = None;
            }
            FolderOutcome::Cancelled => i.browser = None,
            FolderOutcome::None | FolderOutcome::Navigated => {}
        }
        return Vec::new();
    }

    // 2) Approval modal has focus.
    if let Some(pending) = i.approval.as_mut() {
        let (choice, verdict) = approval_key(key.code, pending.choice);
        pending.choice = choice;
        match verdict {
            Some(ApprovalVerdict::Approve) => {
                if let Some(pending) = i.approval.take() {
                    return spawn_install(i, jobs, pending.cmd, pending.args);
                }
            }
            Some(ApprovalVerdict::Deny | ApprovalVerdict::Cancel) => i.approval = None,
            None => {}
        }
        return Vec::new();
    }

    // 3) A job is showing in the console.
    if let Some(job_id) = i.active_job.clone() {
        match on_console_key(&job_id, jobs, key) {
            ConsoleOutcome::Cancelled(fx) => return fx,
            ConsoleOutcome::Closed => *install = None,
            ConsoleOutcome::Dismissed => {
                i.active_job = None;
                i.message = None;
            }
            ConsoleOutcome::Unhandled => {}
        }
        return Vec::new();
    }

    // 4) Form editing. Form archetype (like serve_wizard): Esc closes; text
    // fields (Channel/Prefix) capture printable chars including `q` — `q` is not
    // a close key here (Esc is). Non-text fields ignore typed chars.
    match key.code {
        KeyCode::Esc => *install = None,
        KeyCode::Up => i.move_field(-1),
        KeyCode::Down => i.move_field(1),
        KeyCode::Left | KeyCode::Right => i.cycle(),
        KeyCode::Char(' ') if i.current_field() == Field::DryRun => i.cycle(),
        KeyCode::Tab if i.current_field() == Field::Prefix => {
            let start = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
            i.browser = Some(FolderBrowser::new("Pick an install folder", start));
        }
        KeyCode::Enter => {
            if i.current_field() == Field::Launch {
                return request_launch(i, jobs);
            }
            i.move_field(1);
        }
        code => i.edit_text(code),
    }
    Vec::new()
}

/// Validate + run: dry-run spawns straight away (read-only); a real install
/// stages an approval first.
fn request_launch(i: &mut InstallManagerState, jobs: &mut State) -> Vec<SideEffect> {
    let args = match i.build_args() {
        Ok(a) => a,
        Err(msg) => {
            i.message = Some(msg);
            return Vec::new();
        }
    };
    let cmd = resolve_exe();
    if i.dry_run {
        // Read-only plan resolution — no approval.
        i.message = None;
        return spawn_install(i, jobs, cmd, args);
    }
    let request = ApprovalRequest::new(
        "install ROCm SDK".to_string(),
        vec![
            format!("{} {}", exe_label(&cmd), display_args(&args)),
            String::new(),
            "This downloads and installs TheRock ROCm wheels on this machine.".to_string(),
        ],
    );
    i.message = None;
    i.approval = Some(PendingInstall {
        cmd,
        args,
        request,
        choice: ApprovalChoice::default(),
    });
    Vec::new()
}

/// Launch the install job. The id distinguishes dry-run from a real install so
/// the two consoles never collide.
fn spawn_install(
    i: &mut InstallManagerState,
    jobs: &mut State,
    cmd: String,
    args: Vec<String>,
) -> Vec<SideEffect> {
    let id = if i.dry_run {
        "install-sdk-dryrun"
    } else {
        "install-sdk"
    }
    .to_string();
    let fx = jobs.apply(StateEvent::StartJob {
        id: id.clone(),
        cmd,
        args,
    });
    if fx.is_empty() {
        i.message = Some("an install job is already running".to_string());
        return fx;
    }
    i.active_job = Some(id);
    fx
}

/// Render the overlay (form, or browser/approval/console on top).
pub fn draw_install_manager(
    f: &mut Frame,
    area: Rect,
    i: &InstallManagerState,
    _jobs: &State,
    theme: &Theme,
) {
    let inner = panel::bento(
        f,
        area,
        Some("Install — ROCm SDK (TheRock)"),
        BoxRole::Primary,
        false,
        theme,
    );
    if inner.height == 0 {
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(inner);

    let lines: Vec<Line> = FIELDS
        .iter()
        .enumerate()
        .map(|(idx, field)| field_line(*field, idx == i.field, i, theme))
        .collect();
    f.render_widget(Paragraph::new(lines), rows[0]);

    let msg = i.message.as_deref().unwrap_or("");
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            msg.to_string(),
            Style::default().fg(theme.err),
        ))),
        rows[1],
    );

    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            "↑↓ field · ←→ cycle (Format/Mode) · Tab browse (prefix) · Enter next/launch · Esc close",
            Style::default().fg(theme.muted),
        ))),
        rows[2],
    );

    if let Some(fb) = &i.browser {
        draw_folder_browser(f, area, fb, theme);
    }
    if let Some(pending) = &i.approval {
        draw_approval(f, area, &pending.request, pending.choice, theme);
    }
}

fn field_line<'a>(
    field: Field,
    selected: bool,
    i: &'a InstallManagerState,
    theme: &Theme,
) -> Line<'a> {
    let (label, value): (&str, String) = match field {
        Field::Channel => (
            "Channel",
            crate::ui::format::display_or_placeholder(&i.channel, "(e.g. release)"),
        ),
        Field::Format => (
            "Format",
            FORMATS[i.format_idx.min(FORMATS.len() - 1)].to_string(),
        ),
        Field::Prefix => (
            "Folder",
            crate::ui::format::display_or_placeholder(
                &i.prefix,
                "(default managed folder · Tab to browse)",
            ),
        ),
        Field::DryRun => (
            "Mode",
            if i.dry_run {
                "dry-run (read-only)".to_string()
            } else {
                "install (needs approval)".to_string()
            },
        ),
        Field::Launch => ("", String::new()),
    };

    if field == Field::Launch {
        let style = if selected {
            Style::default()
                .bg(theme.ok)
                .fg(theme.bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme.ok)
        };
        let label = if i.dry_run {
            "  [ Resolve plan ]  "
        } else {
            "  [ Install ]  "
        };
        return Line::from(Span::styled(label, style));
    }

    let marker = if selected { "▶ " } else { "  " };
    let label_style = if selected {
        Style::default()
            .fg(theme.accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(theme.muted)
    };
    let value_style = if selected {
        Style::default().fg(theme.fg).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(theme.fg)
    };
    Line::from(vec![
        Span::styled(marker, label_style),
        Span::styled(format!("{label:<8}"), label_style),
        Span::styled(value, value_style),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_support::press as key;
    use crossterm::event::KeyCode;

    #[test]
    fn default_is_dry_run_release_wheel() {
        let i = InstallManagerState::default();
        assert!(i.dry_run);
        assert_eq!(i.channel, "release");
        assert_eq!(FORMATS[i.format_idx], "wheel");
    }

    #[test]
    fn build_args_dry_run_by_default() {
        let i = InstallManagerState::default();
        let args = i.build_args().unwrap();
        assert_eq!(
            args,
            vec![
                "install",
                "sdk",
                "--channel",
                "release",
                "--format",
                "wheel",
                "--dry-run"
            ]
        );
    }

    #[test]
    fn build_args_install_with_prefix_and_tarball() {
        let i = InstallManagerState {
            format_idx: 1, // tarball
            prefix: "/opt/rocm-sdk".into(),
            dry_run: false,
            ..Default::default()
        };
        let args = i.build_args().unwrap();
        assert!(args.windows(2).any(|p| p == ["--format", "tarball"]));
        assert!(args.windows(2).any(|p| p == ["--prefix", "/opt/rocm-sdk"]));
        assert!(!args.contains(&"--dry-run".to_string()));
        // A real (non-dry-run) install must carry
        // --approve-replacing-active-default so the null-stdin dashboard spawn
        // is not refused at the consent prompt. Deliberately not --yes, which
        // would also approve a `sudo` system-package install this spawn has no
        // terminal to answer a password prompt on.
        assert!(args.contains(&"--approve-replacing-active-default".to_string()));
        assert!(!args.contains(&"--yes".to_string()));
        // The console shows the install's own output, which is a short summary
        // unless the install is asked for its details. The dry run needs no
        // flag: `build_args_dry_run_by_default` pins its exact argv.
        assert!(args.contains(&"--verbose".to_string()));
    }

    #[test]
    fn build_args_requires_channel() {
        let i = InstallManagerState {
            channel: "   ".into(),
            ..Default::default()
        };
        assert!(i.build_args().unwrap_err().contains("channel"));
    }

    #[test]
    fn prefix_is_trimmed_before_staging() {
        let i = InstallManagerState {
            prefix: "  /opt/rocm-sdk ".into(),
            ..Default::default()
        };
        let args = i.build_args().unwrap();
        let idx = args.iter().position(|a| a == "--prefix").unwrap();
        assert_eq!(
            args[idx + 1],
            "/opt/rocm-sdk",
            "this prefix is typed as well as browser-filled, so surrounding \
             whitespace is treated as a typo — unlike onboarding's prefix, \
             which the folder browser is the only writer of"
        );
    }

    #[test]
    fn whitespace_only_prefix_stages_no_prefix_flag() {
        let i = InstallManagerState {
            prefix: "   ".into(),
            ..Default::default()
        };
        let args = i.build_args().unwrap();
        assert!(
            !args.iter().any(|a| a == "--prefix"),
            "a blank prefix means 'default managed folder', which the Folder \
             row already renders as its placeholder"
        );
    }

    #[test]
    fn whitespace_only_channel_and_prefix_render_placeholders() {
        use crate::ui::theme::Theme;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(100, 20);
        let mut term = Terminal::new(backend).unwrap();
        let i = InstallManagerState {
            channel: "   ".into(),
            prefix: "   ".into(),
            ..Default::default()
        };
        let jobs = State::default();
        term.draw(|f| draw_install_manager(f, f.area(), &i, &jobs, &theme))
            .unwrap();
        let out: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(
            out.contains("(e.g. release)"),
            "a whitespace-only channel must render the placeholder, not the literal spaces: {out:?}"
        );
        assert!(
            out.contains("default managed folder"),
            "a whitespace-only prefix must render the placeholder, not the literal spaces: {out:?}"
        );
    }

    #[test]
    fn dry_run_launch_is_read_only_no_approval() {
        let mut ins = Some(InstallManagerState::default()); // dry_run = true
        let mut jobs = State::default();
        ins.as_mut().unwrap().field = FIELDS.iter().position(|f| *f == Field::Launch).unwrap();
        let fx = on_key(&mut ins, &mut jobs, key(KeyCode::Enter));
        assert_eq!(fx.len(), 1, "dry-run spawns without approval");
        assert!(ins.as_ref().unwrap().approval.is_none());
        assert_eq!(
            ins.as_ref().unwrap().active_job.as_deref(),
            Some("install-sdk-dryrun")
        );
    }

    #[test]
    fn real_install_is_gated_then_spawns() {
        let mut ins = Some(InstallManagerState::default());
        let mut jobs = State::default();
        ins.as_mut().unwrap().dry_run = false;
        ins.as_mut().unwrap().field = FIELDS.iter().position(|f| *f == Field::Launch).unwrap();
        let fx = on_key(&mut ins, &mut jobs, key(KeyCode::Enter));
        assert!(fx.is_empty(), "install must not run before approval");
        assert!(ins.as_ref().unwrap().approval.is_some());
        assert!(jobs.jobs.is_empty());
        let fx = on_key(&mut ins, &mut jobs, key(KeyCode::Char('y')));
        assert_eq!(fx.len(), 1);
        assert_eq!(
            ins.as_ref().unwrap().active_job.as_deref(),
            Some("install-sdk")
        );
    }

    #[test]
    fn tab_on_prefix_opens_browser() {
        let mut ins = Some(InstallManagerState::default());
        let mut jobs = State::default();
        ins.as_mut().unwrap().field = FIELDS.iter().position(|f| *f == Field::Prefix).unwrap();
        on_key(&mut ins, &mut jobs, key(KeyCode::Tab));
        assert!(ins.as_ref().unwrap().browser.is_some());
        on_key(&mut ins, &mut jobs, key(KeyCode::Esc));
        assert!(ins.as_ref().unwrap().browser.is_none());
        assert!(ins.is_some());
    }

    #[test]
    fn deny_cancels_without_spawning() {
        let mut ins = Some(InstallManagerState::default());
        let mut jobs = State::default();
        ins.as_mut().unwrap().dry_run = false;
        ins.as_mut().unwrap().field = FIELDS.iter().position(|f| *f == Field::Launch).unwrap();
        on_key(&mut ins, &mut jobs, key(KeyCode::Enter));
        let fx = on_key(&mut ins, &mut jobs, key(KeyCode::Char('n')));
        assert!(fx.is_empty());
        assert!(ins.as_ref().unwrap().approval.is_none());
        assert!(jobs.jobs.is_empty());
    }

    #[test]
    fn typing_and_backspace_edit_only_the_focused_text_field() {
        let mut ins = Some(InstallManagerState::default());
        let mut jobs = State::default();
        let at = |f: Field| FIELDS.iter().position(|x| *x == f).unwrap();

        ins.as_mut().unwrap().field = at(Field::Channel);
        on_key(&mut ins, &mut jobs, key(KeyCode::Char('x')));
        assert_eq!(ins.as_ref().unwrap().channel, "releasex");
        on_key(&mut ins, &mut jobs, key(KeyCode::Backspace));
        assert_eq!(ins.as_ref().unwrap().channel, "release");

        ins.as_mut().unwrap().field = at(Field::Prefix);
        on_key(&mut ins, &mut jobs, key(KeyCode::Char('/')));
        on_key(&mut ins, &mut jobs, key(KeyCode::Char('a')));
        on_key(&mut ins, &mut jobs, key(KeyCode::Backspace));
        assert_eq!(ins.as_ref().unwrap().prefix, "/");
        assert_eq!(ins.as_ref().unwrap().channel, "release");

        // A non-text field swallows each key without touching either buffer.
        // Checked after each key alone: a stray append followed by a stray pop
        // would otherwise cancel out.
        ins.as_mut().unwrap().field = at(Field::Format);
        on_key(&mut ins, &mut jobs, key(KeyCode::Char('z')));
        assert_eq!(ins.as_ref().unwrap().channel, "release");
        assert_eq!(ins.as_ref().unwrap().prefix, "/");
        on_key(&mut ins, &mut jobs, key(KeyCode::Backspace));
        assert_eq!(ins.as_ref().unwrap().channel, "release");
        assert_eq!(ins.as_ref().unwrap().prefix, "/");
    }

    #[test]
    fn esc_closes_when_idle() {
        let mut ins = Some(InstallManagerState::default());
        let mut jobs = State::default();
        on_key(&mut ins, &mut jobs, key(KeyCode::Esc));
        assert!(ins.is_none());
    }

    #[test]
    fn relaunch_while_job_running_surfaces_message_not_stale_console() {
        // Mirrors the sibling screens: a StartJob for a still-running id no-ops,
        // so spawn_install must surface a message and NOT set active_job.
        let mut jobs = State::default();
        let launch = FIELDS.iter().position(|f| *f == Field::Launch).unwrap();
        let mut i1 = Some(InstallManagerState::default()); // dry-run
        i1.as_mut().unwrap().field = launch;
        on_key(&mut i1, &mut jobs, key(KeyCode::Enter));
        assert_eq!(
            i1.as_ref().unwrap().active_job.as_deref(),
            Some("install-sdk-dryrun")
        );
        // Fresh overlay, same dry-run while the prior job still runs.
        let mut i2 = Some(InstallManagerState::default());
        i2.as_mut().unwrap().field = launch;
        let fx = on_key(&mut i2, &mut jobs, key(KeyCode::Enter));
        assert!(fx.is_empty(), "no double-spawn for a running id");
        let s = i2.as_ref().unwrap();
        assert!(s.active_job.is_none(), "must not point at the stale job");
        assert!(
            s.message
                .as_deref()
                .unwrap_or("")
                .contains("already running")
        );
        assert_eq!(jobs.jobs.len(), 1);
    }

    #[test]
    fn snapshot_renders_form() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(104, 22);
        let mut term = Terminal::new(backend).unwrap();
        let i = InstallManagerState::default();
        let jobs = State::default();
        term.draw(|f| draw_install_manager(f, f.area(), &i, &jobs, &theme))
            .unwrap();
        let out: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(out.contains("Install"));
        assert!(out.contains("Channel"));
        assert!(out.contains("dry-run"));
        assert!(out.contains("Resolve plan"));
    }
}
