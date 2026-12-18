// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Serve wizard overlay.
//!
//! The headline operational screen: a compact **model-first** form that builds
//! a `rocm serve …` invocation and runs it **through the approval gate and the
//! job-bridge** — never inline, never with a legacy `std::thread::spawn` +
//! `try_recv`. A served model launched here surfaces in the services manager
//! and the dashboard's live `gen_tps`.
//!
//! Progressive disclosure: the default form is Model → `Advanced settings` →
//! Launch. Everything else (engine, device policy, host, port, mode) is
//! automatic and lives behind the inline `Advanced settings` row — expanded in
//! place, never as a second modal. Because the defaults are genuinely
//! automatic, the default invocation is exactly `rocm serve MODEL`: the CLI
//! stays the single resolution authority for engine choice, the GPU-required
//! policy, the loopback host, the port, and managed mode. The default host and port are
//! literal copies of the CLI's, because this crate cannot depend on `rocm-core`; the
//! `rocm` binary's test `dash_serve_wizard_defaults_are_the_cli_defaults` (in `serve_port.rs`)
//! holds them equal.
//!
//! The model field can be typed directly (a recipe name, alias, or path) or
//! filled from the reusable [`FolderBrowser`] for a local model path
//! (`Tab` on the Model field). The approval *decision* is the user's, captured
//! by the render+event seam; the CLI owns the actual launch — the read-only
//! chat invariant is untouched.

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
use crate::ui::job_console::{ConsoleOutcome, cancel_job, console_esc_closes, on_console_key};
use crate::ui::model_picker::{ModelPicker, ModelRecipeSummary, PickerOutcome, draw_model_picker};
use crate::ui::panel::{self, BoxRole};
use crate::ui::theme::Theme;
use crate::ui::widgets::{apply_char_key, apply_char_key_filtered};

/// Engine inventory — index 0 is the automatic choice.
///
/// Automatic emits no `--engine` and lets the CLI resolve one; the rest mirror
/// `apps/rocm` `engine_inventory()`. Kept TUI-local (a stable, small list) so
/// this layer needs no `rocm-core` dep.
pub const ENGINES: &[&str] = &["automatic", "lemonade", "vllm", "aim"];

/// Index into [`ENGINES`] that means "let the CLI decide".
pub const ENGINE_AUTO: usize = 0;

/// The device policy this wizard offers: read-only, GPU-required, automatic.
///
/// ROCm never falls back to CPU, so there is nothing here to choose — omitting
/// `--device` already resolves to `gpu_required` in the CLI.
pub const DEVICE_POLICY: &str = "GPU required (automatic)";

/// Mirrors `rocm-core::DEFAULT_LOCAL_HOST` / `DEFAULT_LOCAL_PORT` (TUI-local to
/// avoid the dep). The default host is omitted from argv; the default port text
/// is only the starting point for a *Custom* port.
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: &str = "11435";

/// The shared phrase for an automatic port; defined in `rocm-dash-core` so the
/// CLI plan output can use it without depending on this TUI module.
pub use rocm_dash_core::AUTO_PORT_NOTE;

/// The exact cross-field guidance for a custom host left on an automatic port.
///
/// Automatic selection is only supported on the canonical loopback host.
pub const CUSTOM_HOST_NEEDS_PORT: &str = "Custom hosts require a custom port; set Port to Custom.";

/// Loopback hosts the CLI accepts without `--allow-public-bind`.
///
/// Dash has no public-bind confirmation or endpoint-key UI, so a public bind
/// must be requested deliberately from the CLI instead.
pub const LOOPBACK_HOSTS: &[&str] = &["127.0.0.1", "localhost", "::1"];

/// The guidance shown when a public / non-loopback host is typed into Dash.
pub const PUBLIC_HOST_NEEDS_CLI: &str = "Dash serves on loopback only; for a public bind run \
     `rocm serve --host … --port … --allow-public-bind` from the CLI.";

/// Whether `host` is one of the exact loopback spellings accepted by the CLI.
///
/// An exact-string allowlist on purpose, and not interchangeable with
/// [`is_loopback_host`](crate::llm::is_loopback_host), which parses the
/// address: this one has to agree with what the CLI itself lets through
/// without `--allow-public-bind`, so widening it here would let the serve form
/// bind a host the CLI would have stopped. The two disagree on `127.0.0.2`,
/// which is a real loopback address and not a spelling the CLI accepts.
#[must_use]
pub fn is_loopback_host(host: &str) -> bool {
    LOOPBACK_HOSTS.contains(&host)
}

/// The form fields. Not every field is visible at once — see
/// [`ServeWizardState::visible_fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Model,
    /// Inline progressive-disclosure row (`Advanced settings ▸/▾`).
    Advanced,
    Engine,
    Device,
    Host,
    Port,
    Mode,
    Launch,
}

/// Full (expanded) field order.
pub const FIELDS: &[Field] = &[
    Field::Model,
    Field::Advanced,
    Field::Engine,
    Field::Device,
    Field::Host,
    Field::Port,
    Field::Mode,
    Field::Launch,
];

/// Collapsed (default) field order — model-first, then disclosure, then launch.
pub const BASIC_FIELDS: &[Field] = &[Field::Model, Field::Advanced, Field::Launch];

/// Port policy: automatic (the CLI leases a free local port) or an explicit
/// custom port typed by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PortMode {
    #[default]
    Auto,
    Custom,
}

/// Inline single-line text editor state for the Host / Custom-port rows.
///
/// On entry the existing value is *selected*: the first printable character
/// replaces it wholesale (the common "retype it" case) while Left/Right,
/// Backspace, and further typing fall back to ordinary cursor editing.
#[derive(Debug, Clone)]
pub struct InlineEditor {
    pub field: Field,
    pub value: String,
    /// Cursor position, in characters, in `0..=value.chars().count()`.
    pub cursor: usize,
    /// Whether the initial value is still fully selected.
    pub selected: bool,
}

impl InlineEditor {
    fn new(field: Field, value: &str) -> Self {
        Self {
            field,
            value: value.to_string(),
            cursor: value.chars().count(),
            selected: true,
        }
    }

    fn len(&self) -> usize {
        self.value.chars().count()
    }

    fn byte_at(&self, cursor: usize) -> usize {
        self.value
            .char_indices()
            .nth(cursor)
            .map_or(self.value.len(), |(b, _)| b)
    }

    fn insert(&mut self, c: char) {
        if self.selected {
            self.value.clear();
            self.cursor = 0;
            self.selected = false;
        }
        let at = self.byte_at(self.cursor);
        self.value.insert(at, c);
        self.cursor += 1;
    }

    fn backspace(&mut self) {
        if self.selected {
            self.value.clear();
            self.cursor = 0;
            self.selected = false;
            return;
        }
        if self.cursor == 0 {
            return;
        }
        let from = self.byte_at(self.cursor - 1);
        let to = self.byte_at(self.cursor);
        self.value.replace_range(from..to, "");
        self.cursor -= 1;
    }

    /// Edit through the shared append-only text-field helper (digits only):
    /// the Port field has no use for a cursor, so it reuses
    /// [`apply_char_key_filtered`] instead of the cursor editing above. A
    /// rejected char leaves the initial selection intact.
    fn edit_append_only(&mut self, key: KeyCode) {
        if matches!(key, KeyCode::Char(c) if !c.is_ascii_digit()) {
            return;
        }
        if self.selected {
            self.value.clear();
            self.selected = false;
        }
        apply_char_key_filtered(&mut self.value, key, |c| c.is_ascii_digit());
        self.cursor = self.len();
    }

    fn move_cursor(&mut self, delta: isize) {
        self.selected = false;
        let max = self.len().cast_signed();
        self.cursor = (self.cursor.cast_signed() + delta).clamp(0, max) as usize;
    }
}

/// An approved-but-not-yet-launched serve invocation.
#[derive(Debug, Clone)]
pub struct PendingServe {
    /// Resolved `rocm` binary path (captured at approval time so a later
    /// `current_exe()` failure can't silently drop an approved launch).
    pub cmd: String,
    /// The argv after the binary (`["serve", model, …]`).
    pub args: Vec<String>,
    pub request: ApprovalRequest,
    pub choice: ApprovalChoice,
}

/// Overlay state. `None` on `AppState` means the wizard is closed.
#[derive(Debug, Clone)]
pub struct ServeWizardState {
    /// Index into [`ServeWizardState::visible_fields`].
    pub field: usize,
    pub model: String,
    pub engine_idx: usize,
    pub host: String,
    pub port_mode: PortMode,
    /// The custom port text (only meaningful when `port_mode` is `Custom`).
    pub port: String,
    pub managed: bool,
    /// Whether the inline `Advanced settings` rows are showing.
    pub advanced_expanded: bool,
    /// Inline text editor; `Some` while editing Host or the custom port.
    pub editor: Option<InlineEditor>,
    /// Local-path picker (Wave-0 primitive); `Some` while browsing.
    pub browser: Option<FolderBrowser>,
    /// Model-recipe picker sub-step; `Some` while choosing a recipe.
    pub picker: Option<ModelPicker>,
    /// Approval modal; `Some` while a launch is gated.
    pub approval: Option<PendingServe>,
    /// Confirmation modal shown when the user tries to leave a running serve
    /// console, to avoid hiding startup failures by accident.
    pub detach_confirm: Option<ApprovalChoice>,
    /// In-flight (or just-finished) launch job id.
    pub active_job: Option<String>,
    /// Transient validation message (e.g. empty model / bad port).
    pub message: Option<String>,
    /// True when this wizard is the single overlay of a FOCUSED HOST (bare
    /// `rocm` → "Serve a model", `app::focus`), which — unlike the dashboard —
    /// has no background: closing the overlay returns from `event_loop` and
    /// drops the window's own tokio runtime. Two things depend on it, and only
    /// these two: what [`detach_running_request`] says leaving does, and
    /// whether approving that question stops the launch job on the way out.
    /// The dashboard builds the wizard with [`Default`], so it stays `false`
    /// there and nothing about the dashboard's behaviour changes.
    pub focused_host: bool,
    /// Engines from [`ENGINES`] this host has no adapter for, each with the
    /// reason, as `(engine, reason)`.
    ///
    /// The bin fills this from the same platform gate `rocm serve` enforces, so
    /// the wizard cannot offer an engine the launch would then refuse. Empty —
    /// the default — means every engine is available, which is the case on
    /// Linux and the behaviour every caller had before this existed.
    pub unavailable_engines: Vec<(String, String)>,
}

impl Default for ServeWizardState {
    fn default() -> Self {
        Self {
            field: 0,
            model: String::new(),
            engine_idx: ENGINE_AUTO,
            host: DEFAULT_HOST.to_string(),
            port_mode: PortMode::Auto,
            port: DEFAULT_PORT.to_string(),
            managed: true,
            advanced_expanded: false,
            editor: None,
            browser: None,
            picker: None,
            approval: None,
            detach_confirm: None,
            active_job: None,
            message: None,
            focused_host: false,
            unavailable_engines: Vec::new(),
        }
    }
}

impl ServeWizardState {
    /// The wizard as a focused host's single overlay (`app::focus`'s
    /// `Focus::Serve`, opened by bare `rocm` → "Serve a model").
    ///
    /// Identical to [`Default`] except for [`Self::focused_host`]: that window
    /// has no background, so leaving a still-starting launch stops it instead
    /// of backgrounding it, and the leave confirmation says so.
    #[must_use]
    pub fn focused_host() -> Self {
        Self {
            focused_host: true,
            ..Self::default()
        }
    }

    /// The rows the user can actually see and reach right now.
    #[must_use]
    pub const fn visible_fields(&self) -> &'static [Field] {
        if self.advanced_expanded {
            FIELDS
        } else {
            BASIC_FIELDS
        }
    }

    /// The focused row (clamped — collapsing can never strand focus).
    #[must_use]
    pub fn current_field(&self) -> Field {
        let vis = self.visible_fields();
        vis[self.field.min(vis.len() - 1)]
    }

    fn move_field(&mut self, delta: isize) {
        let vis = self.visible_fields();
        let cur = self.field.min(vis.len() - 1);
        let max = vis.len().cast_signed() - 1;
        self.field = (cur.cast_signed() + delta).clamp(0, max) as usize;
    }

    /// Focus the given field, expanding Advanced when it is hidden.
    fn focus(&mut self, field: Field) {
        if !self.visible_fields().contains(&field) {
            self.advanced_expanded = true;
        }
        if let Some(idx) = self.visible_fields().iter().position(|f| *f == field) {
            self.field = idx;
        }
    }

    fn cycle(&mut self, delta: isize) {
        let touched = self.current_field();
        match touched {
            // Advanced is a choice row too: ← collapses, → expands. Only
            // reachable while Advanced owns focus, and Advanced sits at the
            // same index in both orders, so focus is preserved either way.
            Field::Advanced => self.advanced_expanded = delta > 0,
            Field::Engine => self.engine_idx = cycle_idx(self.engine_idx, ENGINES.len(), delta),
            Field::Port => {
                self.port_mode = match self.port_mode {
                    PortMode::Auto => PortMode::Custom,
                    PortMode::Custom => PortMode::Auto,
                };
            }
            Field::Mode => self.managed = !self.managed,
            _ => {}
        }
        // Cycling Port back to Custom can fix the exact complaint an outstanding
        // message is naming (e.g. "set Port to Custom"); without this, that
        // message would sit on screen after the toggle that resolved it.
        restate_or_clear(self, touched);
    }

    /// Direct typing only applies to the Model row; Host and the custom port
    /// are edited through the explicit inline editor.
    fn edit_text(&mut self, code: KeyCode) {
        if self.current_field() == Field::Model {
            apply_char_key(&mut self.model, code);
        }
    }

    /// Whether any advanced setting deviates from the automatic defaults.
    #[must_use]
    pub fn is_customized(&self) -> bool {
        self.engine_idx != ENGINE_AUTO
            || self.host.trim() != DEFAULT_HOST
            || self.port_mode != PortMode::Auto
            || !self.managed
    }

    /// The `Advanced settings` summary text — the one place a *collapsed* form
    /// still tells the truth about overrides, including a broken hidden one.
    #[must_use]
    pub fn advanced_summary(&self) -> &'static str {
        if !self.is_customized() {
            return "Automatic";
        }
        match self.validate_advanced() {
            Err((Field::Engine, _)) => "Customized · engine needs attention",
            Err((Field::Port, _)) => "Customized · port needs attention",
            Err((Field::Host, _)) => "Customized · host needs attention",
            _ => "Customized",
        }
    }

    /// The engine currently chosen, or `None` while it is automatic (where the
    /// CLI picks, and only ever picks one this host can run).
    #[must_use]
    pub fn chosen_engine(&self) -> Option<&'static str> {
        (self.engine_idx != ENGINE_AUTO).then(|| ENGINES[self.engine_idx.min(ENGINES.len() - 1)])
    }

    /// Why this host cannot serve on the chosen engine; `None` when it can.
    #[must_use]
    pub fn chosen_engine_unavailable(&self) -> Option<&str> {
        let chosen = self.chosen_engine()?;
        self.unavailable_engines
            .iter()
            .find(|(engine, _)| engine.eq_ignore_ascii_case(chosen))
            .map(|(_, reason)| reason.as_str())
    }

    /// Validate the whole form. On success returns the concrete port to emit
    /// (`None` for automatic); on failure the offending field plus a plain fix.
    fn validate(&self) -> Result<Option<u16>, (Field, String)> {
        if self.model.trim().is_empty() {
            return Err((Field::Model, "model is required".to_string()));
        }
        self.validate_advanced()
    }

    /// The host/port half of [`Self::validate`], independent of the model, so
    /// the collapsed summary can report a broken hidden override on its own.
    fn validate_advanced(&self) -> Result<Option<u16>, (Field, String)> {
        // Refuse an engine this host has no adapter for before anything else:
        // the CLI would refuse the launch anyway, and finding that out after
        // the approval gate is the whole complaint. An automatic engine never
        // lands here — the CLI resolves that one, and only to something it can
        // actually run.
        if let Some(reason) = self.chosen_engine_unavailable() {
            return Err((Field::Engine, reason.to_owned()));
        }
        let host = self.host.trim();
        if host.is_empty() {
            return Err((
                Field::Host,
                format!("host is required; type an address or restore {DEFAULT_HOST}"),
            ));
        }
        // Dash has no `--allow-public-bind` confirmation and no endpoint-key
        // UI, so it must never stage a public bind — even with an explicit
        // port. That deliberate step belongs to the CLI. Checked before the
        // auto-port rule below: a public host is refused outright regardless
        // of port mode, so its error must name that, not dead-end the user
        // into switching to a custom port that would be refused anyway.
        if !is_loopback_host(host) {
            return Err((Field::Host, PUBLIC_HOST_NEEDS_CLI.to_string()));
        }
        // Automatic port selection is only supported on the canonical loopback
        // host — anything else must name its own port. Never invent one.
        if host != DEFAULT_HOST && self.port_mode == PortMode::Auto {
            return Err((Field::Port, CUSTOM_HOST_NEEDS_PORT.to_string()));
        }
        if self.port_mode == PortMode::Custom {
            let Some(port) = parse_port(&self.port) else {
                let shown = self.port.trim();
                return Err((
                    Field::Port,
                    format!("port `{shown}` is not a valid 1-65535 value"),
                ));
            };
            return Ok(Some(port));
        }
        Ok(None)
    }

    /// Build the `rocm` argv for the current form, or the offending field and
    /// an error message. Only explicit overrides are emitted: the automatic
    /// form is exactly `serve MODEL`.
    fn build_args(&self) -> Result<Vec<String>, (Field, String)> {
        let port = self.validate()?;
        let model = self.model.trim();
        let mut args = vec!["serve".to_string(), model.to_string()];
        // Automatic engine → the CLI resolves it, and no `--engine` is emitted.
        // Same definition the host gate asks, so the engine that reaches argv
        // is exactly the one that was checked against this host.
        if let Some(engine) = self.chosen_engine() {
            args.push("--engine".to_string());
            args.push(engine.to_string());
        }
        // Device policy is automatic and GPU-required; omitting `--device`
        // already means `gpu_required` in the CLI.
        let host = self.host.trim();
        if host != DEFAULT_HOST {
            args.push("--host".to_string());
            args.push(host.to_string());
        }
        if let Some(port) = port {
            args.push("--port".to_string());
            args.push(port.to_string());
        }
        // Managed (the default) hands supervision to the daemon → it shows up
        // in the services manager + dashboard gen_tps, and needs no flag.
        if !self.managed {
            args.push("--foreground".to_string());
        }
        Ok(args)
    }
}

/// Parse a custom port: digits only, 1–65535. `0` parses as `u16` but is not a
/// bindable listen port, so it is rejected here rather than downstream.
fn parse_port(raw: &str) -> Option<u16> {
    match raw.trim().parse::<u16>() {
        Ok(p) if p > 0 => Some(p),
        _ => None,
    }
}

const fn cycle_idx(cur: usize, len: usize, delta: isize) -> usize {
    if len == 0 {
        return 0;
    }
    let n = len.cast_signed();
    (((cur.cast_signed() + delta) % n + n) % n) as usize
}

/// Handle a key while the wizard is open.
///
/// Mirrors the services-manager seam: mutates the overlay + job model in place and returns reducer side effects
/// (e.g. `SpawnJob`) for the event loop to drive through the job-bridge.
pub fn on_key(
    wizard: &mut Option<ServeWizardState>,
    jobs: &mut State,
    recipes: &[ModelRecipeSummary],
    key: KeyEvent,
) -> Vec<SideEffect> {
    let Some(w) = wizard.as_mut() else {
        return Vec::new();
    };

    // 1) Model-recipe picker sub-step has focus.
    if let Some(picker) = w.picker.as_mut() {
        match picker.on_key(key.code, recipes) {
            PickerOutcome::Chosen(summary) => {
                // Only the model is filled. A recipe's preferred engine is NOT
                // forced onto the form: the CLI stays the resolution authority
                // and the wizard keeps emitting an automatic engine.
                w.model = summary.id;
                w.picker = None;
                // Leaving an earlier refusal up would have the form complain
                // about a recipe the user has already moved off.
                w.message = None;
            }
            // Keep the picker open so the user can choose something else, and
            // say why rather than letting Enter look broken.
            PickerOutcome::Unavailable(reason) => w.message = Some(reason),
            PickerOutcome::Cancelled => {
                w.picker = None;
                w.message = None;
            }
            PickerOutcome::None => {}
        }
        return Vec::new();
    }

    // 2) Folder browser (local model path) has focus.
    if let Some(fb) = w.browser.as_mut() {
        match fb.on_key(key.code) {
            FolderOutcome::Chosen(path) => {
                w.model = path.to_string_lossy().into_owned();
                w.browser = None;
            }
            FolderOutcome::Cancelled => w.browser = None,
            FolderOutcome::None | FolderOutcome::Navigated => {}
        }
        return Vec::new();
    }

    // 3) Approval modal has focus.
    if let Some(pending) = w.approval.as_mut() {
        let (choice, verdict) = approval_key(key.code, pending.choice);
        pending.choice = choice;
        match verdict {
            Some(ApprovalVerdict::Approve) => {
                if let Some(pending) = w.approval.take() {
                    return spawn_serve(w, jobs, pending);
                }
            }
            Some(ApprovalVerdict::Deny | ApprovalVerdict::Cancel) => w.approval = None,
            None => {}
        }
        return Vec::new();
    }

    // 3b) Running-console detach confirmation has focus.
    if let Some(choice) = w.detach_confirm {
        let (choice, verdict) = approval_key(key.code, choice);
        w.detach_confirm = Some(choice);
        match verdict {
            Some(ApprovalVerdict::Approve) => {
                // Nulling the wizard is what leaves. In the dashboard that is
                // all it means: the app survives and the job keeps streaming
                // into the background, exactly as the modal promised. In a
                // focused host the same assignment trips
                // `AppState::focused_should_exit`, returns from `event_loop`
                // and drops the window's runtime — so the launch ends either
                // way, and the only question is whether it ends explicitly or
                // by `kill_on_drop` after the fact. Stop it through the same
                // seam `Ctrl+C` uses, so there is one teardown for a console
                // job rather than a second, implicit one here.
                let fx = match (w.focused_host, w.active_job.as_deref()) {
                    (true, Some(job_id)) => cancel_job(job_id, jobs),
                    _ => Vec::new(),
                };
                *wizard = None;
                return fx;
            }
            Some(ApprovalVerdict::Deny | ApprovalVerdict::Cancel) => w.detach_confirm = None,
            None => {}
        }
        return Vec::new();
    }

    // 4) A launch job is showing in the console.
    if let Some(job_id) = w.active_job.clone() {
        // The same predicate `AppState::console_exit` reports to the footer and
        // to the console's own hint, so neither can advertise a plain "close"
        // while this branch would raise the confirmation instead.
        let running = console_esc_closes(jobs.job(&job_id));
        match on_console_key(&job_id, jobs, key) {
            ConsoleOutcome::Cancelled(fx) => return fx,
            ConsoleOutcome::Closed => {
                if running {
                    // Leaving while startup is still in progress can hide a
                    // near-immediate failure. Make this explicit. This is the
                    // one `ConsoleExit::Confirmed` owner in the crate.
                    w.detach_confirm = Some(ApprovalChoice::Deny);
                } else {
                    *wizard = None;
                }
            }
            ConsoleOutcome::Dismissed => w.active_job = None,
            ConsoleOutcome::Unhandled => {}
        }
        return Vec::new();
    }

    // 5) Inline text editor (Host / custom Port) owns the keyboard. It is not a
    //    modal: the form stays painted underneath, and form navigation keys
    //    cannot reach hidden rows from here.
    if w.editor.is_some() {
        editor_key(w, key.code);
        return Vec::new();
    }

    // 6) Form editing.
    match key.code {
        KeyCode::Esc => *wizard = None,
        KeyCode::Up => w.move_field(-1),
        KeyCode::Down => w.move_field(1),
        KeyCode::Left => w.cycle(-1),
        KeyCode::Right => w.cycle(1),
        KeyCode::Char(' ') if w.current_field() == Field::Mode => w.cycle(1),
        KeyCode::Char(' ') if w.current_field() == Field::Advanced => {
            w.advanced_expanded = !w.advanced_expanded;
        }
        // Tab on the Model field opens the local-path picker (Wave-0 primitive).
        KeyCode::Tab if w.current_field() == Field::Model => {
            let start = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
            w.browser = Some(FolderBrowser::new("Pick a local model path", start));
        }
        KeyCode::Enter => match w.current_field() {
            Field::Launch => request_launch(w),
            // Expand/collapse only ever happens while Advanced owns focus, so
            // focus lands back on Advanced in both directions.
            Field::Advanced => w.advanced_expanded = !w.advanced_expanded,
            Field::Host => w.editor = Some(InlineEditor::new(Field::Host, &w.host)),
            Field::Port if w.port_mode == PortMode::Custom => {
                w.editor = Some(InlineEditor::new(Field::Port, &w.port));
            }
            Field::Model if !recipes.is_empty() => {
                // On the Model field, Enter opens the recipe picker (the
                // model_picker sub-step); free-text typing + Tab-browse remain.
                // Seed the filter with anything already typed so the picker
                // opens pre-narrowed (e.g. typed "qwen" → Qwen recipes).
                w.picker = Some(ModelPicker {
                    query: w.model.trim().to_string(),
                    selected: 0,
                });
            }
            _ => w.move_field(1),
        },
        code => w.edit_text(code),
    }
    Vec::new()
}

/// Drive the inline editor. Enter accepts, Escape discards, and nothing here
/// can open another overlay.
fn editor_key(w: &mut ServeWizardState, code: KeyCode) {
    if w.editor.is_none() {
        return;
    }
    match code {
        KeyCode::Esc => {
            // The form's host/port are only written on Enter, so discarding
            // the editor here never mutates them.
            w.editor = None;
            // Keep the complaint only while it is still true; a different one
            // (about a field this Esc never touched) is cleared, not surfaced
            // or focused. `request_launch` still reports it on launch.
            if let Some(current) = w.message.take()
                && w.validate().is_err_and(|(_, msg)| msg == current)
            {
                w.message = Some(current);
            }
        }
        // The Port field is append-only (see the `Char`/`Backspace` arms), so
        // there is no cursor to move there.
        KeyCode::Left | KeyCode::Right
            if w.editor.as_ref().is_some_and(|e| e.field == Field::Host) =>
        {
            let delta = if code == KeyCode::Left { -1 } else { 1 };
            if let Some(ed) = w.editor.as_mut() {
                ed.move_cursor(delta);
            }
        }
        KeyCode::Backspace => {
            if let Some(ed) = w.editor.as_mut() {
                if ed.field == Field::Port {
                    ed.edit_append_only(code);
                } else {
                    ed.backspace();
                }
            }
        }
        KeyCode::Enter => {
            let Some((field, value)) = w.editor.as_ref().map(|e| (e.field, e.value.clone())) else {
                return;
            };
            match field {
                Field::Host => {
                    let trimmed = value.trim();
                    if trimmed.is_empty() {
                        // Keep the editor open with a plain fix rather than
                        // silently accepting an unusable host. Esc discards
                        // the edit and leaves `w.host` as it was before this
                        // edit started, which is not always `DEFAULT_HOST` —
                        // the user may be re-editing an already-custom host.
                        // Name the value Esc actually restores, not a
                        // hardcoded default that may not match it.
                        let current_host = w.host.clone();
                        w.message = Some(format!(
                            "host cannot be empty; type an address or press Esc to restore {current_host}"
                        ));
                        return;
                    }
                    w.host = trimmed.to_string();
                }
                Field::Port => {
                    if value.trim().is_empty() {
                        // Mirror the Host rule: an empty custom port is not a
                        // value, so keep the editor open with a plain fix.
                        w.message = Some(
                            "port cannot be empty; type a 1-65535 value or press Esc to cancel"
                                .to_string(),
                        );
                        return;
                    }
                    // Digits-only is enforced on input; range validation happens
                    // at review time so an in-progress value stays visible.
                    w.port = value;
                }
                _ => {}
            }
            restate_or_clear(w, field);
            w.editor = None;
        }
        KeyCode::Char(c) => {
            if let Some(ed) = w.editor.as_mut() {
                if ed.field == Field::Port {
                    ed.edit_append_only(code);
                } else {
                    ed.insert(c);
                }
            }
        }
        _ => {}
    }
}

/// An actual edit to `touched` (a committed Enter, or a Port-mode cycle) can
/// only confirm or deny a complaint about `touched` itself. A complaint about
/// some other, untouched field would be a surprise the user never triggered
/// (e.g. fixing a blank host surfacing "model is required"), so clear it
/// silently instead; `request_launch` still surfaces it if they try to launch.
fn restate_or_clear(w: &mut ServeWizardState, touched: Field) {
    if w.message.is_some() {
        w.message = match w.validate() {
            Ok(_) => None,
            Err((field, msg)) if field == touched => Some(msg),
            Err(_) => None,
        };
    }
}

/// Validate the form and stage an approval (no job runs until approved).
fn request_launch(w: &mut ServeWizardState) {
    match w.build_args() {
        Ok(args) => {
            let cmd = resolve_exe();
            let cmdline = format!("{} {}", exe_label(&cmd), display_args(&args));
            let mut body = vec![
                cmdline,
                String::new(),
                "This launches a local model server through the ROCm CLI.".to_string(),
            ];
            // Only claim an automatic port once the combination is valid — the
            // concrete endpoint is printed by the CLI after it leases one.
            if w.port_mode == PortMode::Auto {
                body.push(AUTO_PORT_NOTE.to_string());
            }
            body.push(if w.managed {
                "Managed: it will appear in the services manager and dashboard.".to_string()
            } else {
                "Foreground: it runs in this job console until stopped.".to_string()
            });
            let request = ApprovalRequest::new(format!("serve “{}”", w.model.trim()), body);
            w.message = None;
            w.approval = Some(PendingServe {
                cmd,
                args,
                request,
                choice: ApprovalChoice::default(),
            });
        }
        Err((field, msg)) => {
            // Move focus to the problem — expanding Advanced when the offending
            // row is hidden — so the fix is always visible, never guessed at.
            w.focus(field);
            w.message = Some(msg);
        }
    }
}

/// Launch the approved serve invocation as a background job.
fn spawn_serve(
    w: &mut ServeWizardState,
    jobs: &mut State,
    pending: PendingServe,
) -> Vec<SideEffect> {
    // A stable id keyed by the model so re-launches replace the prior console.
    let model_key: String = w
        .model
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let id = format!("serve-{model_key}");
    let fx = jobs.apply(StateEvent::StartJob {
        id: id.clone(),
        cmd: pending.cmd,
        args: pending.args,
    });
    // The reducer is idempotent: a `StartJob` for an id that is already running
    // (not terminal) no-ops and returns no effects. If that happens, do NOT
    // point `active_job` at the stale job and claim success — surface it and
    // leave the form so the user can wait, cancel, or rename.
    if fx.is_empty() {
        w.message = Some(format!("a job for “{}” is already running", w.model.trim()));
        return fx;
    }
    w.active_job = Some(id);
    fx
}

/// The detach-confirm modal's question and reasons.
///
/// The model name is only named when there is one: the form can be left blank
/// while a prior launch is still running, and `for  ?` reads as a bug.
///
/// `focused_host` picks which of two genuinely different outcomes is described
/// (see [`ServeWizardState::focused_host`]). In the dashboard, approving really
/// does just leave the screen and the job keeps streaming in the background. In
/// a focused host there is no background to leave it in: approving ends the
/// launch job. Wording the second case like the first would be the modal
/// promising behaviour the window cannot deliver — the user would approve
/// "leave this screen now" and get a stopped launch.
fn detach_running_request(model: &str, focused_host: bool) -> ApprovalRequest {
    let question = if model.is_empty() {
        "leave the running serve?".to_string()
    } else {
        format!("leave running serve for {model}?")
    };
    let mut body = vec!["The serve job is still running or starting.".to_string()];
    if focused_host {
        body.push(
            "This window has no background: leaving STOPS this launch and its startup watch."
                .to_string(),
        );
        // Honest about what leaving does NOT undo: a managed launch spawns its
        // engine session-detached (`service_launch::spawn`), so a server that
        // already came up outlives this window and keeps its port and GPU.
        body.push(
            "A managed server that already started keeps running — check `rocm services`."
                .to_string(),
        );
        body.push("Approve: stop this launch and return to the menu.".to_string());
    } else {
        body.push(
            "Leaving now can hide a startup failure until you check services/logs later."
                .to_string(),
        );
        body.push("Approve: leave this screen now.".to_string());
    }
    body.push("Deny: keep watching the live startup console.".to_string());
    ApprovalRequest::new(question, body)
}

/// Render the overlay: always the static form, then any open modal over it.
///
/// The picker, folder browser, approval and detach-confirm modals are layered
/// on top of the form, not chosen instead of it — so whichever one is open, the
/// form is what the user sees behind it. Never the job console: `_jobs` is
/// unused because the shared console is drawn one level up, in
/// `ui::draw_active_manager`, which returns before reaching this function.
pub fn draw_serve_wizard(
    f: &mut Frame,
    area: Rect,
    w: &ServeWizardState,
    _jobs: &State,
    recipes: &[ModelRecipeSummary],
    theme: &Theme,
) {
    let inner = panel::bento(
        f,
        area,
        Some("Serve a model"),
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

    let has_recipes = !recipes.is_empty();
    let vis = w.visible_fields();
    let focused = w.field.min(vis.len() - 1);
    let lines: Vec<Line> = vis
        .iter()
        .enumerate()
        .map(|(i, field)| field_line(*field, i == focused, w, has_recipes, theme))
        .collect();
    f.render_widget(Paragraph::new(lines), rows[0]);

    let msg = w.message.as_deref().unwrap_or("");
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            msg.to_string(),
            Style::default().fg(theme.err),
        ))),
        rows[1],
    );

    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            footer_hint(w, has_recipes),
            Style::default().fg(theme.muted),
        ))),
        rows[2],
    );

    // Picker / folder browser / approval sit on top of the form when active.
    if let Some(picker) = &w.picker {
        draw_model_picker(f, area, picker, recipes, theme);
    }
    if let Some(fb) = &w.browser {
        draw_folder_browser(f, area, fb, theme);
    }
    if let Some(pending) = &w.approval {
        draw_approval(f, area, &pending.request, pending.choice, theme);
    }
    if let Some(choice) = w.detach_confirm {
        draw_approval(
            f,
            area,
            &detach_running_request(w.model.trim(), w.focused_host),
            choice,
            theme,
        );
    }
}

/// Footer help, derived from focus and edit state. Every hint names the row's
/// role in words (`choice`, `editable`, `read only`) so meaning never depends
/// on colour or glyphs alone.
fn footer_hint(w: &ServeWizardState, has_recipes: bool) -> &'static str {
    if let Some(ed) = &w.editor {
        return match ed.field {
            Field::Port => {
                "editing port · ←→ cursor · Backspace delete · Enter accept · Esc cancel"
            }
            _ => "editing host · ←→ cursor · Backspace delete · Enter accept · Esc cancel",
        };
    }
    match w.current_field() {
        Field::Model if has_recipes => {
            "editable · Enter pick a recipe · type a name · Tab browse a path · Esc close"
        }
        Field::Model => "editable · type a name or path · Tab browse a path · Esc close",
        Field::Advanced if w.advanced_expanded => {
            "Enter or ← collapse advanced settings · defaults stay automatic"
        }
        Field::Advanced => "Enter or → expand advanced settings · defaults stay automatic",
        Field::Engine => "choice · ←→ pick an engine · automatic lets the CLI decide",
        Field::Device => "read only · GPU required · ROCm never falls back to CPU",
        Field::Host => "editable · Enter to edit the host · loopback only in Dash",
        Field::Port if w.port_mode == PortMode::Custom => {
            "choice · ←→ back to automatic · Enter to edit the port"
        }
        Field::Port => "choice · ←→ switch to custom · automatic picks a free local port",
        Field::Mode => "choice · ←→ managed or foreground",
        Field::Launch => "Enter to review the exact command · nothing runs before you approve",
    }
}

/// Render one row. Choice values carry chevrons, editable values brackets, and
/// the automatic device policy is plain read-only text.
fn field_line<'a>(
    field: Field,
    selected: bool,
    w: &'a ServeWizardState,
    has_recipes: bool,
    theme: &Theme,
) -> Line<'a> {
    if field == Field::Launch {
        let style = if selected {
            Style::default()
                .bg(theme.ok)
                .fg(theme.bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme.ok)
        };
        return Line::from(Span::styled("  [ Launch ]  ", style));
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

    if field == Field::Advanced {
        let chevron = if w.advanced_expanded { "▾" } else { "▸" };
        return Line::from(vec![
            Span::styled(marker, label_style),
            Span::styled("Advanced settings ", label_style),
            Span::styled(chevron, label_style),
            Span::styled(format!(" {}", w.advanced_summary()), value_style),
        ]);
    }

    let model_placeholder = if has_recipes {
        "(Enter to pick a recipe · type a name · Tab to browse)"
    } else {
        "(type a name / path, or Tab to browse)"
    };

    let label = match field {
        Field::Model => "Model",
        Field::Engine => "Engine",
        Field::Device => "Device",
        Field::Host => "Host",
        Field::Port => "Port",
        Field::Mode => "Mode",
        Field::Advanced | Field::Launch => unreachable!(),
    };

    let mut spans = vec![
        Span::styled(marker, label_style),
        Span::styled(format!("{label:<8}"), label_style),
    ];

    // The editor, when open, replaces its own row's value with a live caret.
    let editing = w.editor.as_ref().filter(|e| e.field == field);

    match field {
        Field::Model => spans.push(Span::styled(
            bracketed(&w.model, model_placeholder),
            value_style,
        )),
        Field::Engine => {
            spans.push(Span::styled(
                chevroned(ENGINES[w.engine_idx.min(ENGINES.len() - 1)]),
                value_style,
            ));
            // The engine stays selectable so the user can read why this host
            // refuses it, and so cycling past it still works; Launch is what
            // actually refuses.
            if let Some(reason) = w.chosen_engine_unavailable() {
                spans.push(Span::styled(
                    format!("  unavailable: {reason}"),
                    Style::default().fg(theme.muted),
                ));
            }
        }
        // Read-only: no chevrons, no brackets — nothing to change here.
        Field::Device => spans.push(Span::styled(DEVICE_POLICY, value_style)),
        Field::Host => {
            if let Some(ed) = editing {
                spans.extend(editor_spans(ed, value_style, theme));
            } else {
                spans.push(Span::styled(bracketed(&w.host, "(unset)"), value_style));
            }
        }
        Field::Port => {
            let mode = match w.port_mode {
                PortMode::Auto => "automatic",
                PortMode::Custom => "custom",
            };
            spans.push(Span::styled(chevroned(mode), value_style));
            if w.port_mode == PortMode::Custom {
                spans.push(Span::styled("  ", value_style));
                if let Some(ed) = editing {
                    spans.extend(editor_spans(ed, value_style, theme));
                } else {
                    spans.push(Span::styled(bracketed(&w.port, "(unset)"), value_style));
                }
            }
        }
        Field::Mode => spans.push(Span::styled(
            chevroned(if w.managed { "managed" } else { "foreground" }),
            value_style,
        )),
        Field::Advanced | Field::Launch => unreachable!(),
    }

    Line::from(spans)
}

/// Editable value with a visible caret (and a reversed run while the initial
/// value is still selected), rendered so the text stays contiguous.
fn editor_spans<'a>(ed: &'a InlineEditor, base: Style, theme: &Theme) -> Vec<Span<'a>> {
    let caret = Style::default()
        .bg(theme.accent)
        .fg(theme.bg)
        .add_modifier(Modifier::BOLD);
    let mut spans = vec![Span::styled("[", base)];
    if ed.selected && !ed.value.is_empty() {
        spans.push(Span::styled(ed.value.as_str(), caret));
    } else {
        let chars: Vec<char> = ed.value.chars().collect();
        let cut = ed.cursor.min(chars.len());
        let before: String = chars[..cut].iter().collect();
        if !before.is_empty() {
            spans.push(Span::styled(before, base));
        }
        if cut < chars.len() {
            spans.push(Span::styled(chars[cut].to_string(), caret));
            let after: String = chars[cut + 1..].iter().collect();
            if !after.is_empty() {
                spans.push(Span::styled(after, base));
            }
        } else {
            spans.push(Span::styled(" ", caret));
        }
    }
    spans.push(Span::styled("]", base));
    spans
}

fn bracketed(v: &str, placeholder: &'static str) -> String {
    if v.is_empty() {
        placeholder.to_string()
    } else {
        format!("[{v}]")
    }
}

fn chevroned(v: &str) -> String {
    format!("‹ {v} ›")
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_support::press as key;
    use crossterm::event::{KeyCode, KeyEvent};

    fn typed(s: &str) -> Vec<KeyEvent> {
        s.chars().map(|c| key(KeyCode::Char(c))).collect()
    }

    fn feed(wiz: &mut Option<ServeWizardState>, jobs: &mut State, keys: &[KeyCode]) {
        for c in keys {
            on_key(wiz, jobs, &[], key(*c));
        }
    }

    /// Put focus on a row, expanding Advanced when that row is hidden.
    fn focus_field(w: &mut ServeWizardState, field: Field) {
        w.focus(field);
    }

    #[test]
    fn cycle_idx_wraps_both_directions() {
        assert_eq!(cycle_idx(0, 3, -1), 2);
        assert_eq!(cycle_idx(2, 3, 1), 0);
        assert_eq!(cycle_idx(0, 0, 1), 0);
    }

    // ---------------------------------------------------------------- defaults

    #[test]
    fn default_form_is_fully_automatic_and_collapsed() {
        let w = ServeWizardState::default();
        assert!(!w.advanced_expanded);
        assert_eq!(w.visible_fields(), BASIC_FIELDS);
        assert_eq!(w.engine_idx, ENGINE_AUTO);
        assert_eq!(ENGINES[w.engine_idx], "automatic");
        assert_eq!(w.host, "127.0.0.1");
        assert_eq!(w.port_mode, PortMode::Auto);
        assert!(w.managed);
        assert_eq!(w.advanced_summary(), "Automatic");
        assert!(!w.is_customized());
    }

    // ------------------------------------------------------------------- argv

    #[test]
    fn build_args_requires_a_model() {
        let w = ServeWizardState::default();
        let (field, msg) = w.build_args().unwrap_err();
        assert_eq!(field, Field::Model);
        assert_eq!(msg, "model is required");
    }

    #[test]
    fn default_argv_is_bare_serve_model() {
        let w = ServeWizardState {
            model: "qwen".into(),
            ..Default::default()
        };
        assert_eq!(w.build_args().unwrap(), vec!["serve", "qwen"]);
    }

    #[test]
    fn automatic_defaults_omit_engine_device_host_port_and_managed() {
        let w = ServeWizardState {
            model: "qwen".into(),
            ..Default::default()
        };
        let args = w.build_args().unwrap();
        for flag in ["--engine", "--device", "--host", "--port", "--managed"] {
            assert!(!args.contains(&flag.to_string()), "{flag} must be omitted");
        }
    }

    #[test]
    fn explicit_overrides_emit_only_their_own_flags() {
        let w = ServeWizardState {
            model: "glm".into(),
            engine_idx: 2, // vllm
            host: "localhost".into(),
            port_mode: PortMode::Custom,
            port: "8000".into(),
            managed: false,
            ..Default::default()
        };
        assert_eq!(
            w.build_args().unwrap(),
            vec![
                "serve",
                "glm",
                "--engine",
                "vllm",
                "--host",
                "localhost",
                "--port",
                "8000",
                "--foreground",
            ]
        );
    }

    #[test]
    fn model_is_trimmed_so_argv_matches_the_job_id_and_approval_title() {
        let w = ServeWizardState {
            model: " /mnt/models/glm ".into(),
            ..Default::default()
        };
        let args = w.build_args().unwrap();
        assert_eq!(
            args[1], "/mnt/models/glm",
            "the approval title, the job id and the duplicate-launch guard all \
             key off model.trim(); staging an untrimmed value here would let \
             two launches share one job id while running different commands"
        );
    }

    #[test]
    fn custom_port_on_default_host_emits_port_only() {
        let w = ServeWizardState {
            model: "m".into(),
            port_mode: PortMode::Custom,
            port: "11500".into(),
            ..Default::default()
        };
        assert_eq!(
            w.build_args().unwrap(),
            vec!["serve", "m", "--port", "11500"]
        );
    }

    #[test]
    fn build_args_rejects_out_of_range_and_zero_ports() {
        for bad in ["99999", "0", "", "  "] {
            let w = ServeWizardState {
                model: "m".into(),
                port_mode: PortMode::Custom,
                port: bad.into(),
                ..Default::default()
            };
            let (field, msg) = w.build_args().unwrap_err();
            assert_eq!(field, Field::Port, "{bad:?}");
            assert!(msg.contains("1-65535"), "{bad:?}: {msg}");
        }
    }

    #[test]
    fn empty_host_is_rejected_with_a_plain_fix() {
        let w = ServeWizardState {
            model: "m".into(),
            host: "   ".into(),
            ..Default::default()
        };
        let (field, msg) = w.build_args().unwrap_err();
        assert_eq!(field, Field::Host);
        assert!(msg.contains("host is required"), "{msg}");
    }

    #[test]
    fn noncanonical_host_with_auto_port_is_blocked_with_the_contract_message() {
        // Loopback but not the canonical default: auto-port is refused with the
        // "set Port to Custom" guidance, which actually resolves the problem.
        for host in ["localhost", "::1"] {
            let w = ServeWizardState {
                model: "m".into(),
                host: host.into(),
                port_mode: PortMode::Auto,
                ..Default::default()
            };
            let (field, msg) = w.build_args().unwrap_err();
            assert_eq!(field, Field::Port, "{host}");
            assert_eq!(msg, CUSTOM_HOST_NEEDS_PORT, "{host}");
        }
        // Not loopback at all: refused outright regardless of port mode, so the
        // error must point at the real blocker instead of dead-ending the user
        // into a custom port that would be refused anyway.
        for host in ["0.0.0.0", "192.168.1.5"] {
            let w = ServeWizardState {
                model: "m".into(),
                host: host.into(),
                port_mode: PortMode::Auto,
                ..Default::default()
            };
            let (field, msg) = w.build_args().unwrap_err();
            assert_eq!(field, Field::Host, "{host}");
            assert_eq!(msg, PUBLIC_HOST_NEEDS_CLI, "{host}");
        }
    }

    /// The gate the bin installs on native Windows: vLLM and AIM have no
    /// adapter there, Lemonade does.
    fn native_windows_engine_gate() -> Vec<(String, String)> {
        vec![
            (
                "vllm".to_owned(),
                "vllm has no adapter on native Windows; serve it from WSL or Linux".to_owned(),
            ),
            (
                "aim".to_owned(),
                "aim has no adapter on native Windows; serve it from WSL or Linux".to_owned(),
            ),
        ]
    }

    #[test]
    fn an_engine_this_host_has_no_adapter_for_is_refused_before_launching() {
        for (idx, engine) in [(2, "vllm"), (3, "aim")] {
            assert_eq!(ENGINES[idx], engine, "index/engine pairing");
            let w = ServeWizardState {
                model: "m".into(),
                engine_idx: idx,
                unavailable_engines: native_windows_engine_gate(),
                ..Default::default()
            };
            let (field, msg) = w.build_args().unwrap_err();
            assert_eq!(field, Field::Engine, "{engine}");
            assert!(msg.contains("native Windows"), "{engine}: {msg}");
            assert!(msg.contains("WSL or Linux"), "{engine}: {msg}");
        }
    }

    #[test]
    fn a_gated_host_still_launches_on_an_engine_it_does_have() {
        // Lemonade is not in the gate, so the form builds as it always did —
        // the refusal is per engine, not a blanket block on a Windows host.
        let w = ServeWizardState {
            model: "m".into(),
            engine_idx: 1,
            unavailable_engines: native_windows_engine_gate(),
            ..Default::default()
        };
        assert_eq!(ENGINES[1], "lemonade");
        assert_eq!(
            w.build_args().unwrap(),
            vec!["serve", "m", "--engine", "lemonade"]
        );
    }

    #[test]
    fn an_automatic_engine_is_never_refused_by_the_host_gate() {
        // Automatic emits no `--engine`; the CLI resolves one, and only ever to
        // something this host can run. Gating it here would block the default
        // form outright on Windows.
        let w = ServeWizardState {
            model: "m".into(),
            unavailable_engines: native_windows_engine_gate(),
            ..Default::default()
        };
        assert_eq!(w.engine_idx, ENGINE_AUTO);
        assert_eq!(w.chosen_engine_unavailable(), None);
        assert_eq!(w.build_args().unwrap(), vec!["serve", "m"]);
    }

    #[test]
    fn no_engine_is_refused_where_the_host_gate_is_empty() {
        // Linux: every engine stays launchable, which is the behaviour every
        // caller had before the gate existed.
        for (idx, engine) in ENGINES.iter().enumerate() {
            let w = ServeWizardState {
                model: "m".into(),
                engine_idx: idx,
                ..Default::default()
            };
            assert_eq!(w.chosen_engine_unavailable(), None, "{engine}");
            assert!(w.build_args().is_ok(), "{engine}");
        }
    }

    #[test]
    fn a_gated_engine_makes_the_collapsed_advanced_summary_say_so() {
        let w = ServeWizardState {
            model: "m".into(),
            engine_idx: 2,
            unavailable_engines: native_windows_engine_gate(),
            ..Default::default()
        };
        assert_eq!(w.advanced_summary(), "Customized · engine needs attention");
    }

    #[test]
    fn the_engine_row_shows_why_this_host_refuses_the_chosen_engine() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(116, 28);
        let mut term = Terminal::new(backend).unwrap();
        let w = ServeWizardState {
            model: "m".into(),
            engine_idx: 2,
            advanced_expanded: true,
            unavailable_engines: native_windows_engine_gate(),
            ..Default::default()
        };
        let jobs = State::default();
        term.draw(|f| draw_serve_wizard(f, f.area(), &w, &jobs, &[], &theme))
            .unwrap();
        let out: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(out.contains("vllm"), "the engine is still shown:\n{out}");
        assert!(
            out.contains("unavailable: vllm has no adapter"),
            "the row says why:\n{out}"
        );
    }

    #[test]
    fn choosing_an_unservable_recipe_explains_why_and_leaves_the_model_alone() {
        let recipes = vec![ModelRecipeSummary {
            id: "Qwen/Qwen3.6-27B".into(),
            aliases: vec![],
            task: "chat".into(),
            preferred_engine: Some("vllm".into()),
            unavailable_reason: Some(
                "vllm has no adapter on native Windows; serve it from WSL or Linux".into(),
            ),
        }];
        let mut wiz = Some(ServeWizardState {
            picker: Some(ModelPicker::default()),
            ..Default::default()
        });
        let mut jobs = State::default();
        let effects = on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        assert!(effects.is_empty(), "nothing is launched");
        let w = wiz.as_ref().unwrap();
        assert!(w.model.is_empty(), "the model field is not filled");
        assert!(w.picker.is_some(), "the picker stays open to choose again");
        let msg = w.message.as_deref().unwrap_or_default();
        assert!(msg.contains("native Windows"), "{msg}");
        assert!(msg.contains("WSL or Linux"), "{msg}");
    }

    /// The refusal is about the recipe the user tried, so moving off it has to
    /// take the complaint with it — otherwise the form keeps objecting to a
    /// model that is no longer in the field.
    #[test]
    fn picking_a_servable_recipe_clears_an_earlier_refusal() {
        let recipes = vec![
            ModelRecipeSummary {
                id: "good/lemonade".into(),
                aliases: vec![],
                task: "chat".into(),
                preferred_engine: Some("lemonade".into()),
                unavailable_reason: None,
            },
            ModelRecipeSummary {
                id: "bad/vllm-only".into(),
                aliases: vec![],
                task: "chat".into(),
                preferred_engine: Some("vllm".into()),
                unavailable_reason: Some(
                    "vllm has no adapter on native Windows; serve it from WSL or Linux".into(),
                ),
            },
        ];
        let mut wiz = Some(ServeWizardState {
            picker: Some(ModelPicker {
                query: "bad".into(),
                ..Default::default()
            }),
            ..Default::default()
        });
        let mut jobs = State::default();
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        assert!(
            wiz.as_ref().unwrap().message.is_some(),
            "the refusal is raised"
        );
        // Widen back to the servable recipe and take it.
        wiz.as_mut().unwrap().picker = Some(ModelPicker {
            query: "good".into(),
            ..Default::default()
        });
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        let w = wiz.as_ref().unwrap();
        assert_eq!(w.model, "good/lemonade");
        assert_eq!(w.message, None, "the refusal did not survive the new pick");
    }

    #[test]
    fn leaving_the_picker_clears_an_earlier_refusal() {
        let recipes = vec![ModelRecipeSummary {
            id: "bad/vllm-only".into(),
            aliases: vec![],
            task: "chat".into(),
            preferred_engine: Some("vllm".into()),
            unavailable_reason: Some("vllm has no adapter on native Windows".into()),
        }];
        let mut wiz = Some(ServeWizardState {
            picker: Some(ModelPicker::default()),
            ..Default::default()
        });
        let mut jobs = State::default();
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        assert!(wiz.as_ref().unwrap().message.is_some());
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Esc));
        let w = wiz.as_ref().unwrap();
        assert!(w.picker.is_none());
        assert_eq!(w.message, None, "Esc left the refusal on the form");
    }

    #[test]
    fn exact_cli_loopback_hosts_with_custom_port_are_allowed() {
        for host in ["127.0.0.1", "localhost", "::1"] {
            let w = ServeWizardState {
                model: "m".into(),
                host: host.into(),
                port_mode: PortMode::Custom,
                port: "9000".into(),
                ..Default::default()
            };
            let expected = if host == DEFAULT_HOST {
                vec!["serve", "m", "--port", "9000"]
            } else {
                vec!["serve", "m", "--host", host, "--port", "9000"]
            };
            assert_eq!(w.build_args().unwrap(), expected, "{host}");
        }
    }

    #[test]
    fn public_host_never_reaches_approval_even_with_a_custom_port() {
        // Dash has no --allow-public-bind confirmation and no endpoint-key UI,
        // so a public bind must be requested from the CLI instead.
        for host in [
            "0.0.0.0",
            "192.168.1.5",
            "::",
            "example.invalid",
            "LocalHost",
            "[::1]",
        ] {
            let w = ServeWizardState {
                model: "m".into(),
                host: host.into(),
                port_mode: PortMode::Custom,
                port: "8000".into(),
                ..Default::default()
            };
            let (field, msg) = w.build_args().unwrap_err();
            assert_eq!(field, Field::Host, "{host}");
            assert_eq!(msg, PUBLIC_HOST_NEEDS_CLI, "{host}");
        }
    }

    #[test]
    fn public_host_launch_stages_no_approval() {
        let mut wiz = Some(ServeWizardState {
            model: "m".into(),
            host: "0.0.0.0".into(),
            port_mode: PortMode::Custom,
            port: "8000".into(),
            ..Default::default()
        });
        let mut jobs = State::default();
        wiz.as_mut().unwrap().focus(Field::Launch);
        let fx = on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        assert!(fx.is_empty());
        let w = wiz.as_ref().unwrap();
        assert!(w.approval.is_none(), "a public bind never reaches approval");
        assert!(w.advanced_expanded, "the offending row is revealed");
        assert_eq!(w.current_field(), Field::Host);
        assert_eq!(w.message.as_deref(), Some(PUBLIC_HOST_NEEDS_CLI));
        assert!(jobs.jobs.is_empty());
    }

    #[test]
    fn is_loopback_host_accepts_only_the_documented_spellings() {
        for ok in ["127.0.0.1", "localhost", "::1"] {
            assert!(is_loopback_host(ok), "{ok}");
        }
        for bad in [
            "0.0.0.0",
            "127.0.0.2",
            "::",
            "192.168.1.5",
            "",
            "LocalHost",
            "[::1]",
        ] {
            assert!(!is_loopback_host(bad), "{bad}");
        }
    }

    // -------------------------------------------------------- disclosure/focus

    #[test]
    fn advanced_expands_and_collapses_only_while_focused_and_keeps_focus() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        // Model has focus: Right must not expand anything.
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert!(!wiz.as_ref().unwrap().advanced_expanded);

        // Down → Advanced, Enter expands, focus stays on Advanced.
        feed(&mut wiz, &mut jobs, &[KeyCode::Down, KeyCode::Enter]);
        {
            let w = wiz.as_ref().unwrap();
            assert!(w.advanced_expanded);
            assert_eq!(w.visible_fields(), FIELDS);
            assert_eq!(w.current_field(), Field::Advanced);
        }
        // Enter collapses again, still on Advanced.
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        {
            let w = wiz.as_ref().unwrap();
            assert!(!w.advanced_expanded);
            assert_eq!(w.current_field(), Field::Advanced);
        }
        // ← collapses / → expands from the same row.
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert!(wiz.as_ref().unwrap().advanced_expanded);
        feed(&mut wiz, &mut jobs, &[KeyCode::Left]);
        assert!(!wiz.as_ref().unwrap().advanced_expanded);
        assert_eq!(wiz.as_ref().unwrap().current_field(), Field::Advanced);
    }

    #[test]
    fn space_toggles_advanced_only_while_focused() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        // Model has focus: Space must not expand anything.
        feed(&mut wiz, &mut jobs, &[KeyCode::Char(' ')]);
        assert!(!wiz.as_ref().unwrap().advanced_expanded);

        focus_field(wiz.as_mut().unwrap(), Field::Advanced);
        feed(&mut wiz, &mut jobs, &[KeyCode::Char(' ')]);
        assert!(wiz.as_ref().unwrap().advanced_expanded);
        feed(&mut wiz, &mut jobs, &[KeyCode::Char(' ')]);
        assert!(!wiz.as_ref().unwrap().advanced_expanded);
    }

    #[test]
    fn expanded_focus_order_is_model_advanced_engine_device_host_port_mode_launch() {
        let mut w = ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        };
        let mut seen = Vec::new();
        for _ in 0..FIELDS.len() {
            seen.push(w.current_field());
            w.move_field(1);
        }
        assert_eq!(seen, FIELDS.to_vec());
        // Clamped at the end.
        assert_eq!(w.current_field(), Field::Launch);
    }

    #[test]
    fn collapsing_preserves_overrides_and_reports_customized() {
        let mut w = ServeWizardState {
            advanced_expanded: true,
            engine_idx: 1,
            port_mode: PortMode::Custom,
            port: "8000".into(),
            ..Default::default()
        };
        w.advanced_expanded = false;
        assert_eq!(w.engine_idx, 1);
        assert_eq!(w.port, "8000");
        assert_eq!(w.advanced_summary(), "Customized");
    }

    #[test]
    fn invalid_hidden_custom_port_says_it_needs_attention() {
        let w = ServeWizardState {
            model: "m".into(),
            port_mode: PortMode::Custom,
            port: "abc".into(),
            ..Default::default()
        };
        assert!(!w.advanced_expanded);
        assert_eq!(w.advanced_summary(), "Customized · port needs attention");
        assert!(w.build_args().is_err(), "launch stays blocked");
    }

    #[test]
    fn out_of_range_hidden_port_also_needs_attention() {
        let w = ServeWizardState {
            port_mode: PortMode::Custom,
            port: "70000".into(),
            ..Default::default()
        };
        assert_eq!(w.advanced_summary(), "Customized · port needs attention");
    }

    #[test]
    fn invalid_hidden_host_says_it_needs_attention() {
        let w = ServeWizardState {
            host: "0.0.0.0".into(),
            ..Default::default()
        };
        assert!(!w.advanced_expanded);
        assert_eq!(w.advanced_summary(), "Customized · host needs attention");
    }

    #[test]
    fn invalid_combination_expands_advanced_and_focuses_the_problem() {
        let mut wiz = Some(ServeWizardState {
            model: "m".into(),
            host: "localhost".into(),
            ..Default::default()
        });
        let mut jobs = State::default();
        wiz.as_mut().unwrap().field = 2; // Launch (collapsed order)
        let fx = on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        assert!(fx.is_empty(), "nothing may run");
        let w = wiz.as_ref().unwrap();
        assert!(w.approval.is_none(), "invalid combos never reach approval");
        assert!(w.advanced_expanded, "the hidden problem is revealed");
        assert_eq!(w.current_field(), Field::Port);
        assert_eq!(w.message.as_deref(), Some(CUSTOM_HOST_NEEDS_PORT));
        assert_eq!(w.host, "localhost", "both values preserved");
        assert_eq!(w.port_mode, PortMode::Auto);
    }

    // --------------------------------------------------------------- controls

    #[test]
    fn left_right_cycles_engine_including_automatic() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Engine);
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert_eq!(ENGINES[wiz.as_ref().unwrap().engine_idx], "lemonade");
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert_eq!(ENGINES[wiz.as_ref().unwrap().engine_idx], "vllm");
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert_eq!(ENGINES[wiz.as_ref().unwrap().engine_idx], "aim");
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert_eq!(wiz.as_ref().unwrap().engine_idx, ENGINE_AUTO, "wraps");
    }

    #[test]
    fn left_right_toggles_port_mode_only_when_focused() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Device);
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert_eq!(
            wiz.as_ref().unwrap().port_mode,
            PortMode::Auto,
            "Device is read-only and cannot change the port"
        );
        focus_field(wiz.as_mut().unwrap(), Field::Port);
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        assert_eq!(wiz.as_ref().unwrap().port_mode, PortMode::Custom);
        feed(&mut wiz, &mut jobs, &[KeyCode::Left]);
        assert_eq!(wiz.as_ref().unwrap().port_mode, PortMode::Auto);
    }

    #[test]
    fn cycling_port_to_custom_clears_the_outstanding_complaint() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            model: "m".into(),
            host: "localhost".into(),
            ..Default::default()
        });
        wiz.as_mut().unwrap().message = Some(CUSTOM_HOST_NEEDS_PORT.to_string());
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Port);
        feed(&mut wiz, &mut jobs, &[KeyCode::Right]);
        let w = wiz.as_ref().unwrap();
        assert_eq!(w.port_mode, PortMode::Custom);
        assert!(w.message.is_none(), "the fix it named just happened");
    }

    #[test]
    fn mode_toggles_between_managed_and_foreground() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Mode);
        feed(&mut wiz, &mut jobs, &[KeyCode::Char(' ')]);
        assert!(!wiz.as_ref().unwrap().managed);
        feed(&mut wiz, &mut jobs, &[KeyCode::Left]);
        assert!(wiz.as_ref().unwrap().managed);
    }

    #[test]
    fn typing_only_edits_the_model_row() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        for k in typed("zzz") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        assert_eq!(
            wiz.as_ref().unwrap().host,
            "127.0.0.1",
            "host only changes through the inline editor"
        );
        focus_field(wiz.as_mut().unwrap(), Field::Model);
        for k in typed("qwen") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        assert_eq!(wiz.as_ref().unwrap().model, "qwen");
        feed(&mut wiz, &mut jobs, &[KeyCode::Backspace]);
        assert_eq!(wiz.as_ref().unwrap().model, "qwe");
    }

    // ----------------------------------------------------------- inline editor

    #[test]
    fn host_editor_selects_on_entry_and_first_char_replaces() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        {
            let ed = wiz.as_ref().unwrap().editor.as_ref().unwrap();
            assert_eq!(ed.field, Field::Host);
            assert!(ed.selected);
            assert_eq!(ed.value, "127.0.0.1");
        }
        for k in typed("0.0.0.0") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        assert_eq!(
            wiz.as_ref().unwrap().editor.as_ref().unwrap().value,
            "0.0.0.0"
        );
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        assert!(w.editor.is_none());
        assert_eq!(w.host, "0.0.0.0");
    }

    #[test]
    fn editor_cursor_insert_and_backspace() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            host: "abc".into(),
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter, KeyCode::Left]);
        // Left cleared the selection and moved the cursor to before 'c'.
        {
            let ed = wiz.as_ref().unwrap().editor.as_ref().unwrap();
            assert!(!ed.selected);
            assert_eq!(ed.cursor, 2);
        }
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('X')));
        assert_eq!(wiz.as_ref().unwrap().editor.as_ref().unwrap().value, "abXc");
        feed(&mut wiz, &mut jobs, &[KeyCode::Backspace]);
        assert_eq!(wiz.as_ref().unwrap().editor.as_ref().unwrap().value, "abc");
        feed(&mut wiz, &mut jobs, &[KeyCode::Right, KeyCode::Right]);
        assert_eq!(wiz.as_ref().unwrap().editor.as_ref().unwrap().cursor, 3);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        assert_eq!(wiz.as_ref().unwrap().host, "abc");
    }

    #[test]
    fn editor_escape_discards_the_edit() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for k in typed("nonsense") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Esc]);
        let w = wiz.as_ref().unwrap();
        assert!(w.editor.is_none(), "Esc closes the editor");
        assert!(wiz.is_some(), "Esc in the editor never closes the overlay");
        assert_eq!(w.host, "127.0.0.1", "edit was never committed to the form");
    }

    #[test]
    fn host_editor_trims_and_rejects_blank() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for k in typed("  ") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        {
            let w = wiz.as_ref().unwrap();
            assert!(w.editor.is_some(), "blank host keeps the editor open");
            assert_eq!(w.host, "127.0.0.1", "form untouched");
            assert!(
                w.message
                    .as_deref()
                    .unwrap()
                    .contains("host cannot be empty")
            );
        }
        for k in typed(" 10.0.0.7 ") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        assert!(w.editor.is_none());
        assert_eq!(w.host, "10.0.0.7", "trimmed on accept");
    }

    #[test]
    fn blanking_an_already_custom_host_names_that_host_as_the_esc_restore_value() {
        // The blank-host message names the value Esc actually restores. If
        // the form's host is already a custom value (not DEFAULT_HOST) before
        // this edit, the message must name that value, not a hardcoded
        // default Esc would not actually restore.
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            host: "10.0.0.7".to_string(),
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for k in typed(" ") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        let msg = w.message.as_deref().unwrap();
        assert!(msg.contains("restore 10.0.0.7"), "{msg}");
        assert!(!msg.contains("127.0.0.1"), "{msg}");
    }

    #[test]
    fn port_editor_accepts_digits_only() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            port_mode: PortMode::Custom,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Port);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for k in typed("80a0!") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        assert_eq!(wiz.as_ref().unwrap().editor.as_ref().unwrap().value, "800");
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        assert_eq!(wiz.as_ref().unwrap().port, "800");
    }

    #[test]
    fn port_editor_rejects_an_empty_value_like_host_does() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            model: "m".into(),
            port_mode: PortMode::Custom,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Port);
        // Enter selects "11435"; Backspace clears the whole selection.
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter, KeyCode::Backspace]);
        assert_eq!(wiz.as_ref().unwrap().editor.as_ref().unwrap().value, "");
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        {
            let w = wiz.as_ref().unwrap();
            assert!(w.editor.is_some(), "empty port keeps the editor open");
            assert_eq!(w.port, "11435", "form untouched");
            let msg = w.message.as_deref().unwrap();
            assert!(msg.contains("port cannot be empty"), "{msg}");
            assert!(msg.contains("1-65535"), "{msg}");
        }
        // Typing a real value accepts normally and clears the complaint.
        for k in typed("9001") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        assert!(w.editor.is_none());
        assert_eq!(w.port, "9001");
        assert!(w.message.is_none(), "a fixed form stops complaining");
    }

    #[test]
    fn escaping_an_editor_recomputes_an_outstanding_complaint() {
        // A blank-host complaint must not survive the Esc that restores a
        // perfectly good host…
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            model: "m".into(),
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(
            &mut wiz,
            &mut jobs,
            &[KeyCode::Enter, KeyCode::Backspace, KeyCode::Enter],
        );
        assert!(wiz.as_ref().unwrap().message.is_some());
        feed(&mut wiz, &mut jobs, &[KeyCode::Esc]);
        let w = wiz.as_ref().unwrap();
        assert_eq!(w.host, "127.0.0.1");
        assert!(w.message.is_none(), "stale complaint cleared by the fix");

        // …but a still-broken form keeps saying why.
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            model: "m".into(),
            host: "localhost".into(),
            ..Default::default()
        });
        wiz.as_mut().unwrap().message = Some(CUSTOM_HOST_NEEDS_PORT.to_string());
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter, KeyCode::Esc]);
        let w = wiz.as_ref().unwrap();
        assert_eq!(w.host, "localhost");
        assert_eq!(w.message.as_deref(), Some(CUSTOM_HOST_NEEDS_PORT));
    }

    #[test]
    fn escaping_a_host_editor_error_does_not_surface_or_focus_another_fields_complaint() {
        // Host edit -> blank Enter -> Esc, with the model still empty: the Host
        // complaint is gone after Esc, and "model is required" must not replace
        // it or pull focus off Host.
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(
            &mut wiz,
            &mut jobs,
            &[KeyCode::Enter, KeyCode::Backspace, KeyCode::Enter],
        );
        assert!(wiz.as_ref().unwrap().message.is_some());
        feed(&mut wiz, &mut jobs, &[KeyCode::Esc]);
        let w = wiz.as_ref().unwrap();
        assert!(w.message.is_none(), "{:?}", w.message);
        assert_eq!(w.current_field(), Field::Host);
    }

    #[test]
    fn committing_a_host_edit_that_surfaces_an_unrelated_port_complaint_clears_it_instead() {
        // An outstanding complaint about the Host row (blank host) is fixed by
        // typing a loopback host the CLI accepts — but that host also needs a
        // custom port, a complaint about a field the user never touched in
        // this edit. Silently clear it rather than surprise the user with a
        // new complaint about Port; `request_launch` still catches it later.
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            model: "m".into(),
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        wiz.as_mut().unwrap().message =
            Some("host cannot be empty; type an address or restore 127.0.0.1".to_string());
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for k in typed("localhost") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        assert_eq!(w.host, "localhost");
        assert!(w.message.is_none(), "not the user's business right now");
        assert_eq!(w.current_field(), Field::Host, "focus stays put");
    }

    #[test]
    fn fixing_a_host_complaint_never_surfaces_an_unrelated_model_complaint() {
        // Regression test for the exact bug reported: a fresh form with an
        // empty Model and an outstanding blank-host complaint. Fixing Host
        // must not raise "model is required" — a complaint the user never
        // triggered by editing Host.
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        wiz.as_mut().unwrap().message =
            Some("host cannot be empty; type an address or restore 127.0.0.1".to_string());
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for k in typed("localhost") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        assert_eq!(w.host, "localhost");
        assert!(w.message.is_none(), "model's emptiness is not Host's news");
        assert_eq!(w.current_field(), Field::Host, "focus stays put");
    }

    #[test]
    fn enter_on_auto_port_advances_instead_of_editing() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Port);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        assert!(w.editor.is_none());
        assert_eq!(w.current_field(), Field::Mode);
    }

    #[test]
    fn editor_navigation_keys_cannot_move_form_focus() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        let before = wiz.as_ref().unwrap().field;
        feed(
            &mut wiz,
            &mut jobs,
            &[KeyCode::Enter, KeyCode::Up, KeyCode::Down],
        );
        let w = wiz.as_ref().unwrap();
        assert!(w.editor.is_some());
        assert_eq!(w.field, before, "form navigation is inert while editing");
    }

    // -------------------------------------------------------------- approval

    #[test]
    fn launch_requires_approval_then_spawns_job() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        for k in typed("qwen") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        assert_eq!(wiz.as_ref().unwrap().model, "qwen");
        wiz.as_mut().unwrap().focus(Field::Launch);
        let fx = on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        assert!(fx.is_empty(), "launch must not run before approval");
        assert!(wiz.as_ref().unwrap().approval.is_some());
        assert!(jobs.jobs.is_empty());

        let fx = on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert_eq!(fx.len(), 1);
        assert!(matches!(fx[0], SideEffect::SpawnJob { .. }));
        let w = wiz.as_ref().unwrap();
        assert!(w.approval.is_none());
        assert_eq!(w.active_job.as_deref(), Some("serve-qwen"));
        assert_eq!(jobs.jobs.len(), 1);
    }

    // This only pins the shared constant into the approval body; the CLI's own
    // plan output proves the phrase actually appears before the resolved
    // endpoint, in `serve-auto-port-skips-occupied` (serve-47).
    #[test]
    fn approval_shows_exact_argv_and_the_automatic_port_phrase() {
        let mut w = ServeWizardState {
            model: "qwen".into(),
            ..Default::default()
        };
        request_launch(&mut w);
        let pending = w.approval.as_ref().unwrap();
        assert_eq!(pending.args, vec!["serve", "qwen"]);
        let body = pending.request.body.join("\n");
        assert!(body.contains("serve qwen"), "{body}");
        assert!(body.contains(AUTO_PORT_NOTE), "{body}");
    }

    #[test]
    fn approval_omits_the_automatic_phrase_for_a_custom_port() {
        let mut w = ServeWizardState {
            model: "qwen".into(),
            port_mode: PortMode::Custom,
            port: "8000".into(),
            ..Default::default()
        };
        request_launch(&mut w);
        let pending = w.approval.as_ref().unwrap();
        assert!(pending.args.windows(2).any(|p| p == ["--port", "8000"]));
        assert!(!pending.request.body.join("\n").contains(AUTO_PORT_NOTE));
    }

    #[test]
    fn empty_model_launch_sets_message_not_approval() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        wiz.as_mut().unwrap().focus(Field::Launch);
        let fx = on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        assert!(fx.is_empty());
        let w = wiz.as_ref().unwrap();
        assert!(w.approval.is_none());
        assert_eq!(w.message.as_deref(), Some("model is required"));
        assert_eq!(
            w.current_field(),
            Field::Model,
            "focus lands on the problem"
        );
    }

    #[test]
    fn deny_cancels_without_spawning() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        wiz.as_mut().unwrap().model = "m".into();
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        let fx = on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('n')));
        assert!(fx.is_empty());
        assert!(wiz.as_ref().unwrap().approval.is_none());
        assert!(jobs.jobs.is_empty());
    }

    #[test]
    fn typing_and_backspace_edit_the_model_field_only_through_on_key() {
        // Host and the custom port are edited through the explicit inline
        // editor (see the `*_editor_*` tests), so direct typing on those rows
        // must not change them.
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        {
            let w = wiz.as_mut().unwrap();
            w.model.clear();
            w.advanced_expanded = true;
        }
        let (host_before, port_before) = {
            let w = wiz.as_ref().unwrap();
            (w.host.clone(), w.port.clone())
        };
        for (field, text) in [
            (Field::Model, "ab"),
            (Field::Host, "cd"),
            (Field::Port, "12"),
        ] {
            wiz.as_mut().unwrap().focus(field);
            for k in typed(text) {
                on_key(&mut wiz, &mut jobs, &[], k);
            }
            on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Backspace));
        }
        let w = wiz.as_ref().unwrap();
        assert_eq!(w.model, "a");
        assert_eq!(w.host, host_before);
        assert_eq!(w.port, port_before);
    }

    #[test]
    fn esc_closes_when_idle() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        assert!(wiz.is_none());
    }

    #[test]
    fn q_escapes_overlay_while_job_runs() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        wiz.as_mut().unwrap().model = "m".into();
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.as_ref().unwrap().active_job.is_some());
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('q')));
        assert!(
            wiz.is_some(),
            "q should require detach confirmation mid-job"
        );
        assert!(wiz.as_ref().unwrap().detach_confirm.is_some());
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.is_none(), "confirming detach closes the overlay");
    }

    #[test]
    fn esc_closes_overlay_while_running_then_dismisses_when_terminal() {
        // Running: Esc asks for detach confirmation first.
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        wiz.as_mut().unwrap().model = "m".into();
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.as_ref().unwrap().active_job.is_some());
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        assert!(wiz.is_some(), "Esc should open detach confirmation mid-job");
        assert!(wiz.as_ref().unwrap().detach_confirm.is_some());
        // Deny stays in the console.
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('n')));
        assert!(wiz.is_some());
        assert!(wiz.as_ref().unwrap().detach_confirm.is_none());

        // Terminal: Esc dismisses the console back to the form (wizard stays open).
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        wiz.as_mut().unwrap().model = "m".into();
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        let job_id = wiz.as_ref().unwrap().active_job.clone().unwrap();
        jobs.apply(StateEvent::JobDone {
            id: job_id,
            code: 0,
        });
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        assert!(wiz.as_ref().unwrap().active_job.is_none());
        assert!(
            wiz.is_some(),
            "dismissing a finished console keeps the wizard open"
        );
    }

    #[test]
    fn detach_confirmation_cancel_keeps_running_console_open() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        wiz.as_mut().unwrap().model = "m".into();
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        assert!(wiz.as_ref().unwrap().detach_confirm.is_some());
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        let w = wiz.as_ref().unwrap();
        assert!(w.detach_confirm.is_none());
        assert!(w.active_job.is_some(), "cancel keeps console active");
    }

    /// Launch "m" and leave the wizard parked on its running console.
    fn wizard_on_running_console() -> (Option<ServeWizardState>, State) {
        wizard_on_running_console_in(ServeWizardState::default())
    }

    /// Same, from a given starting wizard — so a focused host's console
    /// (`ServeWizardState::focused_host()`) can be reached the same way.
    fn wizard_on_running_console_in(start: ServeWizardState) -> (Option<ServeWizardState>, State) {
        let mut wiz = Some(start);
        let mut jobs = State::default();
        wiz.as_mut().unwrap().model = "m".into();
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.as_ref().unwrap().active_job.is_some());
        (wiz, jobs)
    }

    #[test]
    fn detach_confirm_follows_the_job_through_every_lifecycle_state() {
        // One row per state the job can be in while the confirmation is on
        // screen. The `on_key`-only tests above cover the open/deny/approve
        // keys; what this pins is that the modal keeps owning the overlay no
        // matter what the job does underneath it, so an answer is never lost
        // to a state change the user did not make.

        // Row 1 — confirm opens only while the job runs.
        let (mut wiz, mut jobs) = wizard_on_running_console();
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        let running = wiz
            .as_ref()
            .expect("Esc on a running launch must raise the question, not leave outright");
        assert!(
            running.detach_confirm.is_some(),
            "a running launch must ask before leaving"
        );

        // Row 2 — the job finishes while the confirmation is open. The modal
        // stays (the user is answering it), and answering still works: the
        // question has become moot but must not vanish mid-keystroke.
        let done_id = wiz.as_ref().unwrap().active_job.clone().unwrap();
        jobs.apply(StateEvent::JobDone {
            id: done_id.clone(),
            code: 0,
        });
        assert!(
            !console_esc_closes(jobs.job(&done_id)),
            "the launch must really have finished"
        );
        assert!(
            wiz.as_ref().unwrap().detach_confirm.is_some(),
            "a job finishing must not silently close the open question"
        );
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('n')));
        let w = wiz.as_ref().expect("denying keeps the wizard open");
        assert!(w.detach_confirm.is_none());
        assert_eq!(
            w.active_job.as_deref(),
            Some(done_id.as_str()),
            "denying returns to the (now finished) console"
        );
        // And with the job terminal, leaving no longer asks at all.
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('q')));
        assert!(
            wiz.is_none(),
            "`q` on a finished launch closes without a confirmation"
        );

        // Row 3 — the job disappears from the reducer while the confirmation is
        // open (e.g. the job ring evicted it). Approving must still close.
        let (mut wiz, mut jobs) = wizard_on_running_console();
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        assert!(wiz.as_ref().unwrap().detach_confirm.is_some());
        let gone = wiz.as_ref().unwrap().active_job.clone().unwrap();
        wiz.as_mut().unwrap().active_job = Some("vanished".into());
        assert!(jobs.job("vanished").is_none(), "{gone} replaced by no job");
        assert!(
            wiz.as_ref().unwrap().detach_confirm.is_some(),
            "a vanished job must not drop the open question either"
        );
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.is_none(), "approving leaves even with no job to watch");

        // Rows 2 and 3 again, in a FOCUSED HOST — the only arm that reaches
        // `cancel_job`, and the only one where the job may no longer be there
        // to cancel. Rows 1-3 above all run with `focused_host == false`, so
        // without these the stop-on-leave branch is exercised over a live job
        // and nothing else.

        // Row 4 — focused host, job finished under the open confirmation.
        // Cancelling a terminal job must be a no-op rather than resurrecting a
        // `Cancelled` status over its real outcome.
        let (mut wiz, mut jobs) = wizard_on_running_console_in(ServeWizardState::focused_host());
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        let finished = wiz.as_ref().unwrap().active_job.clone().unwrap();
        jobs.apply(StateEvent::JobDone {
            id: finished.clone(),
            code: 0,
        });
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.is_none(), "approving leaves the focused host");
        assert_eq!(
            jobs.job(&finished).map(|j| &j.status),
            Some(&rocm_dash_core::state::JobStatus::Done { code: 0 }),
            "a launch that already finished keeps its own outcome; leaving \
             must not overwrite it with Cancelled"
        );

        // Row 5 — focused host, job evicted from the reducer before approving.
        // There is nothing to cancel, and asking to cancel it must not panic.
        let (mut wiz, mut jobs) = wizard_on_running_console_in(ServeWizardState::focused_host());
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        wiz.as_mut().unwrap().active_job = Some("vanished".into());
        assert!(jobs.job("vanished").is_none());
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(
            wiz.is_none(),
            "approving leaves even when the job to stop is gone"
        );
    }

    #[test]
    fn detach_confirm_modal_replaces_the_console_with_the_static_form() {
        // The `active_job_id` suppression in `app/overlays.rs` is what makes
        // this true: `ui::draw_active_manager` draws the shared job console and
        // RETURNS whenever a job id is active, so without that suppression the
        // console would paint over the question and the user would see no modal
        // at all while their keys answered one. Drives the real `ui::draw`
        // path, not `draw_serve_wizard` directly, so the suppression is
        // actually exercised; reverting the `overlays.rs` hunk fails here.
        //
        // What the suppression costs is asserted here too, so the name cannot
        // drift from the screen: falling through to `draw_serve_wizard` means
        // the backdrop behind the question is the wizard's own static form, not
        // the live console the user was watching. That is intended — the swap
        // lasts one keystroke and `Deny` restores the full console — but it is
        // a swap, not an overlay, and the test says which.
        use crate::app::AppState;
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut state = AppState::new("t".into(), "default-dark".into());
        state.jobs.apply(StateEvent::StartJob {
            id: "job".into(),
            cmd: "rocm".into(),
            args: vec!["serve".into(), "m".into()],
        });
        state.serve_wizard = Some(ServeWizardState {
            model: "m".into(),
            active_job: Some("job".into()),
            detach_confirm: Some(ApprovalChoice::Deny),
            ..Default::default()
        });
        assert!(
            state.active_job_id().is_none(),
            "the confirm modal owns the overlay, so no console job is active"
        );

        let backend = TestBackend::new(140, 45);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| crate::ui::draw(f, &mut state)).unwrap();
        let screen: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();

        assert!(
            screen.contains("leave running serve for m?"),
            "the detach-confirm question must be on screen:\n{screen}"
        );
        assert!(
            screen.contains("Leaving now can hide a startup failure"),
            "the modal's reasons must be on screen:\n{screen}"
        );
        assert!(
            !screen.contains("Ctrl+C cancel"),
            "the shared job console must not be drawn over the modal:\n{screen}"
        );
        assert!(
            screen.contains("[ Launch ]"),
            "the backdrop behind the question is the wizard's static form, not \
             the console — a string only the form draws must be on screen:\n{screen}"
        );
    }

    #[test]
    fn detach_confirm_question_has_no_stray_space_and_survives_an_empty_model() {
        assert_eq!(
            detach_running_request("m", false).title,
            "leave running serve for m?"
        );
        assert_eq!(
            detach_running_request("", false).title,
            "leave the running serve?",
            "a blank model must not render `for  ?`"
        );
    }

    #[test]
    fn focused_host_leave_says_it_stops_the_launch_and_actually_stops_it() {
        // AGENTS.md: a claim about what the app just did is asserted together
        // with the thing it did. The modal is the only warning the user gets
        // before approving, and in a focused host approving does NOT leave the
        // job running in the background — there is no background. So the same
        // test reads the rendered wording and then checks the job's fate.
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let (mut wiz, mut jobs) = wizard_on_running_console_in(ServeWizardState::focused_host());
        let job_id = wiz.as_ref().unwrap().active_job.clone().unwrap();
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        assert!(
            wiz.as_ref().unwrap().detach_confirm.is_some(),
            "Esc raises the confirmation instead of leaving"
        );

        let backend = TestBackend::new(140, 45);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            draw_serve_wizard(
                f,
                f.area(),
                wiz.as_ref().unwrap(),
                &jobs,
                &[],
                &Theme::from_name("default"),
            );
        })
        .unwrap();
        let screen: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(
            screen.contains("leaving STOPS this launch"),
            "a focused host must say leaving stops the launch:\n{screen}"
        );
        assert!(
            !screen.contains("Approve: leave this screen now."),
            "the dashboard's 'just leave the screen' promise must not survive \
             into a window that has no background:\n{screen}"
        );
        // The one thing leaving does NOT stop. `service_launch::spawn` starts a
        // managed engine session-detached, so a server that already came up
        // outlives this window holding its port and GPU. Unasserted, "leaving
        // STOPS this launch" reads as stopping that server too, and the user
        // goes looking for a port nothing released.
        assert!(
            screen.contains("keeps running"),
            "the modal must say an already-started managed server survives \
             leaving:\n{screen}"
        );

        // Approve: the overlay closes (tripping the focused-exit gate) AND the
        // job is stopped through the shared console teardown, rather than being
        // left for `kill_on_drop` to truncate once the runtime goes away.
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.is_none(), "approving leaves the focused host");
        assert_eq!(
            jobs.job(&job_id).map(|j| &j.status),
            Some(&rocm_dash_core::state::JobStatus::Cancelled),
            "the launch job must be cancelled on the way out"
        );
    }

    #[test]
    fn dashboard_leave_still_backgrounds_the_launch_and_says_so() {
        // The other half of the same contract: in the dashboard the app
        // survives, so leaving really does keep the job running — the wording
        // and the job's fate both stay exactly as they were.
        let (mut wiz, mut jobs) = wizard_on_running_console();
        let job_id = wiz.as_ref().unwrap().active_job.clone().unwrap();
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        let body = detach_running_request("m", false).body.join("\n");
        assert!(
            body.contains("Approve: leave this screen now."),
            "the dashboard keeps its own wording: {body}"
        );
        assert!(
            !body.contains("STOPS"),
            "the dashboard must not claim leaving stops the launch: {body}"
        );

        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert!(wiz.is_none(), "approving leaves the wizard");
        assert_eq!(
            jobs.job(&job_id).map(|j| &j.status),
            Some(&rocm_dash_core::state::JobStatus::Running),
            "the dashboard's job keeps running in the background"
        );
    }

    #[test]
    fn relaunch_while_prior_job_running_surfaces_message_not_stale_console() {
        // The reducer no-ops a StartJob for a still-running id. spawn_serve must
        // NOT claim success (set active_job) when no SpawnJob was emitted.
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();

        // First launch of "qwen": real spawn.
        for k in typed("qwen") {
            on_key(&mut wiz, &mut jobs, &[], k);
        }
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Char('y')));
        assert_eq!(
            wiz.as_ref().unwrap().active_job.as_deref(),
            Some("serve-qwen")
        );

        // Simulate the user closing + reopening the overlay (fresh state) while
        // the "serve-qwen" job is still Running in the shared job model.
        let mut wiz2 = Some(ServeWizardState::default());
        for k in typed("qwen") {
            on_key(&mut wiz2, &mut jobs, &[], k);
        }
        wiz2.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz2, &mut jobs, &[], key(KeyCode::Enter));
        let fx = on_key(&mut wiz2, &mut jobs, &[], key(KeyCode::Char('y')));
        // No new SpawnJob, no stale console, an informative message instead.
        assert!(fx.is_empty(), "no double-spawn for a running id");
        let w = wiz2.as_ref().unwrap();
        assert!(w.active_job.is_none(), "must not point at the stale job");
        assert!(
            w.message
                .as_deref()
                .unwrap_or("")
                .contains("already running")
        );
        assert_eq!(jobs.jobs.len(), 1, "still just the one job");
    }

    // ------------------------------------------------------- picker / browser

    #[test]
    fn tab_on_model_opens_folder_browser() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Tab));
        assert!(wiz.as_ref().unwrap().browser.is_some());
        // Esc inside the browser closes the browser, not the overlay.
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Esc));
        assert!(wiz.as_ref().unwrap().browser.is_none());
        assert!(wiz.is_some());
    }

    #[test]
    fn enter_on_model_opens_picker_and_choice_fills_model_only() {
        let recipes = vec![ModelRecipeSummary {
            id: "GLM-4".into(),
            aliases: vec!["glm".into()],
            task: "chat".into(),
            preferred_engine: Some("vllm".into()),
            unavailable_reason: None,
        }];
        let mut wiz = Some(ServeWizardState::default()); // field 0 = Model
        let mut jobs = State::default();
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        assert!(wiz.as_ref().unwrap().picker.is_some());
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        let w = wiz.as_ref().unwrap();
        assert!(w.picker.is_none());
        assert_eq!(w.model, "GLM-4");
        assert_eq!(
            w.engine_idx, ENGINE_AUTO,
            "a recipe never forces an engine override — the CLI resolves it"
        );
        assert_eq!(w.build_args().unwrap(), vec!["serve", "GLM-4"]);
    }

    #[test]
    fn enter_on_model_advances_when_no_recipes() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        assert!(wiz.as_ref().unwrap().picker.is_none());
        assert_eq!(
            wiz.as_ref().unwrap().current_field(),
            Field::Advanced,
            "Enter advances to the disclosure row"
        );
    }

    #[test]
    fn picker_opens_pre_filtered_by_typed_model_text() {
        let recipes = vec![
            ModelRecipeSummary {
                id: "Qwen3-4B".into(),
                aliases: vec!["qwen".into()],
                task: "chat".into(),
                preferred_engine: None,
                unavailable_reason: None,
            },
            ModelRecipeSummary {
                id: "GLM-4".into(),
                aliases: vec!["glm".into()],
                task: "chat".into(),
                preferred_engine: None,
                unavailable_reason: None,
            },
        ];
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        for k in typed("qwen") {
            on_key(&mut wiz, &mut jobs, &recipes, k);
        }
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        let picker = wiz.as_ref().unwrap().picker.as_ref().unwrap();
        assert_eq!(picker.query, "qwen");
        assert_eq!(picker.filtered(&recipes).len(), 1, "pre-narrowed to Qwen");
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        assert_eq!(wiz.as_ref().unwrap().model, "Qwen3-4B");
    }

    #[test]
    fn picker_esc_returns_to_form_without_changing_model() {
        let recipes = vec![ModelRecipeSummary {
            id: "GLM-4".into(),
            aliases: vec![],
            task: "chat".into(),
            preferred_engine: None,
            unavailable_reason: None,
        }];
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Enter));
        on_key(&mut wiz, &mut jobs, &recipes, key(KeyCode::Esc));
        let w = wiz.as_ref().unwrap();
        assert!(w.picker.is_none());
        assert!(w.model.is_empty());
        assert!(wiz.is_some(), "picker Esc keeps the wizard open");
    }

    // ---------------------------------------------------------------- render

    fn render(w: &ServeWizardState, jobs: &State) -> String {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(120, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw_serve_wizard(f, f.area(), w, jobs, &[], &theme))
            .unwrap();
        let buf = term.backend().buffer().clone();
        buf.content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    /// A rendered form row starts with the 2-cell focus marker and an
    /// 8-cell-padded label, so `Mode` is `"Mode    "` and can never be matched
    /// by the `Model` row. Bare substrings are not precise enough here.
    fn row_label(label: &str) -> String {
        format!("{label:<8}")
    }

    #[test]
    fn collapsed_render_shows_only_model_advanced_and_launch() {
        let w = ServeWizardState::default();
        let out = render(&w, &State::default());
        assert!(out.contains("Serve a model"), "titled overlay");
        assert!(out.contains(&row_label("Model")), "model row");
        assert!(out.contains("Advanced settings ▸"), "collapsed disclosure");
        assert!(out.contains("Automatic"), "automatic summary");
        assert!(out.contains("[ Launch ]"), "launch action");
        for hidden in ["Engine", "Device", "Host", "Port", "Mode"] {
            assert!(
                !out.contains(&row_label(hidden)),
                "{hidden} row must stay hidden: {out:?}"
            );
        }
    }

    #[test]
    fn expanded_render_inlines_the_advanced_rows_without_a_second_modal() {
        let w = ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        };
        let out = render(&w, &State::default());
        assert!(out.contains("Advanced settings ▾"), "expanded disclosure");
        for shown in ["Model", "Engine", "Device", "Host", "Port", "Mode"] {
            assert!(
                out.contains(&row_label(shown)),
                "{shown} row missing: {out:?}"
            );
        }
        assert!(out.contains("[ Launch ]"), "launch action");
        // Role affordances: chevrons for choices, brackets for editable text,
        // plain read-only text for the GPU-required policy.
        assert!(out.contains("‹ automatic ›"), "choice chevrons: {out:?}");
        assert!(out.contains("[127.0.0.1]"), "editable brackets: {out:?}");
        assert!(
            out.contains(DEVICE_POLICY),
            "read-only device text: {out:?}"
        );
        assert!(!out.contains("Review:"), "no second modal");
    }

    #[test]
    fn engine_only_override_summarises_as_customized() {
        let w = ServeWizardState {
            engine_idx: ENGINE_AUTO + 1,
            ..Default::default()
        };
        assert!(w.is_customized());
        assert_eq!(w.advanced_summary(), "Customized");
    }

    #[test]
    fn foreground_only_form_summarises_as_customized() {
        let w = ServeWizardState {
            managed: false,
            ..Default::default()
        };
        assert!(w.is_customized());
        assert_eq!(w.advanced_summary(), "Customized");
    }

    #[test]
    fn loopback_name_with_automatic_port_summarises_as_needing_attention() {
        let w = ServeWizardState {
            model: "m".into(),
            host: "localhost".into(),
            ..Default::default()
        };
        assert!(w.build_args().is_err(), "launch is refused");
        assert_eq!(w.advanced_summary(), "Customized · port needs attention");
    }

    #[test]
    fn committing_a_bad_port_restates_the_port_complaint() {
        let mut wiz = Some(ServeWizardState {
            model: "m".into(),
            advanced_expanded: true,
            port_mode: PortMode::Custom,
            port: "abc".into(),
            message: Some("port `abc` is not a valid 1-65535 value".into()),
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Port);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for c in typed("99999") {
            on_key(&mut wiz, &mut jobs, &[], c);
        }
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        let w = wiz.as_ref().unwrap();
        assert_eq!(
            w.message.as_deref(),
            Some("port `99999` is not a valid 1-65535 value"),
            "the complaint is re-stated for the value just committed"
        );
    }

    #[test]
    fn open_editor_renders_the_typed_text() {
        let mut wiz = Some(ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        });
        let mut jobs = State::default();
        focus_field(wiz.as_mut().unwrap(), Field::Host);
        feed(&mut wiz, &mut jobs, &[KeyCode::Enter]);
        for c in typed("nope") {
            on_key(&mut wiz, &mut jobs, &[], c);
        }
        let out = render(wiz.as_ref().unwrap(), &jobs);
        assert!(
            out.contains("nope"),
            "typed text must be on screen: {out:?}"
        );
    }

    #[test]
    fn collapsed_render_reports_a_broken_hidden_port() {
        let w = ServeWizardState {
            model: "m".into(),
            port_mode: PortMode::Custom,
            port: "abc".into(),
            ..Default::default()
        };
        let out = render(&w, &State::default());
        assert!(out.contains("port needs attention"), "{out:?}");
    }

    #[test]
    fn footer_names_the_role_of_the_focused_row() {
        let mut w = ServeWizardState {
            advanced_expanded: true,
            ..Default::default()
        };
        w.focus(Field::Engine);
        assert!(render(&w, &State::default()).contains("choice"));
        w.focus(Field::Device);
        assert!(render(&w, &State::default()).contains("read only"));
        w.focus(Field::Host);
        assert!(render(&w, &State::default()).contains("editable"));
        // Port names the direction it would move in, not a generic pair.
        w.focus(Field::Port);
        assert!(render(&w, &State::default()).contains("choice · ←→ switch to custom"));
        w.port_mode = PortMode::Custom;
        assert!(
            render(&w, &State::default())
                .contains("choice · ←→ back to automatic · Enter to edit the port")
        );
        w.focus(Field::Host);
        let host = w.host.clone();
        w.editor = Some(InlineEditor::new(Field::Host, &host));
        assert!(render(&w, &State::default()).contains("Esc cancel"));
    }

    #[test]
    fn no_generic_change_footer_remains() {
        let w = ServeWizardState::default();
        assert!(!render(&w, &State::default()).contains("←→ change"));
    }

    #[test]
    fn snapshot_shows_approval_modal_on_launch() {
        let mut wiz = Some(ServeWizardState::default());
        let mut jobs = State::default();
        wiz.as_mut().unwrap().model = "qwen".into();
        wiz.as_mut().unwrap().focus(Field::Launch);
        on_key(&mut wiz, &mut jobs, &[], key(KeyCode::Enter));
        let out = render(wiz.as_ref().unwrap(), &jobs);
        assert!(out.contains("Review:"), "approval modal shown");
        assert!(out.contains("serve"), "describes the gated launch");
        assert!(out.contains("Approve"), "approve button present");
        assert!(out.contains("endpoint shown after launch"), "{out:?}");
    }
}
