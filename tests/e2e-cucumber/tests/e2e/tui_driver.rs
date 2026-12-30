// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Black-box driver for the interactive dash/chat TUI.
//!
//! The rest of the suite spawns `rocm` with piped stdin/stdout via
//! `std::process::Command`. That cannot exercise the interactive dashboard (e.g.
//! the chat privacy notice): the CLI enters the crossterm raw-mode event loop
//! when both stdin and stdout are a real terminal
//! (`rocm_core::interactive_terminal`), and a pipe is not.
//!
//! This driver closes that gap the way a user's terminal does: it spawns the
//! real binary under a pseudo-terminal (`portable-pty`), feeds keystrokes to the
//! master side, and parses the emitted byte stream into an emulated screen grid
//! (`vt100`). Assertions read the *current visible screen* — the same thing a
//! user sees — not the raw output bytes, so stale/erased frames or partial
//! escape sequences can't cause false matches.
//!
//! It stays black-box: it drives the compiled binary and reads its terminal
//! output, importing nothing from the product crates.

use std::ffi::OsString;
use std::io::{Read, Write};
use std::num::NonZeroU16;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use portable_pty::{Child, CommandBuilder, MasterPty, PtySize, native_pty_system};

use e2e_cucumber::paced_download::is_intermediate_download_progress_frame;
use e2e_cucumber::panic_capture::panic_message;
use e2e_cucumber::pty_parent_env::apply_terminal_env;
use e2e_cucumber::quit_and_wait::{ExitPoll, QuitError, quit_and_wait as retry_quit_and_wait};
use e2e_cucumber::reader_failure::{ReaderFailure, ReaderFailureObservation};
use e2e_cucumber::send_until::{RetryTiming, TerminalState, send_until as retry_send_until};
use e2e_cucumber::terminal_size::resize_screen_then_pty;

use crate::E2eWorld;

/// Fixed terminal geometry. Pinning the size keeps layout (and therefore the
/// text we assert on) deterministic across hosts, independent of the ambient
/// terminal.
const ROWS: u16 = 24;
const COLS: u16 = 80;
/// Taller geometry for journeys that assert rows below the dashboard's summary
/// cards (managed instances and live serving metrics).
const DETAIL_ROWS: u16 = 40;
const DETAIL_COLS: u16 = 120;
/// Short enough that the instance-detail popup's `launch_args`/`env_vars`
/// panes can't fit even the demo fixtures' handful of entries, forcing
/// `render_body` to report a nonzero max scroll and the footer's `↑/↓ scroll`
/// hint to appear — the only way to exercise that hint end to end, since the
/// demo containers (`rocm-dash-daemon`'s `CONTAINERS`) don't carry enough
/// launch_args/env_vars to overflow the popup at `ROWS`/`COLS` or
/// `DETAIL_ROWS`/`DETAIL_COLS`, both of which only ever *enlarge* it.
const OVERFLOW_ROWS: u16 = 20;
const OVERFLOW_COLS: u16 = 90;
/// Matches `rocm_dash_tui::ui::dock::{WIDE_ROWS, WIDE_COLS}` — the geometry the
/// dock switches its GPU panel into the wide layout at.
const WIDE_ROWS: u16 = 45;
const WIDE_COLS: u16 = 180;
/// Tall enough that the Observe tab's Bench section, the last of its four
/// stacked sections, has room for its rows table under the rollup.
const TALL_ROWS: u16 = 100;
/// Short enough that the Esc menu's modal can no longer fit the big ROCm
/// wordmark plus all three rows, so `ui::menu` has to take its compact
/// fallback. The modal is `centered_rect(50, 70, 60, 17, area)`, i.e. 70% of
/// the screen height capped at 17, so twelve rows give it eight — under the
/// `MENU_ITEMS_Y + MENU_ITEM_COUNT` the logo layout needs. The width is left at
/// `COLS` because only the height is what ROCMAI-1042 is about.
const SHORT_ROWS: u16 = 12;
const SHORT_COLS: u16 = COLS;
/// Narrow enough that the chat tab's transcript panel (`NARROW_CHAT_COLS - 4`
/// once the outlined tab frame takes its border — see
/// `ui::tabs::draw_tab_panel`) lands at panel width 30, the exact width
/// `a_narrowed_placeholder_title_never_strands_the_bare_placeholder`
/// (`crates/rocm-dash-tui/src/ui/tabs/chat.rs`) uses for the narrowed
/// "(model unknown)" stand-in. Rows are left at the default: only the width
/// budget `transcript_title` reasons about is under test here.
const NARROW_CHAT_COLS: u16 = 34;
const NARROW_CHAT_ROWS: u16 = ROWS;

/// The initial geometry as `vt100` wants it (`NonZeroU16`); the constants above
/// stay `u16` because `PtySize` takes that. A zero here fails the build.
const VT_ROWS: NonZeroU16 = NonZeroU16::new(ROWS).expect("ROWS must be non-zero");
const VT_COLS: NonZeroU16 = NonZeroU16::new(COLS).expect("COLS must be non-zero");

/// Lines of scrollback the emulated screen retains behind the visible grid.
///
/// This does **not** change what [`TuiSession::screen_text`] returns. `vt100`
/// keeps the scrollback offset at 0 — the live view — unless something moves
/// it, and [`TuiSession::transcript_text`] is the only reader here that ever
/// does, restoring the offset before it releases the lock. So every existing
/// assertion still sees exactly the visible screen a user would.
///
/// What it buys is that a row scrolling off the top is *retained* rather than
/// discarded. With 0 lines of it a scrolled-off row read as absent whether or
/// not it was ever actually cleared, which silently turned a positive assertion
/// into a timeout and a negative one into a tautology — see
/// [`TuiSession::grow_rows`], which exists to work around exactly that for
/// journeys that can afford a taller screen.
///
/// `serve-74` and its `serve-6x`/`serve-7x` siblings cannot afford it: they
/// assert on a failure headline whose distance from the bottom of the screen
/// depends on how long the engine's log excerpt happens to be, which is not
/// fixed. 2000 lines is far more than any scenario here emits, and costs only
/// retained rows.
const VT_SCROLLBACK: usize = 2000;

/// `(rows, cols)` of `screen` as plain `u16`s. Read the size through this, not
/// `Screen::size`, which returns `NonZeroU16`s.
fn screen_size(screen: &vt100::Screen) -> (u16, u16) {
    let (rows, cols) = screen.size();
    (rows.get(), cols.get())
}

/// How often `wait_for_*` re-checks the screen/process while waiting. This is a
/// poll cadence, not a fixed readiness sleep: every wait has a deadline and
/// returns the instant its condition holds.
const POLL_INTERVAL: Duration = Duration::from_millis(20);
/// How long [`TuiSession::send_until`] waits for a key to take effect before
/// sending it again. Long enough that a busy host is not spammed with repeats,
/// short enough that several attempts fit inside a normal step timeout.
const KEY_RESEND_INTERVAL: Duration = Duration::from_millis(500);
/// Maximum time to let the PTY reader consume the child's final frame after the
/// process exits. This is bounded so a misbehaving PTY cannot stall a scenario.
const DRAIN_TIMEOUT: Duration = Duration::from_millis(250);

/// Default budget for a single wait. Generous enough for a cold dash start
/// plus the embedded-daemon connect, while still turning a genuine hang into a
/// prompt, diagnosable failure rather than a CI-timeout.
///
/// Most waits spend it in wall-clock time. [`TuiSession::send_until`] and
/// [`TuiSession::quit_and_wait`] act on what they read, so they spend it in
/// time they were polled: time the harness leaves them unpolled is added to
/// their deadline, up to a wall-clock cap of
/// [`WALL_CLOCK_CAP_FACTOR`](e2e_cucumber::polled_deadline::WALL_CLOCK_CAP_FACTOR)
/// times the budget.
const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Budget for a single wait, overridable with `E2E_TUI_TIMEOUT_SECS`; see
/// [`DEFAULT_TIMEOUT_SECS`] for which waits spend it in wall-clock time.
///
/// Mirrors `E2E_SERVE_TIMEOUT_SECS` in `serving_steps.rs`: the assertion is
/// right, the budget is what varies by host. The self-hosted Strix lanes share
/// one physical machine, so a TUI frame that renders well inside 30s on an idle
/// runner can miss it when a sibling lane is loading a model on the same box —
/// which shows up as an unrelated-looking flake, not as a real hang.
///
/// Deliberately a wait budget and not a retry: a genuine hang must still fail.
#[must_use]
pub fn default_timeout() -> Duration {
    Duration::from_secs(
        std::env::var("E2E_TUI_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|secs| *secs > 0)
            .unwrap_or(DEFAULT_TIMEOUT_SECS),
    )
}

/// A termination signal a scenario can deliver to the live TUI, paired with the
/// conventional `128 + signo` exit code the dashboard's signal handler reports
/// after restoring the terminal (SIGINT → 130, SIGTERM → 143).
#[derive(Debug, Clone, Copy)]
pub enum TermSignal {
    /// SIGTERM — a supervisor stopping the dashboard (`kill <pid>`).
    Term,
    /// SIGINT — an externally delivered `kill -INT` from another process.
    ///
    /// Deliberately NOT described as "the Ctrl-C gesture": while the TUI holds
    /// the terminal in raw mode the driver's `ISIG` translation is off, so a
    /// typed Ctrl-C never becomes a SIGINT. That gesture is a different code
    /// path and is covered by [`TuiSession::press_ctrl_c_and_wait`].
    Int,
}

impl TermSignal {
    /// The `kill(1)` name (`TERM`/`INT`), used to deliver the signal to the
    /// child by pid.
    const fn kill_name(self) -> &'static str {
        match self {
            Self::Term => "TERM",
            Self::Int => "INT",
        }
    }
}

/// Marker text from the dash's quit-confirm prompt (issue #145), drawn as
/// part of its title when a model is still serving. Shared with
/// `dash_steps`'s `Then` step for the prompt so the two can't drift apart.
pub(crate) const QUIT_CONFIRM_MARKER: &str = "quit anyway";

#[derive(Default)]
struct TerminalCallbacks {
    clipboard: Vec<u8>,
}

impl vt100::Callbacks for TerminalCallbacks {
    fn copy_to_clipboard(&mut self, _: &mut vt100::Screen, _: &[u8], data: &[u8]) {
        self.clipboard = data.to_vec();
    }
}

/// A running `rocm` TUI attached to a pseudo-terminal.
pub struct TuiSession {
    child: Box<dyn Child + Send + Sync>,
    writer: Box<dyn Write + Send>,
    /// The emulated screen, updated continuously by the reader thread.
    parser: Arc<Mutex<vt100::Parser<TerminalCallbacks>>>,
    reader_stop: Arc<AtomicBool>,
    reader: Option<JoinHandle<()>>,
    /// Published by the reader thread if `vt100::Parser::process` panics. Keeps
    /// terminal failure state after the one-time diagnostic is consumed, so a
    /// retry cannot lose the cause while the reader thread is still finishing.
    reader_failure: Arc<ReaderFailure>,
    /// Kept alive for the lifetime of the session: the reader/writer are cloned
    /// from it, and dropping it early would close the PTY.
    master: Box<dyn MasterPty + Send>,
    /// `true` once the child has been reaped, so `Drop` doesn't kill/wait twice.
    finished: bool,
    /// Guards a single coverage record per session.
    recorded: bool,
    /// Whether this is a chat session (`rocm chat`) — chat quits via the `/quit`
    /// slash command while the input is focused, whereas the dashboard quits with
    /// a bare `q` (which chat would otherwise consume as typed input).
    is_chat: bool,
    scenario: Option<String>,
    argv: Vec<String>,
    /// Exit code observed by [`deliver_signal_and_wait`],
    /// [`press_ctrl_c_and_wait`] or [`quit_and_wait`], read back by a
    /// scenario's `Then` steps once the child has been reaped.
    observed_exit_code: Option<i32>,
}

impl std::fmt::Debug for TuiSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TuiSession")
            .field("argv", &self.argv)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl TuiSession {
    /// Spawn `rocm <args>` under a fresh PTY with the scenario's isolated
    /// environment. The child renders into the emulated screen immediately; use
    /// [`wait_for_screen`](Self::wait_for_screen) to synchronise before asserting.
    pub fn spawn(world: &E2eWorld, args: &[&str]) -> Result<Self, String> {
        Self::spawn_binary(world, crate::rocm_binary(), args)
    }

    /// As [`spawn`](Self::spawn), but overlays `extra_env` onto the child only.
    ///
    /// A step needs this when a `Given` has planted scenario-owned state that
    /// only the piped `run_rocm_with_env` path would otherwise pick up, since
    /// [`pty_env`]'s `HOME`/lack of `SHELL` are the PTY's own isolation rather
    /// than that state. The sole caller today is the `fix`-prompt step in
    /// `diagnose_steps.rs`, which overrides `HOME`/`SHELL` so the fix resolves
    /// to the shell rc file its `Given` wrote.
    ///
    /// Not the route a test-only CLI switch takes: `ROCM_E2E_SIMULATE_OOM_LAUNCH`
    /// and friends go onto `world.command_env`, which plain [`spawn`](Self::spawn)
    /// already applies, so they need no overlay here.
    ///
    /// The vars are applied per-child on the `CommandBuilder`, never via the
    /// shared process environment, so concurrent scenarios on the no-GPU lane
    /// cannot observe each other's overrides.
    pub fn spawn_with_env(
        world: &E2eWorld,
        args: &[&str],
        extra_env: &[(&str, &str)],
    ) -> Result<Self, String> {
        Self::spawn_binary_with_env(world, crate::rocm_binary(), args, extra_env, None)
    }

    /// Wait for `question` on the screen, send `keys` as the answer and wait for
    /// the process to exit, returning its exit code. The screen is then what the
    /// user was left looking at.
    ///
    /// For a command that asks `[y/N]`: the piped harness can never reach the
    /// question, because with no terminal the command is refused before asking.
    /// The caller spawns the session first, so no `&E2eWorld` is held across an
    /// await here: `E2eWorld` is not `Sync`, and that future would not be `Send`.
    pub async fn answer(&mut self, question: &str, keys: &str) -> Result<i32, String> {
        self.wait_for_screen(question, default_timeout())
            .await
            .map_err(|e| format!("the question never appeared: {e}"))?;
        self.send(keys)
            .map_err(|e| format!("failed to answer the question: {e}"))?;
        self.wait_for_exit_code(default_timeout())
            .await
            .map_err(|e| format!("the CLI never exited after the answer: {e}"))
    }

    /// Like [`spawn`](Self::spawn), but spawned with `dir` as the child's
    /// working directory. Without this, portable-pty's `CommandBuilder`
    /// never inherits the harness's own cwd on Unix — it falls back to
    /// `$HOME`, which is already this scenario's isolated `HOME` (see
    /// [`pty_env`]). On Windows it falls back to `%USERPROFILE%` when that
    /// names a real directory — the real host profile, not this scenario's
    /// isolation — and only inherits the harness's own cwd (via a null
    /// `lpCurrentDirectory` to `CreateProcessW`) when `%USERPROFILE%` is
    /// unset or not a directory. `spawn_in` makes the cwd an arbitrary,
    /// explicit choice — independent of `HOME`/`USERPROFILE` overrides, and
    /// the only reliable control on Windows — for driving a UI flow that
    /// resolves its initial path via `std::env::current_dir()`: onboarding's
    /// Adopt-existing folder browser does this unconditionally (see
    /// dash-25); its Configure-path sibling does the same only when nothing
    /// is already staged.
    pub fn spawn_in(world: &E2eWorld, args: &[&str], dir: &Path) -> Result<Self, String> {
        Self::spawn_binary_with_env(world, crate::rocm_binary(), args, &[], Some(dir))
    }

    /// Spawn a specific `rocm` binary under a fresh PTY.
    ///
    /// Most scenarios use [`spawn`](Self::spawn) and exercise the harness-built
    /// binary. Install-lifecycle scenarios use this entry point so the terminal
    /// journey executes the binary copied by the real installer instead.
    pub fn spawn_binary(
        world: &E2eWorld,
        binary: impl AsRef<std::ffi::OsStr>,
        args: &[&str],
    ) -> Result<Self, String> {
        Self::spawn_binary_with_env(world, binary, args, &[], None)
    }

    /// Backing implementation of [`spawn_binary`] / [`spawn_with_env`]: spawn
    /// `binary <args>` under a PTY with the isolated environment, then overlay
    /// `extra_env` on the child.
    fn spawn_binary_with_env(
        world: &E2eWorld,
        binary: impl AsRef<std::ffi::OsStr>,
        args: &[&str],
        extra_env: &[(&str, &str)],
        cwd: Option<&Path>,
    ) -> Result<Self, String> {
        let pair = native_pty_system()
            .openpty(PtySize {
                rows: ROWS,
                cols: COLS,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| format!("openpty failed: {e}"))?;

        let mut cmd = CommandBuilder::new(binary);
        for arg in args {
            cmd.arg(arg);
        }
        if let Some(dir) = cwd {
            // portable-pty 0.9.0 silently filters a non-directory cwd and
            // falls back per the doc comment above, with no error, so check
            // it ourselves rather than let a typo'd or not-yet-created
            // target spawn somewhere else without saying so.
            if !dir.is_dir() {
                return Err(format!("cwd {} is not a directory", dir.display()));
            }
            cmd.cwd(dir);
        }
        // The child's environment is `apply_terminal_env`'s: the order of its
        // layers and what a PTY must not inherit are decided there, where a
        // plain `#[test]` can cover them. The scenario layer is assembled here:
        // the world's isolation, the PTY-only isolation, then the `Given`
        // fixtures (which apply to PTY commands as they do to the piped
        // `run_rocm_with_scenario_env` path). `extra_env` is the caller's own
        // overrides, e.g. a `Given` step's HOME/SHELL for state it planted.
        let scenario = world
            .isolate_env()
            .into_iter()
            .chain(world.pty_env())
            .map(|(key, value)| (OsString::from(key), value))
            .chain(
                world
                    .command_env
                    .iter()
                    .map(|(key, value)| (OsString::from(key), value.clone())),
            );
        let step_overrides = extra_env
            .iter()
            .map(|(key, value)| (OsString::from(key), OsString::from(value)));
        // As `isolate_cmd` does for piped runs, the shell's own values of
        // `AMBIENT_ENV_TO_CLEAR` are not inherited; a scenario can still set one.
        // `CommandBuilder::new` has already copied the process environment, so
        // the copy is removed as well as left out of `inherited`.
        for key in crate::AMBIENT_ENV_TO_CLEAR {
            cmd.env_remove(key);
        }
        let inherited = std::env::vars_os()
            .filter(|(key, _)| !crate::AMBIENT_ENV_TO_CLEAR.iter().any(|k| key == *k));
        apply_terminal_env(&mut cmd, inherited, scenario, step_overrides, ROWS, COLS);

        let mut child = pair
            .slave
            .spawn_command(cmd)
            .map_err(|e| format!("failed to spawn rocm under a pty: {e}"))?;
        // Drop the slave in the parent: only the child needs it. Keeping it open
        // would prevent the reader from seeing EOF when the child exits.
        drop(pair.slave);

        // `Child` does not kill the process on drop. Reap it if either remaining
        // fallible setup step fails before `TuiSession` takes ownership.
        let mut reap_orphan = |error: String| -> String {
            let _ = child.kill();
            let _ = child.wait();
            error
        };
        let reader = pair
            .master
            .try_clone_reader()
            .map_err(|e| reap_orphan(format!("failed to clone pty reader: {e}")))?;
        let writer = pair
            .master
            .take_writer()
            .map_err(|e| reap_orphan(format!("failed to take pty writer: {e}")))?;

        let parser = Arc::new(Mutex::new(vt100::Parser::new_with_callbacks(
            VT_ROWS,
            VT_COLS,
            VT_SCROLLBACK,
            TerminalCallbacks::default(),
        )));
        let reader_stop = Arc::new(AtomicBool::new(false));
        let reader_failure = Arc::new(ReaderFailure::default());
        let reader = spawn_reader(
            reader,
            Arc::clone(&parser),
            Arc::clone(&reader_stop),
            Arc::clone(&reader_failure),
        );

        Ok(Self {
            child,
            writer,
            parser,
            reader_stop,
            reader: Some(reader),
            reader_failure,
            master: pair.master,
            finished: false,
            recorded: false,
            is_chat: args.first() == Some(&"chat"),
            scenario: world.current_scenario.clone(),
            argv: args.iter().map(|s| (*s).to_string()).collect(),
            observed_exit_code: None,
        })
    }

    /// Whether the child has exited and been reaped successfully by a wait.
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// The current visible screen as plain text (one row per line). `vt100` has
    /// already resolved escape sequences and styling into cells, so this is
    /// exactly what a user sees — color/attribute independent.
    pub fn screen_text(&self) -> String {
        self.screen_snapshot().0
    }

    pub fn copied_text(&self) -> Vec<u8> {
        use base64::Engine as _;
        let parser = self
            .parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        base64::engine::general_purpose::STANDARD
            .decode(&parser.callbacks().clipboard)
            .expect("valid OSC 52 clipboard payload")
    }

    /// Everything the child has painted that the emulator still holds: the
    /// retained scrollback, oldest first, then the visible screen.
    ///
    /// Use this instead of [`Self::screen_text`] when the row an assertion
    /// needs may have scrolled off the top, and the scenario cannot simply
    /// [`Self::grow_rows`] to keep it on screen — because how far the row sits
    /// from the bottom is not fixed. `rocm serve`'s failure report is the case:
    /// it quotes a slice of the engine's own log, so a long excerpt pushes the
    /// headline above the top of a 24-row screen and a short one does not. That
    /// is why `serve-74` passed locally and failed in CI on the same commit.
    ///
    /// Reading this is worth more than a wider screen for *negative*
    /// assertions too: on the visible screen alone, text that scrolled away
    /// reads as absent, so "the failure does not say X" passes for the wrong
    /// reason. Here it has to actually not have been written.
    ///
    /// Takes `&self` — the parser is behind the session's mutex, and the
    /// scrollback offset this moves is put back to the live view before the
    /// lock is released, so no other reader can observe it shifted.
    ///
    /// The walk itself is
    /// [`e2e_cucumber::vt_transcript::transcript_of`], split out so it can be
    /// driven by a bare parser with no PTY and its ordering and
    /// no-duplication guarantees pinned directly: every caller here only
    /// substring-matches the result, which catches a dropped line but not a
    /// repeated one. All that is added here is the lock the walk runs under.
    pub fn transcript_text(&self) -> String {
        let mut p = self
            .parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        e2e_cucumber::vt_transcript::transcript_of(&mut p)
    }

    /// Whether the top-left cell carries the dimmed-backdrop wash a popup
    /// overlay paints behind itself (`grey_overlay`'s fixed RGB(0x1c, 0x1e,
    /// 0x22)). Popups drawn via `centered_rect` always leave a pad outside
    /// the frame, and the top-left corner falls in that pad, so this is a
    /// reliable proxy for "the screen behind the popup was dimmed" without
    /// importing the product crate's own color constant. Unlike
    /// `screen_text`, this deliberately inspects style, not just text content.
    ///
    /// This check is only as good as its two hardcoded assumptions: the
    /// `(0, 0)` corner and the literal wash RGB. If a future popup's geometry
    /// ever grows to cover the corner, or `grey_overlay`'s color constant
    /// changes, this silently stops discriminating (always false) instead of
    /// failing loudly — keep both in sync with `grey_overlay` and
    /// `centered_rect` if either changes.
    ///
    /// HARD INVARIANT this relies on: `WASH` must never equal any theme's
    /// plain `bg` (see the `bg:` fields in
    /// `crates/rocm-dash-tui/src/ui/theme.rs`) — if it ever did, an
    /// undimmed screen would misreport as dimmed and this assertion would
    /// pass for the wrong reason. This is intentionally *not* enforced here
    /// with a second hardcoded RGB (that would just trade one magic-number
    /// coupling for two); if you touch either `WASH` or a theme's `bg`,
    /// diff them against each other by hand.
    pub fn corner_backdrop_is_dimmed(&self) -> bool {
        const WASH: vt100::Color = vt100::Color::Rgb(0x1c, 0x1e, 0x22);
        let p = self
            .parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cell = p
            .screen()
            .cell(0, 0)
            .expect("screen (0, 0) must exist once a screen has been rendered");
        cell.bgcolor() == WASH
    }

    /// The foreground color of `needle` on every screen row that contains both
    /// `anchor` and `needle`, in row order; empty if there is no such row. A row
    /// that carries the anchor but not the needle is never read, so the result
    /// does not depend on which panel draws the anchor first. Matches cell by
    /// cell, so a wide glyph earlier in the row cannot shift the column.
    /// Style-aware, unlike `screen_text`.
    pub fn foregrounds_in_rows_with(&self, anchor: &str, needle: &str) -> Vec<vt100::Color> {
        let wanted: Vec<String> = needle.chars().map(|c| c.to_string()).collect();
        let p = self
            .parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let screen = p.screen();
        let (_, cols) = screen_size(screen);
        screen
            .rows(0, cols)
            .enumerate()
            .filter(|(_, text)| text.contains(anchor) && text.contains(needle))
            .filter_map(|(row, _)| {
                let row = row as u16;
                (0..cols).find_map(|col| {
                    let matches = wanted.iter().enumerate().all(|(i, ch)| {
                        screen
                            .cell(row, col + i as u16)
                            .is_some_and(|cell| cell.contents() == *ch)
                    });
                    matches.then(|| screen.cell(row, col).map(vt100::Cell::fgcolor))?
                })
            })
            .collect()
    }

    fn screen_snapshot(&self) -> (String, (u16, u16)) {
        // Recover a poisoned lock rather than defaulting to a blank screen: the
        // parser's data is still valid even if some other thread panicked while
        // holding the lock (the reader thread never panics while holding it —
        // see `spawn_reader` — but recovering here keeps this robust regardless).
        // A silent blank default would otherwise masquerade as "nothing rendered
        // yet" and burn the full poll timeout instead of failing immediately.
        let p = self
            .parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (p.screen().contents(), screen_size(p.screen()))
    }

    fn framed_screen(&self) -> String {
        let (screen, (rows, cols)) = self.screen_snapshot();
        format!("--- last screen ({cols}x{rows}) ---\n{screen}\n--- end screen ---")
    }

    /// Reconstructs a popup's own body text as one word-wrap-undone string,
    /// immune to the host's incidental terminal width budget — unlike
    /// `screen_text()`, which hands back the raw grid with `Wrap`-induced row
    /// breaks still in it and sibling panels' text still occupying the same
    /// physical rows the popup's own content wrapped onto (PR #707 review,
    /// 2026-10-16: a long enough host temp path wrapped a quoted argument
    /// across rows and a single-row substring match on the raw grid timed
    /// out even though the popup rendered it correctly).
    ///
    /// Stays black-box like the rest of this driver (see the module doc):
    /// it finds the popup's own left/right content columns from the
    /// rendered title row itself, not from replicating `centered_rect`'s
    /// layout math, so it tracks the real geometry regardless of future
    /// layout changes.
    ///
    /// `title_bar` is the exact title text passed to `draw_popup_frame`
    /// (e.g. `"Review: <req.title>"` for an approval popup) — not the
    /// popup's whole border row, just the text inside it. The title row is
    /// rendered `╭─╮<title_bar>╭───...───╮` (`panel::popup`'s "rounded +
    /// notch" framing: a short decorative notch directly left of the title,
    /// then the rest of the border running to the box's own right corner).
    /// The left column is found by a fixed 3-column offset from the title
    /// text, not a walk (see the inline comment on `left` — it is an exact
    /// invariant of how the notch is stamped); the right column has no such
    /// invariant and is found by walking forward through border characters
    /// to the box's own closing corner. Body
    /// rows run from just below the title row to just above the row
    /// carrying the literal `"Approve ("` button label; each is sliced to
    /// that same column span, discarding whatever sibling panels draw
    /// outside it on those same physical rows.
    ///
    /// Rejoining those slices is not a uniform single space per break:
    /// `Wrap` only breaks at a word boundary when the *next* word doesn't
    /// fit, which leaves that row's own trailing cells blank — so a row
    /// with no trailing blank was a hard mid-word split instead (a single
    /// token wider than the whole popup, e.g. a long host path with no
    /// spaces in it), and concatenating two such slices with an inserted
    /// space would corrupt the very thing being reconstructed. So: a row
    /// that ends with trailing blank gets a join space before the next
    /// row's content; a row that fills every column of its own slice does
    /// not. (A word-boundary wrap landing exactly flush with zero leftover
    /// width is the one case this can't tell apart from a hard split, and
    /// reads as the latter — rare enough, and low-stakes enough for a test
    /// assertion, not to be worth a more elaborate signal.) The whole
    /// result is whitespace-normalized afterward regardless, so this makes
    /// no claim about the exact rendered spacing beyond reconstructing the
    /// one real space a word-boundary wrap consumed — which is all
    /// `wait_for_popup_body_where`'s callers need.
    fn popup_body_text(&self, title_bar: &str) -> Result<String, String> {
        const BORDER: [char; 3] = ['─', '╭', '╮'];

        let (screen, _) = self.screen_snapshot();
        let rows: Vec<&str> = screen.split('\n').collect();
        let title_row_idx = rows
            .iter()
            .position(|r| r.contains(title_bar))
            .ok_or_else(|| format!("no row contains the popup title {title_bar:?}"))?;
        let title_row: Vec<char> = rows[title_row_idx].chars().collect();
        let title_start_bytes = rows[title_row_idx]
            .find(title_bar)
            .expect("just matched via contains");
        // Byte offset from `find` -> char offset: box-drawing glyphs are
        // multi-byte UTF-8 but exactly one terminal column each, so the two
        // only agree on plain ASCII.
        let title_start = rows[title_row_idx][..title_start_bytes].chars().count();

        // Exact, not a walk: `panel::stamp_title` always stamps its left
        // bracket at `area.x + 2` regardless of title length (`lb = area.x +
        // 2` in `crates/rocm-dash-tui/src/ui/panel.rs`), with the true box
        // corner at `area.x` and exactly one dash between them — so the true
        // left corner is always exactly 3 columns before the title text,
        // never more, regardless of what sits further left on this row (an
        // outer box's own border could in principle be flush against this
        // one with no gap; the fixed offset is immune to that, where an
        // open-ended border-character walk would not be). Fail loudly if a
        // future rendering change breaks this invariant rather than
        // silently trusting whatever a walk happened to find.
        if title_start < 3 {
            return Err(format!(
                "popup title {title_bar:?} starts at column {title_start}, too close to the row start for the expected 3-column left notch"
            ));
        }
        let left = title_start - 3;
        if title_row[left..title_start] != ['╭', '─', '╮'] {
            return Err(format!(
                "expected the popup's own left notch '╭─╮' immediately before {title_bar:?}, found {:?} at columns {left}..{title_start}",
                title_row[left..title_start].iter().collect::<String>()
            ));
        }

        let title_end = title_start + title_bar.chars().count();
        // The right-hand side has no equivalent fixed offset (unlike the
        // left notch, it depends on the box's own width, which this
        // black-box driver does not know) — stamp_title's right bracket sits
        // at `lb + 1 + label_w`, then dashes run to the box's own true right
        // corner, however far that is. So this walks through border
        // characters the way the left side used to, with no corresponding
        // exact-offset check to close the same over-walk gap: if an outer
        // box's border ever sat flush against this one's right edge with no
        // gap, this would walk into it undetected. Not currently reachable
        // (every nested popup in this app leaves a gap), so left as a weaker
        // check until that stops holding.
        let mut right = title_end;
        while right < title_row.len() && BORDER.contains(&title_row[right]) {
            right += 1;
        }
        right = right.saturating_sub(1);
        if right < title_end || title_row.get(right) != Some(&'╮') {
            return Err(format!(
                "expected the popup's own right corner '╮' immediately (through border characters only) after {title_bar:?}, found {:?} at column {right}",
                title_row.get(right)
            ));
        }

        let mut reconstructed = String::new();
        let mut pending_join_space = false;
        for row in rows.iter().skip(title_row_idx + 1) {
            if row.contains("Approve (") {
                break;
            }
            let chars: Vec<char> = row.chars().collect();
            if left + 1 >= right || right > chars.len() {
                continue;
            }
            let slice: String = chars[left + 1..right].iter().collect();
            let trimmed = slice.trim_end();
            if pending_join_space && !reconstructed.is_empty() {
                reconstructed.push(' ');
            }
            reconstructed.push_str(trimmed);
            pending_join_space = trimmed.len() < slice.len();
        }
        Ok(reconstructed
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "))
    }

    /// Take the reader thread's recorded panic message, if any, clearing it so
    /// it's only reported once. Checked on every poll in `wait_for_screen`/
    /// `wait_for_exit` so a reader-thread fault surfaces immediately with a
    /// direct diagnostic instead of a 30s timeout over a screen that stopped
    /// updating for an unexplained reason.
    fn take_reader_panic(&self) -> Option<String> {
        self.reader_failure.take_message()
    }

    /// Like [`Self::use_detail_size`], but keeps the standard 80-column width
    /// and only grows the row count.
    ///
    /// For a journey whose later output (e.g. a multi-line install summary)
    /// would otherwise scroll an earlier row off the visible 24-row screen
    /// before an assertion can read it. [`Self::screen_text`] reads only the
    /// visible grid, so a scrolled-off row reads as absent there whether or not
    /// it was ever actually cleared, silently turning a negative assertion
    /// (e.g. "this spinner line is gone") into a tautology. The screen does
    /// retain [`VT_SCROLLBACK`] lines behind it, but only
    /// [`Self::transcript_text`] reads them — growing the screen is the better
    /// answer whenever the content has a known, bounded height, because it also
    /// keeps the assertion looking at what a user would actually see.
    /// Widening to `DETAIL_COLS` would also change how much of a
    /// long label fits before truncation, which is exactly what some of
    /// these journeys are testing — so only rows grow here.
    pub fn grow_rows(&mut self, rows: u16) -> Result<(), String> {
        self.resize_to(rows, COLS)
    }

    /// Resize both the real PTY and the emulated screen to `rows`x`cols`. The
    /// application receives the normal terminal resize event; assertions
    /// continue to inspect exactly what a user would see at the new geometry.
    ///
    /// The emulated screen is resized first and the PTY second, through
    /// [`resize_screen_then_pty`]: the other order lets the application's
    /// redraw for the new size be parsed by the old, narrower screen whenever
    /// this thread is descheduled between the two calls, which corrupts the
    /// screen for good (see that function).
    fn resize_to(&mut self, rows: u16, cols: u16) -> Result<(), String> {
        let master = &self.master;
        resize_screen_then_pty(&self.parser, rows, cols, || {
            master
                .resize(PtySize {
                    rows,
                    cols,
                    pixel_width: 0,
                    pixel_height: 0,
                })
                .map_err(|e| format!("failed to resize pty: {e}"))
        })
    }

    /// Enlarge to [`DETAIL_ROWS`]x[`DETAIL_COLS`], for journeys that assert
    /// rows below the dashboard's summary cards.
    pub fn use_detail_size(&mut self) -> Result<(), String> {
        self.resize_to(DETAIL_ROWS, DETAIL_COLS)
    }

    /// Enlarge to [`WIDE_ROWS`]x[`WIDE_COLS`], the geometry the dock's GPU
    /// panel needs to render its wide layout (see `dock::is_wide`).
    pub fn use_wide_size(&mut self) -> Result<(), String> {
        self.resize_to(WIDE_ROWS, WIDE_COLS)
    }

    /// Enlarge to [`TALL_ROWS`]x[`WIDE_COLS`], so the Observe tab shows the
    /// Bench section's rows table.
    pub fn use_tall_size(&mut self) -> Result<(), String> {
        self.resize_to(TALL_ROWS, WIDE_COLS)
    }

    /// Shrink to [`OVERFLOW_ROWS`]x[`OVERFLOW_COLS`] — small enough that the
    /// instance-detail popup's `launch_args`/`env_vars` panes can't fit the
    /// demo fixtures' entries, forcing a scrollable body.
    pub fn use_overflow_size(&mut self) -> Result<(), String> {
        self.resize_to(OVERFLOW_ROWS, OVERFLOW_COLS)
    }

    /// Shrink to [`SHORT_ROWS`]x[`SHORT_COLS`] — too short for the Esc menu's
    /// logo layout, which is the geometry ROCMAI-1042 reported an empty modal
    /// at.
    pub fn use_short_size(&mut self) -> Result<(), String> {
        self.resize_to(SHORT_ROWS, SHORT_COLS)
    }

    /// Shrink to [`NARROW_CHAT_ROWS`]x[`NARROW_CHAT_COLS`] — narrow enough
    /// that the chat tab's transcript title can no longer carry the
    /// unresolved-model suffix and has to fall back to its short stand-in.
    pub fn use_narrow_chat_size(&mut self) -> Result<(), String> {
        self.resize_to(NARROW_CHAT_ROWS, NARROW_CHAT_COLS)
    }

    /// Write raw bytes to the terminal (keystrokes/text). `Enter` is `"\r"`.
    pub fn send(&mut self, bytes: &str) -> Result<(), String> {
        self.writer
            .write_all(bytes.as_bytes())
            .and_then(|()| self.writer.flush())
            .map_err(|e| format!("failed to write to pty: {e}"))
    }

    /// Retrieve a terminal failure that landed after a wait's final poll but
    /// before the retry loop decides whether another key is safe to send.
    fn terminal_state_after_wait(&mut self, marker: &str) -> TerminalState {
        let reader_finished = self
            .reader
            .as_ref()
            .is_some_and(std::thread::JoinHandle::is_finished);
        let reader_failure = self.reader_failure.observe();
        if let ReaderFailureObservation::Message(panic_message) = &reader_failure {
            return TerminalState::Failed(format!(
                "pty reader thread panicked while waiting for {marker:?}: {panic_message}\n{}",
                self.framed_screen()
            ));
        }
        if self.finished {
            return TerminalState::Stopped;
        }
        match self.child.try_wait() {
            Ok(Some(status)) => {
                self.finished = true;
                self.record_once(i32::try_from(status.exit_code()).unwrap_or(-1));
                TerminalState::Failed(format!(
                    "process exited ({status:?}) before {marker:?} appeared.\n{}",
                    self.framed_screen()
                ))
            }
            Ok(None) => match reader_failure {
                ReaderFailureObservation::FailedWithoutMessage => TerminalState::Stopped,
                ReaderFailureObservation::Running if reader_finished => TerminalState::Stopped,
                ReaderFailureObservation::Running => TerminalState::Running,
                ReaderFailureObservation::Message(_) => unreachable!("handled above"),
            },
            Err(error) => TerminalState::Failed(format!("failed to poll TUI child: {error}")),
        }
    }

    /// Send `bytes` until the screen shows `marker`, re-sending every
    /// [`KEY_RESEND_INTERVAL`] until the deadline.
    ///
    /// A bare [`send`](Self::send) writes into the pseudo-terminal whether or
    /// not the application is reading yet, so a keystroke typed during startup
    /// can be consumed by whatever holds the terminal at that moment and never
    /// reach the event loop. The key is then simply lost — nothing retries it,
    /// and the scenario fails much later, in an assertion about a view it never
    /// left. Re-sending until the expected view appears makes the step depend on
    /// the application having acted on the key rather than on it having been
    /// ready when the key was written.
    ///
    /// Like [`quit_and_wait`](Self::quit_and_wait), `timeout` is time this step
    /// was polled, up to a wall-clock cap of
    /// [`WALL_CLOCK_CAP_FACTOR`](e2e_cucumber::polled_deadline::WALL_CLOCK_CAP_FACTOR)
    /// times `timeout`.
    ///
    /// Only safe for idempotent keys (a tab jump, not a toggle): the key is
    /// always sent at least once, and further copies may still be queued in the
    /// terminal when the marker appears, so the application may act on it again
    /// after this returns.
    pub async fn send_until(
        &mut self,
        bytes: &str,
        marker: &str,
        timeout: Duration,
    ) -> Result<(), String> {
        retry_send_until(
            self,
            bytes,
            marker,
            RetryTiming {
                timeout,
                resend_interval: KEY_RESEND_INTERVAL,
                poll_interval: POLL_INTERVAL,
            },
            Self::send,
            |session, marker, attempt| Box::pin(session.wait_for_screen(marker, attempt)),
            Self::terminal_state_after_wait,
        )
        .await
    }

    /// Poll the current screen until it contains `marker`, or fail with a
    /// deadline that includes the last screen for diagnosis. Also fails fast if
    /// the child exits before the marker appears.
    ///
    /// This only gates on the action you're waiting *for* if `marker` is
    /// genuinely absent before it — the marker is tested before the first
    /// sleep, so a call whose marker is already on screen returns
    /// immediately and proves nothing about what happens afterward. A step
    /// that re-waits on a marker a prior step already waited for is a silent
    /// no-op, not a barrier.
    pub async fn wait_for_screen(&mut self, marker: &str, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.screen_text().contains(marker) {
                return Ok(());
            }
            if let Some(panic_message) = self.take_reader_panic() {
                return Err(format!(
                    "pty reader thread panicked while waiting for {marker:?}: {panic_message}\n{}",
                    self.framed_screen()
                ));
            }
            // If the process is gone, let the reader drain the final frame for a
            // short bounded window. A single poll is not enough when a large frame
            // is still buffered behind the process exit notification.
            if let Ok(Some(status)) = self.child.try_wait() {
                self.finished = true;
                self.record_once(i32::try_from(status.exit_code()).unwrap_or(-1));
                if self.drain_final_frame(Some(marker)).await? {
                    return Ok(());
                }
                return Err(format!(
                    "process exited ({status:?}) before {marker:?} appeared.\n{}",
                    self.framed_screen()
                ));
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out after {timeout:?} waiting for {marker:?}.\n{}",
                    self.framed_screen()
                ));
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Wait until `marker` no longer appears on screen — the inverse of
    /// [`wait_for_screen`](Self::wait_for_screen). Use this after a keystroke
    /// that should dismiss an overlay whose absence is the only signal of
    /// success (there is no positive marker for "menu didn't open").
    ///
    /// Only meaningful once the marker has been seen on screen: an absence is
    /// trivially true of a marker that never appeared, so the caller must have
    /// asserted its presence first. A child that exits first is a failure
    /// rather than a success - the final frame a dead process leaves behind
    /// would satisfy any absence, which is why
    /// [`wait_for_screen_where`](Self::wait_for_screen_where) — the loop this
    /// spells a common case of — checks the child before the screen.
    pub async fn wait_until_gone(&mut self, marker: &str, timeout: Duration) -> Result<(), String> {
        self.wait_for_screen_where(
            &format!("{marker:?} leaves the screen"),
            |screen| !screen.contains(marker),
            timeout,
        )
        .await
    }

    /// Poll the current screen until `is_ready` accepts it, with the same
    /// fail-fast diagnostics as [`wait_for_screen`](Self::wait_for_screen): a
    /// reader-thread panic or a child that exits mid-wait is reported as itself
    /// rather than as a timeout against the frozen last screen.
    ///
    /// The general form of `wait_for_screen`, for evidence a frame is current
    /// that is not "it contains this string" — a table cell that changed or
    /// cleared, or a marker the frame stopped showing. `describe` names the
    /// condition being waited on and is quoted in every diagnostic.
    ///
    /// Unlike `wait_for_screen`, the liveness checks run *before* the predicate,
    /// and deliberately so. The order is only observable on a poll where one of
    /// them fires — the child has exited, or the reader thread has panicked —
    /// and there that check returns before the predicate is ever consulted, so
    /// the only outcome the ordering can change is a would-be success into a
    /// named "process exited" or reader-panic error, never the reverse. That
    /// direction is the safe one whatever shape the predicate has,
    /// and it is the necessary one for the conditions this form mostly
    /// expresses — an absence, or a cleared cell, is satisfied by accident by
    /// the near-empty frame a dead process leaves behind, so a predicate checked
    /// first would report a crash as success.
    ///
    /// The cost falls on predicates that require something to be *present*
    /// (a cell that must still be rendered, only with a different value): if
    /// such a condition first holds in the frame the child left behind, this
    /// reports the exit instead. The positive form can afford the opposite
    /// order — and drains the final frame after `try_wait`, via
    /// [`drain_final_frame`](Self::drain_final_frame) — because a marker
    /// that appeared as the child exited did genuinely appear. Here that
    /// recovery is given up on purpose: a diagnosed exit is worth more than a
    /// condition that only ever held in a dying process's last frame.
    pub async fn wait_for_screen_where(
        &mut self,
        describe: &str,
        mut is_ready: impl FnMut(&str) -> bool,
        timeout: Duration,
    ) -> Result<(), String> {
        self.wait_for_terminal_where(describe, |tui| is_ready(&tui.screen_text()), timeout)
            .await
    }

    /// Like `wait_for_screen_where`, with access to styled terminal cells.
    pub async fn wait_for_terminal_where(
        &mut self,
        describe: &str,
        mut is_ready: impl FnMut(&Self) -> bool,
        timeout: Duration,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(panic_message) = self.take_reader_panic() {
                return Err(format!(
                    "pty reader thread panicked while waiting until {describe}: {panic_message}\n{}",
                    self.framed_screen()
                ));
            }
            if let Ok(Some(status)) = self.child.try_wait() {
                self.finished = true;
                self.record_once(i32::try_from(status.exit_code()).unwrap_or(-1));
                return Err(format!(
                    "process exited ({status:?}) before {describe}.\n{}",
                    self.framed_screen()
                ));
            }
            if is_ready(self) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out after {timeout:?} waiting until {describe}.\n{}",
                    self.framed_screen()
                ));
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Like [`wait_for_screen_where`](Self::wait_for_screen_where), but
    /// `is_ready` sees [`popup_body_text`](Self::popup_body_text)'s
    /// word-wrap-undone reconstruction of the popup titled `title_bar`
    /// instead of the raw screen grid — for a popup whose content can wrap
    /// across rows depending on the host's own, uncontrollable path
    /// lengths. A popup not yet open (or not yet matching) is "not ready"
    /// the same way an absent string is for `wait_for_screen_where`, not a
    /// hard error — [`popup_body_text`](Self::popup_body_text)'s `Err` only
    /// means try again next tick, same as the plain substring check above.
    pub async fn wait_for_popup_body_where(
        &mut self,
        describe: &str,
        title_bar: &str,
        mut is_ready: impl FnMut(&str) -> bool,
        timeout: Duration,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(panic_message) = self.take_reader_panic() {
                return Err(format!(
                    "pty reader thread panicked while waiting until {describe}: {panic_message}\n{}",
                    self.framed_screen()
                ));
            }
            if let Ok(Some(status)) = self.child.try_wait() {
                self.finished = true;
                self.record_once(i32::try_from(status.exit_code()).unwrap_or(-1));
                return Err(format!(
                    "process exited ({status:?}) before {describe}.\n{}",
                    self.framed_screen()
                ));
            }
            if matches!(self.popup_body_text(title_bar), Ok(body) if is_ready(&body)) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                // Re-derive the failure right at the timeout, rather than
                // threading it through the loop: a popup not yet open is
                // expected early on and not worth surfacing, but if this
                // specific call fails, that's the real cause of the timeout
                // and the plain screen dump alone doesn't say so.
                let extra = match self.popup_body_text(title_bar) {
                    Err(e) => format!("\nlast popup_body_text error: {e}"),
                    Ok(_) => String::new(),
                };
                return Err(format!(
                    "timed out after {timeout:?} waiting until {describe}.{extra}\n{}",
                    self.framed_screen()
                ));
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Send the quit gesture appropriate to the session and wait for a clean
    /// exit. The dashboard quits with `q`; chat quits with the `/quit` slash
    /// command (a bare `q` would be typed into the focused input instead).
    ///
    /// A bare send has no read-back, so if the quit gesture is written before
    /// the app has finished acting on whatever came just before it (e.g. right
    /// after an unsynchronized `send` like the Escape key), it can be consumed
    /// by that transient state and never reach the quit handler — the process
    /// then never exits and this hangs until `timeout`. Re-sending closes that
    /// gap the same way [`send_until`] does for screen markers: if the first
    /// attempt landed (the common case), the process has already exited by the
    /// first check and the loop never reaches a second send. What's resent
    /// each pass isn't always the same literal `gesture` either — see the
    /// quit-confirm handling below, which switches to `"y"` once the prompt is
    /// on screen — and the wait between sends doubles each pass. `timeout`
    /// is time this step was polled: time the harness leaves it unpolled is
    /// added to the deadline, up to a wall-clock cap of
    /// [`WALL_CLOCK_CAP_FACTOR`](e2e_cucumber::polled_deadline::WALL_CLOCK_CAP_FACTOR)
    /// times `timeout`.
    /// [`e2e_cucumber::quit_and_wait::quit_and_wait`] explains why the gesture
    /// is resent, why the wait doubles, and why the deadline counts only
    /// polled time.
    pub async fn quit_and_wait(&mut self, timeout: Duration) -> Result<(), String> {
        // Several fixtures leave a model serving (`simulated`/demo sessions
        // never do — `AppState::has_live_instance` always returns `false`
        // there), which opens the quit-confirm prompt (issue #145) instead of
        // exiting straight away — on `q`, and on `/quit` too: `rocm chat` is
        // the same
        // dashboard with the Chat tab focused (`run_chat` calls the same
        // `run_async`), so it renders and is gated by the identical prompt.
        // Once it's open, `q`/`Q` are read as Cancel (see `approval_key`) and
        // the prompt owns every key ahead of chat-input focus, so blindly
        // resending the normal gesture below would — for `q` — flip the
        // prompt open/closed forever instead of ever confirming it, and —
        // for `/quit\r` — type "uit" into chat as a message once the leading
        // `q` cancels the prompt. Either way it never exits.
        let gesture = if self.is_chat { "/quit\r" } else { "q" };
        let result = retry_quit_and_wait(
            self,
            gesture,
            RetryTiming {
                timeout,
                resend_interval: KEY_RESEND_INTERVAL,
                poll_interval: POLL_INTERVAL,
            },
            |session| session.screen_snapshot().0.contains(QUIT_CONFIRM_MARKER),
            Self::send,
            |session, attempt| Box::pin(session.exit_poll_within(attempt)),
        )
        .await;
        match result {
            Ok(()) => Ok(()),
            Err(QuitError::Failed(error)) => Err(error),
            Err(QuitError::TimedOut(expiry)) => Err(format!(
                "timed out after {expiry} waiting for the TUI to exit after repeating {gesture:?}.\n{}",
                self.framed_screen()
            )),
        }
    }

    /// One bounded wait of [`quit_and_wait`](Self::quit_and_wait): whether the
    /// child exited within `budget` (and how), or the reader thread failed.
    async fn exit_poll_within(&mut self, budget: Duration) -> ExitPoll {
        match self.wait_for_exit_code_within(budget).await {
            Some(0) => ExitPoll::Finished(Ok(())),
            Some(code) => ExitPoll::Finished(Err(format!(
                "TUI exited unsuccessfully (code {code}).\n{}",
                self.framed_screen()
            ))),
            None => match self.take_reader_panic() {
                Some(panic_message) => ExitPoll::Finished(Err(format!(
                    "pty reader thread panicked while waiting to quit: {panic_message}\n{}",
                    self.framed_screen()
                ))),
                None => ExitPoll::Running,
            },
        }
    }

    /// Poll for up to `budget` for the child to exit, returning its exit code
    /// if it did within that window or `None` (not a timeout error) if it
    /// didn't — used by [`quit_and_wait`](Self::quit_and_wait) to bound each
    /// resend attempt without treating "still running" as a hard failure.
    async fn wait_for_exit_code_within(&mut self, budget: Duration) -> Option<i32> {
        let deadline = Instant::now() + budget;
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                let code = i32::try_from(status.exit_code()).unwrap_or(-1);
                self.finished = true;
                self.record_once(code);
                self.observed_exit_code = Some(code);
                return Some(code);
            }
            if Instant::now() >= deadline {
                return None;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Poll until the child exits, asserting a successful (zero) exit code.
    pub async fn wait_for_exit(&mut self, timeout: Duration) -> Result<(), String> {
        match self.wait_for_exit_code(timeout).await? {
            0 => Ok(()),
            code => Err(format!(
                "TUI exited unsuccessfully (code {code}).\n{}",
                self.framed_screen()
            )),
        }
    }

    /// Waits for an intermediate (neither 0% nor 100%) download progress
    /// frame, panicking with `context` on timeout. Shared by every PTY
    /// scenario asserting a download spinner shows real progress (currently
    /// the tarball and ComfyUI download journeys) — kept here rather than
    /// duplicated per step file.
    pub async fn assert_intermediate_download_progress_frame(
        &mut self,
        context: &str,
        timeout: Duration,
    ) {
        self.wait_for_screen_where(
            "an intermediate (neither 0% nor 100%) download progress frame",
            is_intermediate_download_progress_frame,
            timeout,
        )
        .await
        .unwrap_or_else(|e| {
            panic!("intermediate download progress frame never appeared for {context}: {e}")
        });
    }

    /// Like [`wait_for_exit`](Self::wait_for_exit), but panics with `context`
    /// instead of returning a `Result` — the common case for every PTY
    /// scenario's "install exits cleanly" step.
    pub async fn assert_exits_cleanly(&mut self, context: &str, timeout: Duration) {
        self.wait_for_exit(timeout)
            .await
            .unwrap_or_else(|e| panic!("{context} did not exit cleanly: {e}"));
    }

    /// Poll until the child exits, asserting a *non-zero* exit code — the fail-
    /// fast refusal contract. Unlike [`wait_for_exit`](Self::wait_for_exit) (which
    /// requires success), this fails if the child exits 0, and — crucially — if it
    /// does not exit within `timeout`: the pre-fix `dash --replay <missing>`
    /// enters the alt-screen and hangs under a real PTY, so a timeout here is the
    /// regression, not an infrastructure flake.
    pub async fn wait_for_refusal(&mut self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.finished = true;
                    self.record_once(i32::try_from(status.exit_code()).unwrap_or(-1));
                    return if status.success() {
                        Err(format!(
                            "expected `dash --replay <missing>` to be refused, but it exited 0.\n{}",
                            self.framed_screen()
                        ))
                    } else {
                        Ok(())
                    };
                }
                Ok(None) => {}
                Err(e) => return Err(format!("failed to poll TUI child: {e}")),
            }
            if let Some(panic_message) = self.take_reader_panic() {
                return Err(format!(
                    "pty reader thread panicked while waiting for refusal: {panic_message}\n{}",
                    self.framed_screen()
                ));
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out after {timeout:?} waiting for `dash --replay <missing>` to be \
                     refused — it did not exit (pre-fix regression: the dashboard took over the \
                     terminal and hung).\n{}",
                    self.framed_screen()
                ));
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// After the child has exited (e.g. via [`wait_for_refusal`](Self::wait_for_refusal)),
    /// wait a bounded time for the reader thread to commit the final buffered
    /// frame, then return the visible screen. Lets a sibling assertion read the
    /// last error line without racing the reader draining the PTY after exit.
    pub async fn drain_final_screen(&mut self) -> String {
        let drain_deadline = Instant::now() + DRAIN_TIMEOUT;
        while Instant::now() < drain_deadline {
            if self
                .reader
                .as_ref()
                .is_some_and(std::thread::JoinHandle::is_finished)
            {
                break;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
        self.screen_text()
    }

    /// Record this invocation once for the command-coverage report (so `rocm
    /// dash` / `rocm chat` count as covered), tied to the scenario for the
    /// pass/fail join. Best-effort and idempotent.
    fn record_once(&mut self, rc: i32) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        let argv: Vec<&str> = self.argv.iter().map(String::as_str).collect();
        crate::record_command(self.scenario.as_deref(), &argv, rc, "");
    }

    /// Deliver `signal` to the child, then wait for it to exit and stash the
    /// observed exit code for the scenario's `Then` steps. Only harness faults
    /// (no pid, a failed `kill`, a reader panic, or a timeout) are surfaced as
    /// `Err`; asserting the exit *value* and terminal restoration is left to the
    /// scenario's `Then` steps, which read the code back via
    /// [`observed_exit_code`](Self::observed_exit_code) and call
    /// [`expect_terminal_restored`](Self::expect_terminal_restored).
    pub async fn deliver_signal_and_wait(
        &mut self,
        signal: TermSignal,
        timeout: Duration,
    ) -> Result<(), String> {
        let pid = self
            .child
            .process_id()
            .ok_or_else(|| "the TUI child has no pid; cannot deliver a signal".to_string())?;
        // The signal scenarios are `@requires-os:linux`, so shelling out to
        // `kill(1)` avoids pulling a `libc`/`nix` dependency into the harness
        // just to reach `kill(2)`.
        let status = std::process::Command::new("kill")
            .arg(format!("-{}", signal.kill_name()))
            .arg(pid.to_string())
            .status()
            .map_err(|e| format!("failed to run `kill -{} {pid}`: {e}", signal.kill_name()))?;
        if !status.success() {
            return Err(format!(
                "`kill -{} {pid}` exited unsuccessfully ({status})",
                signal.kill_name()
            ));
        }
        let code = self.wait_for_exit_code(timeout).await?;
        self.observed_exit_code = Some(code);
        Ok(())
    }

    /// Type a literal Ctrl-C at the TUI and wait for it to exit, stashing the
    /// observed code for the scenario's `Then` steps.
    ///
    /// Sends the raw byte `0x03` — what a terminal actually transmits for the
    /// keystroke — rather than a signal. While the TUI holds the terminal in raw
    /// mode, `ISIG` is off (and `ENABLE_PROCESSED_INPUT` on Windows), so the
    /// driver does not translate the keystroke into SIGINT and the byte arrives
    /// as an ordinary key event. That is the gesture a user performs;
    /// [`deliver_signal_and_wait`](Self::deliver_signal_and_wait) covers the
    /// externally delivered signal.
    ///
    /// What the scenario's assertions do and do not distinguish, stated plainly
    /// because the two paths converge:
    ///
    /// - The *outcome* assertions (exit code 130, terminal restored) are
    ///   byte-identical to the SIGINT scenario's, and cannot tell the paths
    ///   apart on their own.
    /// - The discrimination comes from the input plus the fact that the process
    ///   exits **at all**. Delete the key-event arm and no signal is ever
    ///   raised, so nothing ends the process and this call fails on its timeout.
    ///   That is the regression the step is here to catch, and it catches it.
    /// - It does **not** independently prove no signal was involved. That rests
    ///   on the product's own raw mode: a build that failed to enter raw mode
    ///   would leave `ISIG` on, the tty would turn `0x03` into a SIGINT, and
    ///   these same assertions would still pass via the signal handler. Probing
    ///   the pty's termios from the master side would need `libc`/`nix` in the
    ///   harness, which this module deliberately avoids (see
    ///   [`deliver_signal_and_wait`](Self::deliver_signal_and_wait), which shells
    ///   out to `kill(1)` for the same reason).
    ///
    /// As with the signal path, only harness faults are `Err`; the exit *value*
    /// and terminal restoration are asserted by the scenario's `Then` steps.
    pub async fn press_ctrl_c_and_wait(&mut self, timeout: Duration) -> Result<(), String> {
        self.send("\u{3}")?;
        let code = self.wait_for_exit_code(timeout).await?;
        self.observed_exit_code = Some(code);
        Ok(())
    }

    /// Send `bytes` once and wait for the TUI to exit, stashing the observed
    /// code for the scenario's `Then` steps. Unlike
    /// [`quit_and_wait`](Self::quit_and_wait) it never resends, so a key the TUI
    /// ignores fails on the timeout instead of being covered by a later `q`.
    pub async fn send_once_and_wait(
        &mut self,
        bytes: &str,
        timeout: Duration,
    ) -> Result<(), String> {
        self.send(bytes)?;
        let code = self.wait_for_exit_code(timeout).await?;
        self.observed_exit_code = Some(code);
        Ok(())
    }

    /// The exit code recorded by the most recent
    /// [`deliver_signal_and_wait`](Self::deliver_signal_and_wait),
    /// [`press_ctrl_c_and_wait`](Self::press_ctrl_c_and_wait),
    /// [`send_once_and_wait`](Self::send_once_and_wait) or
    /// [`quit_and_wait`](Self::quit_and_wait), read back by the scenario's
    /// `Then` step (the expected `128 + signo` value, or 0 after a quit).
    #[must_use]
    pub const fn observed_exit_code(&self) -> Option<i32> {
        self.observed_exit_code
    }

    /// Assert the terminal was restored on exit: the child left the alternate
    /// screen and made the cursor visible again. A TUI that dies on a signal
    /// without running its restore path leaves both inverted (still on the
    /// alt-screen, cursor hidden) — the broken state that needs a `reset`.
    ///
    /// Reuses the public [`in_alternate_screen`](Self::in_alternate_screen)
    /// rather than carrying a second, byte-identical alt-screen probe.
    pub fn expect_terminal_restored(&self) -> Result<(), String> {
        let on_alt = self.in_alternate_screen();
        let cursor_hidden = self.cursor_hidden();
        if on_alt || cursor_hidden {
            return Err(format!(
                "terminal was not restored on exit (alternate_screen={on_alt}, cursor_hidden={cursor_hidden}); expected the process under test to leave the alt-screen and show the cursor.\n{}",
                self.framed_screen()
            ));
        }
        Ok(())
    }

    /// Whether the emulated cursor is currently hidden.
    fn cursor_hidden(&self) -> bool {
        self.parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .screen()
            .hide_cursor()
    }

    /// Whether the emulated terminal is currently in the alternate screen — the
    /// full-screen buffer a TUI switches to with `ESC[?1049h`. For a fail-fast
    /// refusal that never takes over the terminal this must stay `false`.
    #[must_use]
    pub fn in_alternate_screen(&self) -> bool {
        self.parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .screen()
            .alternate_screen()
    }

    /// Whether the terminal's real mouse-tracking mode is currently on
    /// (ROCMAI-405): `vt100` tracks the three mode-setting DEC private modes
    /// `rocm dash` writes (`?1000`/`?1002`/`?1003`) in its own `Screen`, so
    /// this reads the PTY's actual tracking state rather than anything the
    /// dashboard claims about itself — the same reasoning
    /// [`in_alternate_screen`](Self::in_alternate_screen) and
    /// [`cursor_hidden`](Self::cursor_hidden) already rely on. It does NOT
    /// cover `?1006` (SGR mouse *encoding*, a separate `vt100` field this
    /// accessor doesn't read) or `?1015` (urxvt encoding, which `vt100`
    /// 0.18.1 does not track at all) — both are encoding details, not
    /// whether tracking itself is on.
    #[must_use]
    pub fn mouse_capture_active(&self) -> bool {
        self.parser
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .screen()
            .mouse_protocol_mode()
            != vt100::MouseProtocolMode::None
    }

    /// Poll until [`mouse_capture_active`](Self::mouse_capture_active)
    /// matches `expected`, the same synchronising-wait shape every other
    /// emitted-state read in this driver uses before asserting
    /// (`wait_for_screen`, `wait_for_refusal`) — reading the parser
    /// immediately after sending a keystroke is a race against the reader
    /// thread actually processing the response bytes.
    pub async fn wait_for_mouse_capture(
        &mut self,
        expected: bool,
        timeout: Duration,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.mouse_capture_active() == expected {
                return Ok(());
            }
            if let Some(panic_message) = self.take_reader_panic() {
                return Err(format!(
                    "pty reader thread panicked while waiting for mouse capture \
                     to become {expected}: {panic_message}"
                ));
            }
            if let Ok(Some(status)) = self.child.try_wait() {
                self.finished = true;
                self.record_once(i32::try_from(status.exit_code()).unwrap_or(-1));
                return Err(format!(
                    "process exited ({status:?}) before mouse capture became {expected}"
                ));
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out after {timeout:?} waiting for mouse capture to become {expected}"
                ));
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Poll until the child exits, returning its raw exit code regardless of
    /// whether it is zero — journeys whose success case is a specific *nonzero*
    /// code (a declined confirmation, a signal exit) need the code rather than
    /// [`wait_for_exit`](Self::wait_for_exit)'s zero-only assertion.
    ///
    /// The reader gets a bounded window to consume the final frame first: the
    /// terminal-restore sequences a signal handler emits arrive immediately
    /// before the process exits, so the parser must see them before restoration
    /// is asserted.
    ///
    /// That drain runs on *every* path through here, including callers that
    /// predate the signal scenarios ([`wait_for_exit`](Self::wait_for_exit), and
    /// through it [`quit_and_wait`](Self::quit_and_wait)). It is not gated on the
    /// caller needing it, because the frame is just as buffered after a `q` as
    /// after a signal. It ends the moment the reader thread sees EOF — the usual
    /// case, costing about one [`POLL_INTERVAL`] — with [`DRAIN_TIMEOUT`] as the
    /// ceiling a wedged PTY can impose.
    pub async fn wait_for_exit_code(&mut self, timeout: Duration) -> Result<i32, String> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.finished = true;
                    let code = i32::try_from(status.exit_code()).unwrap_or(-1);
                    self.record_once(code);
                    self.drain_final_frame(None).await?;
                    return Ok(code);
                }
                Ok(None) => {}
                Err(e) => return Err(format!("failed to poll TUI child: {e}")),
            }
            if let Some(panic_message) = self.take_reader_panic() {
                return Err(format!(
                    "pty reader thread panicked while waiting for exit: {panic_message}\n{}",
                    self.framed_screen()
                ));
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out after {timeout:?} waiting for the TUI to exit.\n{}",
                    self.framed_screen()
                ));
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Let the reader thread consume any bytes still buffered after the child
    /// exits (its final restore sequences) for a short bounded window, so the
    /// emulated screen reflects the terminal's final state before it is read. A
    /// single poll is not enough when a large frame is still buffered behind the
    /// process exit notification.
    ///
    /// The one drain loop for both exit paths, so they cannot drift: pass
    /// `stop_on: Some(marker)` to also return as soon as `marker` appears (that
    /// caller is racing the drain against a screen assertion), or `None` to just
    /// wait out the window. Returns whether `stop_on` was found; `Err` if the
    /// reader thread panicked, which must win over the caller's generic timeout
    /// or "process exited" message (and would otherwise be swallowed entirely
    /// when `Drop` runs during another unwind).
    async fn drain_final_frame(&mut self, stop_on: Option<&str>) -> Result<bool, String> {
        let found =
            |session: &Self| stop_on.is_some_and(|marker| session.screen_text().contains(marker));
        let drain_deadline = Instant::now() + DRAIN_TIMEOUT;
        loop {
            if found(self) {
                return Ok(true);
            }
            if let Some(panic_message) = self.take_reader_panic() {
                return Err(self.drain_panic_message(stop_on, &panic_message));
            }
            if self
                .reader
                .as_ref()
                .is_some_and(std::thread::JoinHandle::is_finished)
                || Instant::now() >= drain_deadline
            {
                break;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
        // Final checks after the drain window closes: the reader may have
        // committed the last frame — or panicked — between the loop's checks and
        // the `is_finished`/deadline exit, so re-read before declaring failure.
        if found(self) {
            return Ok(true);
        }
        if let Some(panic_message) = self.take_reader_panic() {
            return Err(self.drain_panic_message(stop_on, &panic_message));
        }
        Ok(false)
    }

    /// Reader-panic diagnostic for [`drain_final_frame`], naming the marker the
    /// drain was racing when there was one.
    fn drain_panic_message(&self, stop_on: Option<&str>, panic_message: &str) -> String {
        let context = stop_on.map_or_else(String::new, |marker| format!(" for {marker:?}"));
        format!(
            "pty reader thread panicked while draining the final frame{context}: {panic_message}\n{}",
            self.framed_screen()
        )
    }
}

impl Drop for TuiSession {
    fn drop(&mut self) {
        // Kill and reap the child FIRST so the slave closes and the reader thread
        // sees EOF; only then join it, so teardown can never hang on a blocked
        // read. This is the safety net for steps that panicked or returned early
        // without an explicit quit (e.g. the consent-gate scenarios).
        if !self.finished {
            let _ = self.child.kill();
            let rc = self
                .child
                .wait()
                .ok()
                .and_then(|status| i32::try_from(status.exit_code()).ok())
                .unwrap_or(-1);
            self.finished = true;
            self.record_once(rc);
        }
        self.reader_stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.reader.take() {
            // `join` returns `Err` only if the reader thread itself panicked
            // (distinct from `reader_failure`, which we publish *before* the thread
            // exits normally after catching a `p.process` panic — so `join`
            // failing here would mean some other, uncaught panic in the reader).
            // Never re-panic here: if a scenario step already panicked and this
            // `drop` is running during that unwind, turning a teardown detail
            // into a second panic would abort the process and destroy the
            // original failure's message. Log to stderr instead, and only ever
            // panic (to fail an otherwise-green test) when nothing is unwinding.
            if let Err(payload) = handle.join() {
                let message = panic_message(&payload);
                if std::thread::panicking() {
                    eprintln!(
                        "pty reader thread also panicked during teardown (suppressed to preserve the original panic): {message}"
                    );
                } else {
                    panic!("pty reader thread panicked: {message}");
                }
            } else if let Some(message) = self.take_reader_panic() {
                // The reader caught its own panic and exited cleanly (see
                // `spawn_reader`), but no `wait_for_screen`/`wait_for_exit` call
                // ever observed and reported it — surface it now rather than
                // silently dropping the diagnostic. As with the `join` branch
                // above, never turn this into a second panic while another panic
                // is already unwinding (it would abort the process and destroy
                // the original failure's message); log to stderr in that case.
                if std::thread::panicking() {
                    eprintln!(
                        "pty reader thread panicked (suppressed to preserve the original panic): {message}"
                    );
                } else {
                    panic!("pty reader thread panicked: {message}");
                }
            }
        }
    }
}

/// Continuously drain the PTY into the shared parser until EOF or stop. Runs on a
/// dedicated OS thread because PTY reads block; the assertion side only ever
/// inspects the resulting `Screen`, never the reader.
///
/// If `vt100::Parser::process` ever panics, it's caught here (rather than left
/// to unwind the reader thread silently) and published through `reader_failure`
/// before the thread exits, so `wait_for_screen`/`wait_for_exit` can fail fast
/// with the actual cause instead of quietly polling a screen that will never
/// update again.
fn spawn_reader(
    mut reader: Box<dyn Read + Send>,
    parser: Arc<Mutex<vt100::Parser<TerminalCallbacks>>>,
    stop: Arc<AtomicBool>,
    reader_failure: Arc<ReaderFailure>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        loop {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let mut p = parser
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        p.process(&buf[..n]);
                    }));
                    drop(p);
                    if let Err(payload) = result {
                        let message = panic_message(&payload);
                        reader_failure.publish(message);
                        break;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                // Any other error (e.g. EIO once the slave closes) means the
                // session is over.
                Err(_) => break,
            }
        }
    })
}
