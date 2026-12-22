// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The tick loop that drives the dashboard: `run` (set up, run, tear down) and
//! `event_loop`.
//!
//! The chat endpoint's liveness question is I/O and so cannot live in the
//! reducer: `run_endpoint_recheck` re-asks a silent endpoint on the
//! `ENDPOINT_RECHECK` cadence, and every loop iteration drains
//! `chat_probe_dispatch` into a `ClientMsg::ChatEndpointProbe` whose answer
//! comes back as an event the reducer folds in. Both sit after the `select!`
//! rather than inside its `tick.tick()` arm, so a key press, a mouse event or a
//! daemon message reaches them just as a timer tick does: the 250ms timer paces
//! the *frame*, while the recheck is paced only by `run_endpoint_recheck`'s own
//! `due`/`now` comparison.
//!
//! Terminal restoration, the shutdown latch and the termination-signal watcher
//! live in `app/terminal.rs`, the focused-host policy in `app/focus.rs`, the
//! Updates-tile check in `app/update_check.rs` and the live chat backend (its
//! startup and the edges that rebuild or call it) in `app/chat_runtime.rs`.

use std::io;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crossterm::event::{EnableMouseCapture, Event as CtEvent, EventStream, KeyEvent};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, enable_raw_mode};
use futures::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use tokio::sync::mpsc;
use tokio::time::interval;

use crate::client::{self, ClientMsg};
use crate::ui;

use super::actions::{
    apply_action, console_scroll_delta, handle_key, is_actionable_key, run_approved,
};
use super::chat::{detect_local_chat, endpoint_answers, persist_chat_endpoint};
use super::chat_runtime::ChatRuntime;
use super::chat_state::ENDPOINT_RECHECK;
use super::focus::{apply_startup_focus, focused_close_key_blocked, should_skip_daemon};
use super::scrollbar::resolve_mouse;
use super::summary::{parse_plan_result, summarize_slash_tool};
use super::terminal::{
    SHUTTING_DOWN, exit_on_ctrl_c, is_ctrl_c, lock_terminal_writer, restore_after_session,
    restore_terminal, shutdown_claimed_on, spawn_termination_watcher, write_mouse_capture_sequence,
};
use super::types::{ChatKeyCtx, ConnState, Focus, PaneFocus, ReplayState, ResolvedArgs};
use super::update_check::refresh_update_status;
use super::{ActiveTab, AppState};

type Tui = Terminal<CrosstermBackend<io::Stdout>>;

/// Hand off `ResolvedArgs`'s live registry-read seam and launcher-hosted flag
/// onto `AppState` (issue #145). This crate's own `event_loop` calls this
/// directly (rather than inlining the two assignments) so the
/// field-assignment logic itself has a synchronous unit test
/// (`seed_registry_probe_and_hosting_wires_both_fields_onto_state`) instead of
/// needing to spin up the full async terminal loop to reach it.
///
/// That unit test calls this function directly, so it does **not** cover the
/// call site in `event_loop` dropping the hand-off entirely, or passing the
/// wrong field — `run`/`event_loop` are only reachable through the full async
/// terminal loop, which only the `@requires-os:linux` e2e lane
/// (`tests/e2e-cucumber/features/dash.feature`, any scenario that opens a real
/// dashboard or chat session with a managed model present) actually drives.
fn seed_registry_probe_and_hosting(
    state: &mut AppState,
    managed_registry_probe: Option<crate::registry_probe::SharedManagedRegistryProbe>,
    launcher_hosted: bool,
) {
    state.managed_registry_probe = managed_registry_probe;
    state.launcher_hosted = launcher_hosted;
}

/// Ask an unanswered chat endpoint again, no more often than
/// [`ENDPOINT_RECHECK`].
///
/// Keeps asking while the endpoint is known silent, so a model the user
/// restarts is picked up without them leaving the tab and coming back — the
/// gesture the refusal message does not mention, because it tells them to
/// restart the model instead. It is also the only thing that asks again after a
/// question goes unanswered, which is why the gate is "has not answered" rather
/// than "is known silent" — see
/// `recheck_unanswered_chat_endpoint`. Only fires on the Chat tab, and never
/// once the endpoint has answered, so a healthy chat is asked once on arrival
/// and never again.
///
/// `due` is the last time this fired and `now` the current instant, both passed
/// in rather than read here, so the cadence and its tab gate are testable
/// without the async terminal loop that owns the real clock.
///
/// Time spent on another tab does not accrue towards the interval: `due` is held
/// at `now` while away, so arriving at Chat starts a fresh [`ENDPOINT_RECHECK`].
/// Without that hold, a *short* absence carried its spent interval across the
/// trip — leave with 3s gone and come back 2s later, and the recheck fired 2s
/// after `enter_tab`'s own arrival question, asking the same endpoint twice.
///
/// Only a short one: this runs on every loop iteration including the arrival,
/// so a longer absence was already past the interval on that first tick and
/// reset `due` there anyway.
fn run_endpoint_recheck(state: &mut AppState, due: &mut Instant, now: Instant) {
    if state.active_tab != ActiveTab::Chat {
        *due = now;
        return;
    }
    if now.duration_since(*due) < ENDPOINT_RECHECK {
        return;
    }
    *due = now;
    state.recheck_unanswered_chat_endpoint();
}

/// Whether the dashboard polls the managed-service registry for its instance
/// list. Only Windows has no daemon to send instances; a focused host draws no
/// instance list, and `--demo`/`--replay` (`replay`) must never show this
/// host's real services. `windows` is a parameter rather than a `cfg!` so the
/// gate itself is unit-tested on every platform.
const fn polls_managed_registry(focus: Option<Focus>, replay: bool, windows: bool) -> bool {
    windows && !replay && !should_skip_daemon(focus)
}

/// Logged when a registry read panics under `spawn_blocking`. Named so the
/// test asserting the warning fires cannot pass against a message that was
/// silently reworded or downgraded below WARN.
const MANAGED_REGISTRY_PROBE_PANIC: &str =
    "managed-service registry probe panicked; instance list not updated this poll";

/// Read the managed-service registry every `period` and post the live
/// services as `ClientMsg::ManagedInstances`. The probe does a blocking disk
/// read, so it runs under `spawn_blocking` rather than on the event loop — a
/// slow or antivirus-scanned services directory then delays only the next
/// poll, never a frame. The first poll is immediate, so a running service is
/// listed as soon as the dashboard opens. Ends when the receiver is dropped.
fn spawn_managed_registry_poller(
    probe: crate::registry_probe::SharedManagedRegistryProbe,
    tx: mpsc::UnboundedSender<ClientMsg>,
    period: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = interval(period);
        // A slow read must not queue a burst of catch-up polls behind it.
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            let probe = probe.clone();
            let snapshot = match tokio::task::spawn_blocking(move || probe.snapshot()).await {
                Ok(snapshot) => snapshot,
                Err(e) => {
                    // The probe panicked; keep polling rather than freezing the
                    // list — but say so. A probe that panics every tick would
                    // otherwise leave the instance list silently empty for the
                    // whole session with nothing in the log to explain it.
                    // Same shape as `client.rs`'s per-tick Windows
                    // perf-counter failure.
                    tracing::warn!(error = %e, "{MANAGED_REGISTRY_PROBE_PANIC}");
                    continue;
                }
            };
            if tx
                .send(ClientMsg::ManagedInstances(snapshot.instances))
                .is_err()
            {
                break;
            }
        }
    })
}

pub async fn run(args: ResolvedArgs) -> color_eyre::Result<()> {
    // Install the termination-signal watcher BEFORE switching the terminal into
    // raw/alternate-screen mode. A signal that arrives during startup must find
    // the listeners already registered; otherwise it takes the default
    // disposition and kills the process while the terminal is still in raw mode
    // — the exact broken-terminal state this guards against. Registration
    // failure is propagated here (via `?`), before any terminal state is
    // mutated, so we never enter raw mode without a working restore path. See
    // `spawn_termination_watcher` for the exit-code and no-unwind semantics.
    let signal_task = spawn_termination_watcher()?;

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = event_loop(&mut terminal, &args).await;

    // The session ended on its own — the signal watcher is no longer needed and
    // must not linger to fire (and re-restore/exit) after a clean return.
    // What `abort()` buys is cancelling a watcher still parked on its `.await`:
    // `spawn_termination_watcher`'s body runs straight from `await_termination`
    // into `process::exit` with no await point in between, so once the signal
    // has resolved there is nowhere for the cancellation to land. A signal
    // arriving in the instant before this call therefore still ends the process
    // with `128 + signo` instead of returning `res`. Narrow window, accepted:
    // the process is exiting either way, and the terminal is restored on both
    // paths.
    signal_task.abort();

    restore_after_session(&SHUTTING_DOWN, restore_terminal);
    res
}

/// Whether a key event must end the dashboard session: a typed Ctrl-C, unless a
/// console for a *still-running* job is displayed.
///
/// Split out of the event loop's match guard so the precedence is testable
/// without a terminal. The console exception is the whole reason this is not
/// simply [`is_ctrl_c`]: while a job is running, Ctrl+C already means "cancel
/// this running job" (`ui::job_console::on_console_key`), which is the documented
/// way to stop a focused install/serve without truncating it — killing the
/// process instead would be a regression.
///
/// That justification stops the moment the job reaches a terminal state, and the
/// exception has to stop with it. No manager clears its `active_job` on
/// completion — it is cleared only when the user dismisses the console with
/// Esc/Enter — so a finished console stays on screen indefinitely. Exempting it
/// unconditionally made Ctrl-C fall through to `on_console_key`, which emits
/// `CancelJob`, which the reducer ignores on a terminal job: the keystroke was a
/// **silent no-op**, leaving the user in raw mode on the alternate screen. Gating
/// on the job being non-terminal keeps "cancel the job" winning only while there
/// is a job left to cancel.
fn ctrl_c_should_exit(state: &AppState, k: KeyEvent) -> bool {
    let job = state.active_job_id().and_then(|id| state.jobs.job(id));
    // The uncodified invariant this predicate leans on: a manager's `active_job`
    // is the id of a job it just spawned into `state.jobs`, so the lookup above
    // resolves. Thirteen manager modules set `active_job`; nothing enforces the
    // pairing at a type level. If it ever breaks, `is_none_or` below silently
    // reads "no job console is up" and Ctrl-C would quit out from under a
    // *running* job — the one case this function exists to prevent. Assert it in
    // debug builds so a manager that sets an id without a matching job trips the
    // suite rather than shipping the wrong precedence.
    debug_assert!(
        state.active_job_id().is_none() || job.is_some(),
        "active_job id {:?} is not in the jobs map; ctrl_c_should_exit would \
         treat a live job console as absent",
        state.active_job_id()
    );
    // Reads as: no job console is up, or the one that is has already finished.
    is_ctrl_c(k) && job.is_none_or(rocm_dash_core::state::JobState::is_terminal)
}
/// Draw one dashboard frame, unless a shutdown has already been claimed on
/// `latch`.
///
/// This is the render gate. A termination may be in flight on another thread
/// (the signal watcher, or a typed Ctrl-C): the terminal is being restored, so
/// the frame must not land after the restore and undo it. See the ordering note
/// on [`restore_terminal`].
///
/// The gate itself is [`with_terminal_unless_shutting_down`], which carries the
/// ordering argument; this function is the frame that runs under it.
///
/// Extracted from the event loop's body — and parameterised over the backend and
/// the latch — purely so the gate is *testable*: a test can drive a
/// `TestBackend`, claim a local latch, and assert no cells were painted. Inlined
/// in the loop it was unreachable from any test, and deleting it turned nothing
/// red.
///
/// Focused host renders overlay-only (no header / tabs / dock / footer chrome);
/// the dashboard renders the full shell.
fn draw_frame_unless_shutting_down<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    state: &mut AppState,
    focus: Option<Focus>,
    latch: &AtomicBool,
) -> Result<(), <B as ratatui::backend::Backend>::Error> {
    with_terminal_unless_shutting_down(latch, || {
        if should_skip_daemon(focus) {
            terminal.draw(|f| ui::draw_focused(f, state)).map(|_| ())
        } else {
            terminal.draw(|f| ui::draw(f, state)).map(|_| ())
        }
    })
    .unwrap_or(Ok(()))
}

/// Run `write` with exclusive ownership of the process's one stdout, unless a
/// shutdown has already been claimed on `latch` — in which case `write` never
/// runs and `None` comes back.
///
/// The gate is the latch read **plus** [`lock_terminal_writer`], and needs
/// both. The lock is taken first and held across the whole of `write`, so a
/// concurrent restore can neither splice its bytes into the middle of it nor
/// be overtaken by its tail; the latch is then read *under* that lock, so a
/// restore that got there first suppresses `write` entirely instead of merely
/// preceding it.
///
/// Shared by both tick-loop writers — [`draw_frame_unless_shutting_down`] and
/// [`apply_mouse_capture_dispatch`] — so the two cannot drift apart and the
/// argument above is stated once.
fn with_terminal_unless_shutting_down<T>(
    latch: &AtomicBool,
    write: impl FnOnce() -> T,
) -> Option<T> {
    let _writer = lock_terminal_writer();
    if shutdown_claimed_on(latch) {
        return None;
    }
    Some(write())
}

/// Most client messages applied in one loop iteration before the next
/// repaint. High enough that a burst of streamed tokens collapses into a
/// single frame, bounded so a message flood can never starve the keyboard or
/// the tick.
const MAX_COALESCED_MSGS: usize = 256;

/// Apply one client message to the app state.
///
/// Extracted from the loop's `rx.recv()` arm so the SAME handling can be
/// replayed over the messages already queued behind it (see
/// `MAX_COALESCED_MSGS`). Every arm is a pure state mutation — nothing here
/// touches the terminal or spawns work — which is what makes draining safe.
fn apply_client_msg(state: &mut AppState, msg: ClientMsg) {
    match msg {
        ClientMsg::Connecting => state.conn = ConnState::Connecting,
        ClientMsg::Connected {
            host,
            daemon_version,
        } => state.on_connected(host, daemon_version),
        ClientMsg::Disconnected { reason } => {
            state.conn = ConnState::Disconnected { reason };
            state.latest = None;
        }
        ClientMsg::Event(ev) => state.apply_event(*ev),
        ClientMsg::HostGpuSnapshot(snap) => state.push_host_gpu_snapshot(*snap),
        ClientMsg::ManagedInstances(live) => state.set_managed_instances(live),
        ClientMsg::ReplaySeek => state.reset_for_seek(),
        ClientMsg::ReplayPosition { elapsed_s, total_s } => {
            if let Some(r) = state.replay.as_mut() {
                r.elapsed_s = elapsed_s;
                r.total_s = total_s;
            }
        }
        // A piece of the in-flight answer: extend the turn it is being
        // written into. Always ahead of the `ChatReply` that finalises it,
        // since both ride the same channel.
        ClientMsg::ChatDelta { text } => state.on_chat_delta(text),
        ClientMsg::ChatReply { text } => state.on_chat_reply(text),
        ClientMsg::SlashToolReply { text } => state.on_slash_tool_reply(text),
        ClientMsg::ChatError { message } => state.on_chat_error(message),
        ClientMsg::ChatDetectResult { offer } => state.set_detect_result(offer),
        ClientMsg::ChatEndpointProbe {
            base_url,
            epoch,
            alive,
        } => state.set_chat_probe_result(&base_url, epoch, alive),
        // A mutating tool (or slash command) surfaced an approval —
        // open the modal; nothing executes until the operator approves.
        ClientMsg::ChatApprovalRequired { intent } => state.open_approval(intent),
        // An approved action finished: append the result turn and
        // fire exactly one automatic follow-up agent turn.
        ClientMsg::ChatApprovalResult { text } => state.on_approval_result(text),
        // A `/plan` plan completed: render the review and (for a
        // complete mutating action) hand it to the approval modal.
        ClientMsg::PlanReady { text, action } => state.on_plan_ready(text, action),
    }
}

/// Whether a one-shot edge is waiting for the drain this loop runs after each
/// `select!`, and so must not have a second request applied on top of it.
///
/// Lives beside those drains rather than on `AppState`: which edges the loop
/// consumes per iteration is the loop's own fact, and a reducer cannot know it.
/// Only the edges this loop auto-drains each iteration count — a `bool` edge
/// such as `chat_dispatch` is idempotent to re-raise, so re-applying it loses
/// nothing, and `approval` waits for a key press rather than for a drain.
const fn has_unconsumed_edge(state: &AppState) -> bool {
    state.slash_tool.is_some() || state.plan_request.is_some()
}

/// Apply `msg`, then whatever is ALREADY queued behind it, and report how many
/// extra messages that was.
///
/// A streamed reply posts one message per token and the loop repaints once per
/// iteration, so without this a 50 tok/s answer costs 50 full redraws a second.
/// Draining first collapses a burst of deltas into one frame.
///
/// Two things bound the drain, and they bound different failures:
///
/// - `MAX_COALESCED_MSGS`, so a message flood cannot starve the key and tick
///   arms of the `select!` this is called from.
/// - An unconsumed one-shot edge. The loop drains `slash_tool` and
///   `plan_request` once per iteration, AFTER the `select!`; both are a single
///   `Option`, and the reducer behind each (`on_plan_ready`,
///   `open_approval`) answers a second request arriving while one is still
///   pending by discarding it with a visible error. Applying a whole batch
///   before that drain would make two `/plan` completions in one burst
///   discard the second — a race the pre-coalescing loop could not have,
///   since it drained between every message. Stopping at the first raised
///   edge restores that: the rest stay queued and the next iteration takes
///   them, one repaint later.
fn apply_and_coalesce(
    state: &mut AppState,
    msg: ClientMsg,
    rx: &mut mpsc::UnboundedReceiver<ClientMsg>,
) -> usize {
    apply_client_msg(state, msg);
    let mut drained = 0_usize;
    while drained < MAX_COALESCED_MSGS && !has_unconsumed_edge(state) {
        match rx.try_recv() {
            Ok(next) => {
                apply_client_msg(state, next);
                drained += 1;
            }
            // Empty: nothing more is waiting. Disconnected: the next `recv()`
            // returns `None` and ends the loop.
            Err(_) => break,
        }
    }
    drained
}

async fn event_loop(terminal: &mut Tui, args: &ResolvedArgs) -> color_eyre::Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<ClientMsg>();
    // Job-bridge channel (Phase 3 Wave 1): the async runtime streams
    // `StateEvent`s (JobLine/JobDone/JobErr) for operational screens here.
    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<rocm_dash_core::state::StateEvent>();
    // Retain a sender for chat replies BEFORE `tx` is moved into the client /
    // replay task below — the spawned agent task feeds replies back through the
    // same `rx.recv()` arm the daemon events already use (no new plumbing).
    let chat_tx = tx.clone();
    let replay_controller = if let Some(path) = args.replay.clone() {
        Some(crate::replay::spawn(path, tx))
    } else if should_skip_daemon(args.focus) {
        // Focused host: no daemon client. The overlay streams its own job via
        // the job-bridge and the telemetry chrome isn't drawn, so a live
        // connection would only spawn an unused embedded daemon. Drop `tx`
        // (its `chat_tx` clone keeps `rx` alive for the loop); nothing is sent.
        drop(tx);
        None
    } else {
        client::spawn(args.connect.clone(), tx);
        None
    };

    let mut events = EventStream::new();
    let mut tick = interval(Duration::from_millis(250));
    // Paces the silent-endpoint recheck. Held here rather than in `AppState`
    // so the reducer stays free of wall-clock reads.
    let mut endpoint_recheck_due = Instant::now();
    let connect_label = match &args.replay {
        Some(p) => format!(
            "replay:{}",
            p.file_name().and_then(|n| n.to_str()).unwrap_or("?")
        ),
        None => args.connect.clone(),
    };
    let mut state = AppState::new(connect_label, args.theme.clone());
    // Honor the chat-first vs dashboard launch choice (rocm-cli semantics).
    state.active_tab = args.initial_tab;
    // Serve-wizard recipe picker source (Phase 3 Wave 1), adapted by the bin.
    state.model_recipes = args.model_recipes.clone();
    // Which engines this host has no adapter for, decided by the bin from the
    // platform gate `rocm serve` enforces.
    state.unavailable_engines = args.unavailable_engines.clone();
    // Runtime manager source (Phase 3 Wave 2), adapted by the bin.
    state.runtimes = args.runtimes.clone();
    // Automations manager source (Phase 3 Wave 3), adapted by the bin.
    state.automations = args.automations.clone();
    // Tool-executor seam (Phase 2 plumbing), injected by the bin; None for
    // demo/replay/mock. Phase 3 will use it.
    state.tool_executor = args.tool_executor.clone();
    // Daemon-tailed bench CSV path for the bench-run form's default --out.
    state.bench_results_dir = args.bench_results_dir.clone();
    // Managed-service records that are no longer running, counted by the bin.
    state.services_past_attempts = args.services_past_attempts;
    // Live registry-read seam and launcher-hosting flag (issue #145).
    seed_registry_probe_and_hosting(
        &mut state,
        args.managed_registry_probe.clone(),
        args.launcher_hosted,
    );
    // Managed Lemonade install inventory, captured by the bin at launch.
    state.lemonade_managed_installed = args.lemonade_managed_installed;
    // Focused host: open exactly the overlay for the requested flow (Examine
    // also auto-runs its read-only job). `Focus::Setup` opens the onboarding
    // overlay — the same wizard `rocm bootstrap setup` routes to.
    let fx = apply_startup_focus(&mut state, args.focus);
    crate::jobs::run_effects(fx, &job_tx);
    state.replay = replay_controller.map(ReplayState::new);
    // Both `--demo` (a generated session replayed) and `--replay <file>` present
    // non-live data, so mark the session simulated for the honesty chrome.
    state.simulated = state.replay.is_some();
    if polls_managed_registry(args.focus, state.simulated, cfg!(windows))
        && let Some(probe) = args.managed_registry_probe.clone()
    {
        spawn_managed_registry_poller(probe, chat_tx.clone(), Duration::from_secs(1));
    }

    let mut chat = ChatRuntime::start(&mut state, args, &chat_tx).await;
    // Arrival work for the tab the dashboard opened on. Deferred to here
    // because `ChatRuntime::start` is what installs the chat endpoint: run at
    // the point `initial_tab` is assigned, a Chat start would find no endpoint
    // to ask about and silently skip the liveness check.
    state.enter_tab(state.active_tab);

    loop {
        draw_frame_unless_shutting_down(terminal, &mut state, args.focus, &SHUTTING_DOWN)?;
        tokio::select! {
            _ = tick.tick() => {
                // Advance the animation clock so spinners cycle even while a
                // job produces no new output.
                state.tick_count = state.tick_count.wrapping_add(1);
                // Drive the Home tab's Updates tile off a real periodic check.
                // Never in `--demo`/`--replay` sessions: simulated data must
                // never shell out or look live (see `AppState::simulated`).
                if !state.simulated {
                    let fx = refresh_update_status(&mut state);
                    crate::jobs::run_effects(fx, &job_tx);
                }
            }
            maybe_msg = rx.recv() => {
                match maybe_msg {
                    // Apply this message and whatever is already behind it, so
                    // a burst of streamed tokens costs one frame rather than
                    // one redraw per token. `apply_and_coalesce` owns the
                    // bounds.
                    Some(msg) => {
                        apply_and_coalesce(&mut state, msg, &mut rx);
                    }
                    None => break,
                }
            }
            // Job-bridge events feed the operational-screen job model (Wave 1).
            maybe_job = job_rx.recv() => {
                if let Some(ev) = maybe_job {
                    let fx = state.jobs.apply(ev);
                    crate::jobs::run_effects(fx, &job_tx);
                }
            }
            maybe_ev = events.next() => {
                match maybe_ev {
                    // Only ACT on key presses. Terminals (notably Windows
                    // Terminal / ConPTY under WSL, and any with the kitty
                    // keyboard protocol) also emit Release/Repeat events; the
                    // general `handle_key` already drops non-Press, but the
                    // operational-overlay arms below dispatch straight to their
                    // managers and would otherwise process the SAME keystroke
                    // twice. That double-fire is what made Enter in the serve
                    // wizard's model picker re-open the picker (seeding it with
                    // the just-chosen model as a filter) instead of choosing.
                    // Swallow non-Press key events here, above every key arm, so
                    // the Press-only invariant holds for overlays too.
                    Some(Ok(CtEvent::Key(k))) if !is_actionable_key(k.kind) => {
                        let _ = k;
                    }
                    // A typed Ctrl-C. Raw mode means this reaches the app as a
                    // key event and never as SIGINT / `CTRL_C_EVENT` (see
                    // `is_ctrl_c`), so the signal watcher cannot see it: without
                    // this arm the first gesture a user reaches for does nothing
                    // at all and leaves them in a raw-mode terminal. Handled
                    // above every overlay so no screen can trap it, and routed
                    // through the same restore-and-exit path a real SIGINT takes.
                    //
                    // The one exception is a displayed job console, where Ctrl+C
                    // already means "cancel this running job"
                    // (`ui::job_console::on_console_key`, dispatched by the
                    // overlay arms below). Exiting the process there would be a
                    // regression, so that established meaning wins.
                    Some(Ok(CtEvent::Key(k))) if ctrl_c_should_exit(&state, k) => {
                        exit_on_ctrl_c();
                    }
                    // The approval modal, when open, owns every remaining key
                    // (above every operational overlay and the general handler)
                    // so the operator's decision can't be pre-empted by a screen
                    // behind it. Only the Ctrl-C arm above outranks it.
                    //
                    // Spelling out the consequence, because it is the one that
                    // surprises: a typed Ctrl-C while an approval is pending
                    // QUITS the dashboard. It is not consumed by the modal and
                    // it is not a decline. That is deliberate — Ctrl-C is the
                    // gesture a user reaches for to get out of a program, and a
                    // modal that swallowed it would recreate the wedge this PR
                    // fixes (the pre-fix dashboard ignored Ctrl-C entirely and
                    // left the user in a raw-mode terminal), which is worse here
                    // than anywhere: the approval modal is exactly where someone
                    // wants out in a hurry. Nothing is lost by quitting — the
                    // pending action has NOT run (approval is what would run
                    // it), so declining and quitting leave identical state on
                    // disk; only the chat turn differs. The help surfaces say
                    // "quit" for Ctrl-C without exception for this modal, which
                    // is therefore accurate.
                    //
                    // To decline without quitting there are `n` (deny) and
                    // `Esc` / `q` (cancel) — `ui::approval::approval_key`, which
                    // ignores Ctrl-C, so without the arm above the gesture would
                    // be a silent no-op on this screen.
                    // On Approve: replay the approved action off the
                    // event loop (spawn_blocking) and post ChatApprovalResult.
                    // On Deny/Cancel: a declined turn, no execution.
                    Some(Ok(CtEvent::Key(k))) if state.approval_pending() => {
                        use crate::ui::approval::ApprovalVerdict;
                        match state.on_approval_key(k.code) {
                            Some(ApprovalVerdict::Approve) => {
                                if let Some((name, args)) = state.take_approval() {
                                    match state.tool_executor.clone() {
                                        Some(executor) => {
                                            let reply_tx = chat_tx.clone();
                                            tokio::task::spawn_blocking(move || {
                                                let text = run_approved(&executor, &name, &args);
                                                let _ = reply_tx
                                                    .send(ClientMsg::ChatApprovalResult { text });
                                            });
                                        }
                                        None => state.on_approval_result(
                                            "ROCm tools unavailable in this mode".to_string(),
                                        ),
                                    }
                                }
                            }
                            Some(ApprovalVerdict::Deny | ApprovalVerdict::Cancel) => {
                                state.on_approval_declined();
                            }
                            None => { /* cursor moved or key ignored — modal stays open */ }
                        }
                    }
                    // The quit-confirm prompt (issue #145), when open, owns
                    // every remaining key the same way the approval modal
                    // above does — nothing behind it can pre-empt the
                    // decision. Only the Ctrl-C arm above outranks it, for
                    // the same reason it outranks the approval modal.
                    Some(Ok(CtEvent::Key(k))) if state.quit_confirm_pending() => {
                        // `s`: jump to the Services overlay and stop it there,
                        // rather than only resolving an Approve/Deny/Cancel
                        // verdict. Checked first so it can't be shadowed by
                        // `resolve_quit_confirm_key`'s own key handling; it
                        // already mutated `state` (prompt closed, overlay
                        // opened) when it returns `true`, so there is nothing
                        // further to resolve for this key.
                        //
                        // `Some(false)`: Deny/Cancel already closed the prompt.
                        // `None`: cursor moved or key ignored — prompt stays open.
                        if !state.quit_confirm_open_services_key(k.code)
                            && state.resolve_quit_confirm_key(k.code) == Some(true)
                        {
                            break;
                        }
                    }
                    // De-modal back-out: on any tab, when an inline manager is
                    // open at its root screen, Esc closes it and returns focus
                    // to the Actions list — intercepted BEFORE the per-manager
                    // key arms so the manager doesn't eat Esc first. `←` is left
                    // to the manager (some use it to cycle options). See
                    // `should_pane_back_out`'s doc comment for why this is no
                    // longer gated to ROCm/Serving.
                    Some(Ok(CtEvent::Key(k))) if state.should_pane_back_out(k.code) => {
                        state.close_overlays();
                        state.pane_focus = PaneFocus::Actions;
                    }
                    // While a manager is showing its job console, the navigation
                    // keys pan the log (PgUp/PgDn = page, arrows = line). Routed
                    // BEFORE the per-manager arms (which would ignore them); the
                    // console action keys (Ctrl+C/q/Esc/Enter) are NOT scroll keys
                    // so they still fall through to `on_console_key`.
                    Some(Ok(CtEvent::Key(k)))
                        if state.has_active_console() && console_scroll_delta(k.code).is_some() =>
                    {
                        let (dv, dh) = console_scroll_delta(k.code).unwrap_or((0, 0));
                        state.scroll_console(dv, dh);
                    }
                    // Focused host only: while the hosted job is still RUNNING,
                    // swallow the console close keys (`q`, running-`Esc`) so the
                    // overlay is never nulled mid-job — which would trip the
                    // focused exit gate and tear the runtime down, killing the
                    // child via kill_on_drop (except the serve launch console,
                    // whose own confirmation modal gates leaving; see
                    // `focused_close_key_blocked`). `Ctrl+C` (cancel) and the scroll
                    // keys above still flow, so the user can always stop a job;
                    // once it is terminal, `q`/`Esc` exit normally. Routed BEFORE
                    // the per-manager arms so the manager can't close first.
                    Some(Ok(CtEvent::Key(k)))
                        if focused_close_key_blocked(&state, args.focus, k.code) => {}
                    // The services-manager overlay, when open, owns all keys
                    // (and may spawn lifecycle jobs through the job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.services.is_some() => {
                        let fx = crate::ui::services_manager::on_key(
                            &mut state.services,
                            &mut state.jobs,
                            &state.instances,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The serve-wizard overlay, when open, owns all keys (and may
                    // spawn a launch job through the job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.serve_wizard.is_some() => {
                        let fx = crate::ui::serve_wizard::on_key(
                            &mut state.serve_wizard,
                            &mut state.jobs,
                            &state.model_recipes,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The engine-manager overlay, when open, owns all keys (and
                    // may stream an install job through the job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.engine_manager.is_some() => {
                        let fx = crate::ui::engine_manager::on_key(
                            &mut state.engine_manager,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The examine overlay, when open, owns all keys. It runs the
                    // read-only `rocm examine` job and the Doctor report preview
                    // through the job-bridge. A report send runs only after an
                    // approval.
                    Some(Ok(CtEvent::Key(k))) if state.examine_manager.is_some() => {
                        let fx = crate::ui::examine_manager::on_key(
                            &mut state.examine_manager,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The update overlay, when open, owns all keys (check/preview
                    // read-only; apply gated → job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.update_manager.is_some() => {
                        let fx = crate::ui::update_manager::on_key(
                            &mut state.update_manager,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The install overlay, when open, owns all keys (dry-run
                    // read-only; install gated → job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.install_manager.is_some() => {
                        let fx = crate::ui::install_manager::on_key(
                            &mut state.install_manager,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The logs overlay, when open, owns all keys (read-only
                    // `rocm logs` through the job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.logs_view.is_some() => {
                        let fx = crate::ui::logs_view::on_key(
                            &mut state.logs_view,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The runtime manager, when open, owns all keys (refresh
                    // read-only; activate/rollback/uninstall/adopt/import gated).
                    Some(Ok(CtEvent::Key(k))) if state.runtime_manager.is_some() => {
                        let fx = crate::ui::runtime_manager::on_key(
                            &mut state.runtime_manager,
                            &state.runtimes,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The onboarding wizard, when open, owns all keys (install /
                    // adopt gated → job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.onboarding.is_some() => {
                        let fx = crate::ui::onboarding::on_key(
                            &mut state.onboarding,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The automations manager, when open, owns all keys (refresh
                    // read-only; enable/disable gated → job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.automations_manager.is_some() => {
                        let fx = crate::ui::automations_manager::on_key(
                            &mut state.automations_manager,
                            &state.automations,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The command runner, when open, owns all keys (every
                    // command gated → job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.command_screen.is_some() => {
                        let fx = crate::ui::command_screen::on_key(
                            &mut state.command_screen,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // The config & provider manager, when open, owns all keys
                    // (show read-only; provider toggles gated → job-bridge).
                    Some(Ok(CtEvent::Key(k))) if state.config_manager.is_some() => {
                        let fx = crate::ui::config_manager::on_key(
                            &mut state.config_manager,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    // Bench-run form, when open, owns all keys.
                    Some(Ok(CtEvent::Key(k))) if state.bench_run.is_some() => {
                        let fx = crate::ui::bench_run::on_key(
                            &mut state.bench_run,
                            &mut state.jobs,
                            k,
                        );
                        crate::jobs::run_effects(fx, &job_tx);
                    }
                    Some(Ok(CtEvent::Key(k))) => {
                        let chat_ctx = ChatKeyCtx {
                            focused: state.chat_focused,
                            consent: state.chat_consent,
                            offer_pending: state.chat_detect_offer.is_some(),
                        };
                        let action = handle_key(k, state.active_tab, &state.modal, chat_ctx);
                        if apply_action(&mut state, action) {
                            break;
                        }
                    }
                    Some(Ok(CtEvent::Mouse(me))) => {
                        let action = resolve_mouse(me, &state);
                        if apply_action(&mut state, action) {
                            break;
                        }
                    }
                    Some(Ok(CtEvent::Resize(_, _))) => { /* repaint */ }
                    // A terminal event-source error means the controlling
                    // terminal went away (e.g. the PTY/stdin closed) — the
                    // session is over, so quit cleanly rather than propagating a
                    // fatal error. Propagating it made `rocm chat` exit non-zero
                    // when its terminal closed before the first key was read
                    // (e.g. the acceptance PTY smoke under the embedded-daemon
                    // start delay); the legacy blocking reader treated this as
                    // end-of-session too. Mirrors the `None => break` EOF arm.
                    Some(Err(e)) => {
                        tracing::debug!(error = %e, "terminal event stream ended; quitting");
                        break;
                    }
                    None => break,
                    _ => {}
                }
            }
        }

        // A `/quit` (or `/exit`) slash command sets `should_quit` from inside
        // the reducer; honor it here (mirrors the `KeyAction::Quit` break).
        if state.should_quit {
            break;
        }

        // Focused host: the launcher hosts exactly one overlay. Once the user
        // backs out of it at root (the per-manager `on_key` set its state to
        // `None`), return so `app::run` hands control back to the launcher menu.
        // `focused_should_exit` stays `false` while any sub-popup / job console
        // keeps the overlay `Some`, so this never ejects mid-flow. No-op for the
        // dashboard (`focus == None`).
        if state.focused_should_exit(args.focus) {
            break;
        }

        // Drain a pending executor-backed read-only slash command (`/model`,
        // `/daemon`). Off-thread (spawn_blocking) so the seam's synchronous
        // execute() never blocks the async event loop; the concise summary
        // returns via ClientMsg::SlashToolReply — its own message variant, so
        // the slash-tool path never disturbs the agent's `chat_sending` flag.
        if let Some(req) = state.slash_tool.take() {
            match state.tool_executor.clone() {
                Some(executor) => {
                    let reply_tx = chat_tx.clone();
                    tokio::task::spawn_blocking(move || {
                        // One path for read-only AND mutating slash commands:
                        // `Result`/`Error` → a concise reply turn; an
                        // `ApprovalRequired` (mutating) → open the approval modal
                        // via ChatApprovalRequired (nothing executes yet).
                        let msg = match executor.execute(&req.name, &req.args) {
                            crate::tool_exec::RocmToolOutcome::ApprovalRequired(intent) => {
                                ClientMsg::ChatApprovalRequired { intent }
                            }
                            outcome => ClientMsg::SlashToolReply {
                                text: summarize_slash_tool(&req.label, &outcome),
                            },
                        };
                        let _ = reply_tx.send(msg);
                    });
                }
                None => {
                    state.on_slash_tool_reply("ROCm tools unavailable in this mode".to_string());
                }
            }
        }

        // Drain a pending `/plan` natural-language plan. Off-thread
        // (spawn_blocking) so the read-only `natural_language_plan` tool's
        // synchronous execute() never blocks the async loop. The rendered plan +
        // structured next action return via ClientMsg::PlanReady; the tool only
        // PLANS — no mutation happens here. A complete mutating action is handed
        // to the approval modal by `on_plan_ready`.
        if let Some(req) = state.plan_request.take() {
            match state.tool_executor.clone() {
                Some(executor) => {
                    let reply_tx = chat_tx.clone();
                    tokio::task::spawn_blocking(move || {
                        let args = serde_json::json!({ "request": req });
                        let msg = match executor.execute("natural_language_plan", &args) {
                            crate::tool_exec::RocmToolOutcome::Result(v) => {
                                match parse_plan_result(&v) {
                                    Some((text, action)) => ClientMsg::PlanReady { text, action },
                                    None => ClientMsg::SlashToolReply {
                                        text: "/plan: planner returned no usable plan".to_string(),
                                    },
                                }
                            }
                            crate::tool_exec::RocmToolOutcome::Error(e) => {
                                ClientMsg::SlashToolReply {
                                    text: format!("/plan failed: {e}"),
                                }
                            }
                            crate::tool_exec::RocmToolOutcome::ApprovalRequired(_) => {
                                ClientMsg::SlashToolReply {
                                    text:
                                        "/plan: planning is read-only and should not need approval"
                                            .to_string(),
                                }
                            }
                        };
                        let _ = reply_tx.send(msg);
                    });
                }
                None => {
                    state.on_slash_tool_reply("ROCm tools unavailable in this mode".to_string());
                }
            }
        }

        // The chat backend's one-shot edges: a `/provider` switch, an accepted
        // detected-local endpoint, and the submit that spawns the agent round-trip.
        chat.drain_provider_switch(&mut state, args, &chat_tx);
        chat.drain_endpoint_rebuild(&mut state, args, &chat_tx);
        chat.drain_dispatch(&mut state, &chat_tx);

        // Run the local-engine probe + `/v1/models` query on the detect edge,
        // off the reducer. Raised once by `request_detect`; result returns via
        // `ClientMsg::ChatDetectResult`.
        if state.chat_detect_dispatch {
            state.chat_detect_dispatch = false;
            let reply_tx = chat_tx.clone();
            let executor = state.tool_executor.clone();
            tokio::spawn(async move {
                let offer = detect_local_chat(executor).await;
                let _ = reply_tx.send(ClientMsg::ChatDetectResult { offer });
            });
        }

        // Ask the chat endpoint for its served models on the arrival edge, off
        // the reducer. Raised by `on_chat_tab_entered` and by the recheck
        // below; verdict returns via `ClientMsg::ChatEndpointProbe`.
        if state.chat_probe_dispatch {
            state.chat_probe_dispatch = false;
            let reply_tx = chat_tx.clone();
            let epoch = state.chat_probe_epoch;
            if let Some(base_url) = state.chat_llm.as_ref().map(|c| c.base_url.clone()) {
                tokio::spawn(async move {
                    let alive = endpoint_answers(&base_url).await;
                    let _ = reply_tx.send(ClientMsg::ChatEndpointProbe {
                        base_url,
                        epoch,
                        alive,
                    });
                });
            } else {
                // The endpoint went away between raising the edge and draining
                // it. Clear the in-flight flag so the next arrival can ask.
                state.chat_probing = false;
            }
        }

        run_endpoint_recheck(&mut state, &mut endpoint_recheck_due, Instant::now());

        // Persist the accepted endpoint on the save edge (a small synchronous
        // file write; the message surfaces success/failure on the gate is not
        // shown once Accepted, so we keep it terse via tracing + chat_detect_msg).
        if state.chat_persist_dispatch {
            state.chat_persist_dispatch = false;
            if let Some(cfg) = state.chat_llm.clone() {
                match persist_chat_endpoint(&cfg.base_url, &cfg.model) {
                    Ok(path) => {
                        tracing::info!(?path, "saved chat endpoint to config");
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "failed to save chat endpoint");
                        state.chat_detect_msg = Some(format!("could not save config: {e}"));
                    }
                }
            }
        }

        // Release/restore terminal mouse capture on the toggle edge
        // (ROCMAI-405). `apply_action` only flips `mouse_capture_enabled` and
        // raises the dispatch edge — the escape-sequence write is I/O and
        // belongs here, not in the reducer.
        apply_mouse_capture_dispatch(&mut state, &mut io::stdout(), &SHUTTING_DOWN);
    }
    Ok(())
}

/// Decide whether a pending mouse-capture toggle needs writing, and clear the
/// edge flag. Pure — the caller performs the actual escape-sequence I/O with
/// the returned value — so a test can assert the *direction* independently of
/// `write_mouse_capture_sequence`'s own byte-level test (ROCMAI-405).
const fn drain_mouse_capture_dispatch(state: &mut AppState) -> Option<bool> {
    if state.mouse_capture_dispatch {
        state.mouse_capture_dispatch = false;
        Some(state.mouse_capture_enabled)
    } else {
        None
    }
}

/// Write the escape sequence for a pending mouse-capture toggle, reverting
/// `state.mouse_capture_enabled` if the write fails so the footer's claim
/// cannot outlive a write that never reached the terminal.
///
/// Runs under the shared [`with_terminal_unless_shutting_down`] gate, for the
/// identical reason a frame does: `restore_terminal` releases the lock before
/// the signal watcher reaches `process::exit`, so a write parked on that mutex
/// can wake in the window after a teardown and emit `EnableMouseCapture` after
/// the teardown's `DisableMouseCapture` — leaving the real terminal reporting
/// mouse events after `rocm dash` has already exited.
///
/// Parameterised over the writer and the latch, for the same reason
/// `draw_frame_unless_shutting_down` is: so the whole decision + I/O +
/// failure-revert path is testable end-to-end against an in-memory sink and
/// a local latch, rather than only the byte-level shape
/// `write_mouse_capture_sequence` checks in isolation (ROCMAI-405). Covers
/// the Unix path only — on Windows, crossterm's `EnableMouseCapture`/
/// `DisableMouseCapture` report `is_ansi_code_supported() == false` and
/// `execute!` takes the WinAPI console-mode branch instead of writing bytes
/// to `out`, so this is verified only by hand there.
fn apply_mouse_capture_dispatch<W: io::Write>(
    state: &mut AppState,
    out: &mut W,
    latch: &AtomicBool,
) {
    let Some(enabled) = drain_mouse_capture_dispatch(state) else {
        return;
    };
    let Some(written) =
        with_terminal_unless_shutting_down(latch, || write_mouse_capture_sequence(out, enabled))
    else {
        return;
    };
    if let Err(e) = written {
        tracing::warn!(error = %e, "failed to write mouse-capture escape sequence");
        state.mouse_capture_enabled = !enabled;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::focus::open_overlay_for_focus;
    use super::super::terminal::claim_shutdown;
    use super::super::test_support::{press, st};
    use crate::app::{ChatRole, ChatTurn};
    use crossterm::event::{KeyCode, KeyModifiers};

    /// The chat arms of [`apply_client_msg`] route to the reducer each message
    /// means, in the order the channel delivers them.
    ///
    /// Worth pinning on its own because `apply_client_msg` is reached ONLY
    /// from `event_loop`, which no test drives: a `ChatDelta` wired to
    /// `on_chat_reply` (or dropped entirely) would compile, leave every
    /// reducer and journey test green, and still mean the dashboard never
    /// shows an answer until it is finished — the exact behaviour streaming
    /// exists to replace.
    #[test]
    fn the_chat_arms_route_each_message_to_the_reducer_it_names() {
        let mut s = st();
        s.chat.push(ChatTurn::user("how is gpu 0?"));
        s.chat_sending = true;

        apply_client_msg(
            &mut s,
            ClientMsg::ChatDelta {
                text: "GPU 0 ".into(),
            },
        );
        apply_client_msg(
            &mut s,
            ClientMsg::ChatDelta {
                text: "is healthy.".into(),
            },
        );

        assert_eq!(
            s.chat.len(),
            2,
            "both deltas belong to the one turn they are extending"
        );
        let streaming = s.chat.last().expect("the streamed turn");
        assert_eq!(streaming.role, ChatRole::Agent);
        assert_eq!(streaming.content, "GPU 0 is healthy.");
        assert!(
            s.chat_sending && s.chat_streaming(),
            "a delta must not end the request it is part of"
        );

        apply_client_msg(
            &mut s,
            ClientMsg::ChatReply {
                text: "GPU 0 is healthy.\n⚙ via: gpu_status".into(),
            },
        );

        assert_eq!(s.chat.len(), 2, "the reply finalises, it does not append");
        assert_eq!(
            s.chat.last().expect("the finished turn").content,
            "GPU 0 is healthy.\n⚙ via: gpu_status"
        );
        assert!(
            !s.chat_sending && !s.chat_streaming(),
            "the reply ends the request, reopening the input"
        );
    }

    /// A burst of deltas is applied in ONE call, so the loop repaints once for
    /// the whole burst rather than once per token — the batching the streamed
    /// reply depends on to stay cheap. `event_loop` itself is not drivable
    /// from a test (raw mode, a real terminal), which is why the drain lives
    /// in `apply_and_coalesce` and is asserted here.
    #[test]
    fn a_burst_of_deltas_is_applied_in_one_drain_rather_than_one_per_frame() {
        let mut s = st();
        s.chat.push(ChatTurn::user("how is gpu 0?"));
        s.chat_sending = true;
        let (tx, mut rx) = mpsc::unbounded_channel::<ClientMsg>();
        for piece in ["GPU ", "0 ", "is ", "healthy."] {
            tx.send(ClientMsg::ChatDelta {
                text: piece.to_string(),
            })
            .expect("the receiver is alive");
        }
        tx.send(ClientMsg::ChatReply {
            text: "GPU 0 is healthy.\n⚙ via: gpu_status".into(),
        })
        .expect("the receiver is alive");

        let first = rx.try_recv().expect("the first delta");
        let drained = apply_and_coalesce(&mut s, first, &mut rx);

        assert_eq!(
            drained, 4,
            "the other three deltas AND the reply, in one go"
        );
        assert!(
            rx.try_recv().is_err(),
            "nothing is left queued for a second frame"
        );
        assert_eq!(s.chat.len(), 2);
        assert_eq!(
            s.chat.last().expect("the finished turn").content,
            "GPU 0 is healthy.\n⚙ via: gpu_status"
        );
        assert!(!s.chat_sending);
    }

    /// The drain stops at the first unconsumed one-shot edge.
    ///
    /// `slash_tool` and `plan_request` are single `Option`s the loop empties
    /// once per iteration, after this drain; `on_plan_ready` answers a second
    /// request arriving while one is pending by discarding it with a visible
    /// error. Applying a whole batch first would therefore make two `/plan`
    /// completions in one burst lose the second — something the loop could not
    /// do before it coalesced, since it drained between every message.
    #[test]
    fn the_drain_stops_at_an_edge_the_loop_has_not_consumed_yet() {
        let mut s = st();
        let (tx, mut rx) = mpsc::unbounded_channel::<ClientMsg>();
        let plan = |name: &str| ClientMsg::PlanReady {
            text: format!("plan: {name}"),
            action: Some(crate::app::PlannedAction {
                args: vec!["install".to_string(), name.to_string()],
                approval_required: true,
                has_placeholders: false,
                provider_assisted: false,
            }),
        };
        tx.send(plan("sdk")).expect("the receiver is alive");
        tx.send(plan("runtime")).expect("the receiver is alive");

        let first = rx.try_recv().expect("the first plan");
        let drained = apply_and_coalesce(&mut s, first, &mut rx);

        assert_eq!(drained, 0, "the second plan is left for the next iteration");
        let req = s.slash_tool.as_ref().expect("the first plan's action");
        assert_eq!(req.args["args"], serde_json::json!(["install", "sdk"]));
        assert!(
            !s.chat.iter().any(|t| t.role == ChatRole::Error),
            "no plan was discarded, so nothing apologises for one: {:?}",
            s.chat
        );

        // Once the loop has taken the edge, the queued plan applies normally.
        s.slash_tool = None;
        let second = rx.try_recv().expect("the second plan");
        apply_and_coalesce(&mut s, second, &mut rx);
        let req = s.slash_tool.as_ref().expect("the second plan's action");
        assert_eq!(req.args["args"], serde_json::json!(["install", "runtime"]));
        assert!(
            !s.chat.iter().any(|t| t.role == ChatRole::Error),
            "and it is still not discarded: {:?}",
            s.chat
        );
    }

    /// A failure after some text has arrived keeps what the model really said
    /// and stops the spinner, through the arm the loop actually takes.
    #[test]
    fn the_chat_error_arm_keeps_a_partial_answer_and_stops_the_spinner() {
        let mut s = st();
        s.chat.push(ChatTurn::user("how is gpu 0?"));
        s.chat_sending = true;
        apply_client_msg(
            &mut s,
            ClientMsg::ChatDelta {
                text: "GPU 0 is ".into(),
            },
        );

        apply_client_msg(
            &mut s,
            ClientMsg::ChatError {
                message: "the endpoint went away".into(),
            },
        );

        assert_eq!(s.chat.len(), 3, "the partial answer stays above the error");
        assert_eq!(s.chat[1].content, "GPU 0 is ");
        assert_eq!(s.chat[2].role, ChatRole::Error);
        assert!(
            !s.chat_sending && !s.chat_streaming(),
            "a mid-stream failure must never leave the spinner up"
        );
    }

    #[test]
    fn drain_mouse_capture_dispatch_reports_the_direction_and_clears_the_edge() {
        // ROCMAI-405: must fail if the call site's direction is ever inverted
        // (the escape-sequence write asked for `!state.mouse_capture_enabled`
        // instead of `state.mouse_capture_enabled`) — the byte-level test on
        // `write_mouse_capture_sequence` alone cannot catch that, since both
        // directions emit a correct-looking sequence in isolation.
        let mut s = st();
        assert_eq!(
            drain_mouse_capture_dispatch(&mut s),
            None,
            "nothing pending by default"
        );

        s.mouse_capture_enabled = false;
        s.mouse_capture_dispatch = true;
        assert_eq!(
            drain_mouse_capture_dispatch(&mut s),
            Some(false),
            "must report the released state, not its inverse"
        );
        assert!(
            !s.mouse_capture_dispatch,
            "edge must be cleared after drain"
        );
        assert_eq!(
            drain_mouse_capture_dispatch(&mut s),
            None,
            "drained once must not report again"
        );

        s.mouse_capture_enabled = true;
        s.mouse_capture_dispatch = true;
        assert_eq!(
            drain_mouse_capture_dispatch(&mut s),
            Some(true),
            "must report the restored state, not its inverse"
        );
    }

    /// A writer whose every write fails, for exercising
    /// `apply_mouse_capture_dispatch`'s failure-revert path without needing a
    /// real broken pipe.
    ///
    /// Unix-only alongside its one caller below, so it is not dead code on
    /// Windows under `-D warnings`.
    #[cfg(unix)]
    struct FailingWriter;
    #[cfg(unix)]
    impl io::Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("sink refuses every write"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other("sink refuses every write"))
        }
    }

    // Unix-only for the same reason as
    // `write_mouse_capture_sequence_enables_and_disables` in `terminal.rs`, and
    // as `apply_mouse_capture_dispatch`'s own doc records: crossterm's
    // `EnableMouseCapture`/`DisableMouseCapture` return
    // `is_ansi_code_supported() == false` on Windows, so `execute!` takes the
    // `execute_winapi` console-mode branch and writes *nothing* to `out`. The
    // sink therefore comes back empty there and the assertion below is about
    // the platform, not about the call site's direction.
    #[cfg(unix)]
    #[test]
    fn apply_mouse_capture_dispatch_writes_the_direction_it_reports() {
        // ROCMAI-405: closes the gap `drain_mouse_capture_dispatch`'s own test
        // cannot — that test proves the *decision* is correct in isolation,
        // but the call site could still pass the wrong half of that decision
        // to the writer. Only exercising this exact function, sink and all,
        // can catch that.
        let mut s = st();
        s.mouse_capture_enabled = false;
        s.mouse_capture_dispatch = true;
        let mut sink: Vec<u8> = Vec::new();
        apply_mouse_capture_dispatch(&mut s, &mut sink, &AtomicBool::new(false));
        let written = String::from_utf8(sink).expect("mouse sequences are ASCII escapes");
        assert!(
            written.contains("\x1b[?1006l"),
            "released state must write the disable sequence, not enable: {written:?}"
        );
        assert!(!s.mouse_capture_enabled, "state must stay released");

        let mut s = st();
        s.mouse_capture_enabled = true;
        s.mouse_capture_dispatch = true;
        let mut sink: Vec<u8> = Vec::new();
        apply_mouse_capture_dispatch(&mut s, &mut sink, &AtomicBool::new(false));
        let written = String::from_utf8(sink).expect("mouse sequences are ASCII escapes");
        assert!(
            written.contains("\x1b[?1006h"),
            "restored state must write the enable sequence, not disable: {written:?}"
        );
    }

    #[test]
    fn apply_mouse_capture_dispatch_skips_the_write_once_shutdown_is_claimed() {
        // Mirrors `draw_frame_unless_shutting_down`'s own gate and its own
        // regression test: a teardown that already dropped the lock must
        // suppress a toggle write parked on the same mutex, the same way it
        // suppresses a frame, or `EnableMouseCapture` can land after the
        // teardown's `DisableMouseCapture` and leave the real terminal
        // reporting mouse events after `rocm dash` has exited.
        let mut s = st();
        s.mouse_capture_enabled = false;
        s.mouse_capture_dispatch = true;
        let claimed = AtomicBool::new(false);
        assert!(claim_shutdown(&claimed), "the test must win its own latch");
        let mut sink: Vec<u8> = Vec::new();
        apply_mouse_capture_dispatch(&mut s, &mut sink, &claimed);
        assert!(
            sink.is_empty(),
            "no escape sequence may be written once shutdown is claimed: {sink:?}"
        );
    }

    // Unix-only for the same reason as the direction test above, and more
    // sharply: on Windows crossterm bypasses `out` entirely, so `FailingWriter`
    // is never called and whether the write fails is decided by whether the
    // host has a real console to set a mode on — which is a fact about the
    // runner, not about the revert path this test names.
    #[cfg(unix)]
    #[test]
    fn apply_mouse_capture_dispatch_reverts_state_when_the_write_fails() {
        // The footer's claim about mouse-capture state must not outlive a
        // write that never reached the terminal.
        let mut s = st();
        s.mouse_capture_enabled = false;
        s.mouse_capture_dispatch = true;
        apply_mouse_capture_dispatch(&mut s, &mut FailingWriter, &AtomicBool::new(false));
        assert!(
            s.mouse_capture_enabled,
            "a failed write releasing capture must revert back to enabled"
        );
    }

    #[test]
    fn ctrl_c_exits_the_session_but_a_job_console_keeps_cancelling_the_job() {
        // Precedence for the event loop's Ctrl-C arm. With no console up, the
        // gesture ends the session; with one up it must fall through to
        // `job_console::on_console_key`, whose Ctrl+C cancels the running job —
        // the documented way to stop a focused install/serve without killing the
        // process mid-write.
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        let mut s = st();
        assert!(
            ctrl_c_should_exit(&s, ctrl_c),
            "Ctrl+C with no job console must end the session"
        );
        assert!(
            !ctrl_c_should_exit(&s, press(KeyCode::Char('q'))),
            "an unrelated key must not take the terminate path"
        );

        let _ = open_overlay_for_focus(&mut s, Focus::Examine); // auto-runs a job
        assert!(s.has_active_console(), "examine console is live");
        assert!(
            !ctrl_c_should_exit(&s, ctrl_c),
            "Ctrl+C over a live job console must cancel the job, not the process"
        );
    }

    // --- run_endpoint_recheck ------------------------------------------------

    /// A chat sitting on a silent endpoint: the only state in which the
    /// periodic recheck has anything to ask about.
    fn chatting_with_a_silent_endpoint() -> AppState {
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "http://127.0.0.1:18321/v1".into(),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        s.enter_tab(ActiveTab::Chat);
        // Answer the arrival question so the endpoint is *known* silent — the
        // `Down` half of what `recheck_unanswered_chat_endpoint` gates on, and
        // the one these cadence tests are about — and drain the edge that
        // arrival raised so only the recheck can raise another.
        s.chat_probe_dispatch = false;
        let epoch = s.chat_probe_epoch;
        s.set_chat_probe_result("http://127.0.0.1:18321/v1", epoch, false);
        assert!(
            !s.chat_probe_dispatch,
            "precondition: no question is outstanding before the recheck"
        );
        s
    }

    /// The cadence itself. Nothing but this timer re-asks a silent endpoint
    /// while the user stays on the tab, so a regression that never fired it
    /// would leave a restarted model reported stopped indefinitely.
    #[test]
    fn a_silent_endpoint_is_asked_again_once_the_recheck_interval_has_passed() {
        let mut s = chatting_with_a_silent_endpoint();
        let start = Instant::now();
        let mut due = start;

        // Literal durations, not `ENDPOINT_RECHECK`: a bound computed from the
        // constant it pins moves with it and can never fail.
        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(4));
        assert!(
            !s.chat_probe_dispatch,
            "4s is inside the interval — asking that often would hammer the endpoint"
        );
        assert_eq!(
            due, start,
            "a recheck that did not fire must not reset the clock"
        );

        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(5));
        assert!(s.chat_probe_dispatch, "5s of silence must ask again");
        assert_eq!(
            due,
            start + Duration::from_secs(5),
            "the clock restarts from the firing"
        );
    }

    /// Firing must restart the interval. Without that the elapsed time keeps
    /// growing past the threshold and every subsequent tick re-asks, turning a
    /// 5s cadence into a request per frame.
    #[test]
    fn asking_again_restarts_the_interval_rather_than_firing_every_tick() {
        let mut s = chatting_with_a_silent_endpoint();
        let start = Instant::now();
        let mut due = start;

        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(5));
        assert!(
            s.chat_probe_dispatch,
            "precondition: the first recheck fired"
        );
        // Drain the edge and the in-flight flag the way the event loop and a
        // reply would, so a second ask is observable.
        s.chat_probe_dispatch = false;
        let epoch = s.chat_probe_epoch;
        s.set_chat_probe_result("http://127.0.0.1:18321/v1", epoch, false);

        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(6));

        assert!(
            !s.chat_probe_dispatch,
            "1s after the last question is inside the interval"
        );
    }

    /// The tab gate. The recheck exists so the open Chat tab notices a restart;
    /// running it from elsewhere would poll a dead endpoint in the background
    /// for as long as the dashboard is up.
    #[test]
    fn a_silent_endpoint_is_not_asked_again_from_another_tab() {
        let mut s = chatting_with_a_silent_endpoint();
        s.enter_tab(ActiveTab::Observe);
        let start = Instant::now();
        let mut due = start;

        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_mins(1));

        assert!(
            !s.chat_probe_dispatch,
            "a tab that draws no chat must not drive the recheck"
        );
        assert_eq!(
            due,
            start + Duration::from_mins(1),
            "and the interval is held at the present while away, so time spent \
             on another tab does not count towards the next recheck"
        );
    }

    /// A *short* absence is the case this guards, and it has to be short to
    /// bite. The loop runs `run_endpoint_recheck` on every iteration including
    /// the one that arrives at Chat, so after a long spell away that arrival
    /// tick is already past the interval and resets `due` by itself — nothing
    /// redundant follows, and a test built on a long absence passes with the
    /// guard reverted and so pins nothing.
    ///
    /// Leave with 3s of the interval already spent and return 2s later, and the
    /// old code carried those 3s across: the arrival question went out, and 2s
    /// after it the recheck asked the same endpoint all over again.
    ///
    /// Every instant is a literal offset from `start` rather than computed from
    /// `ENDPOINT_RECHECK`, so the timings cannot drift with the constant.
    #[test]
    fn a_short_absence_does_not_leave_the_recheck_overdue_on_arrival() {
        let mut s = chatting_with_a_silent_endpoint();
        let start = Instant::now();
        // The last recheck fired at `start`, so by the time the user leaves at
        // 3s, 3s of the interval is spent and 2s of it is left.
        let mut due = start;

        // One second on another tab, ticking the loop as the dashboard does.
        s.enter_tab(ActiveTab::Observe);
        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(3));
        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(4));

        // Back to Chat at 4s: the arrival question goes out, the loop ticks
        // once more, and the answer comes back silent. Neither rule fires on
        // that tick — 4s is inside the interval under both.
        s.enter_tab(ActiveTab::Chat);
        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(4));
        s.chat_probe_dispatch = false;
        let epoch = s.chat_probe_epoch;
        s.set_chat_probe_result("http://127.0.0.1:18321/v1", epoch, false);

        // 6s. Carrying the spent interval across the trip put the recheck past
        // 5s here, 2s after the arrival question had already asked.
        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(6));
        assert!(
            !s.chat_probe_dispatch,
            "the arrival question was answered 2s ago — asking again now is the \
             redundant probe this guards against"
        );

        // The cadence still runs, measured from arrival rather than from the
        // recheck that fired before the user left.
        run_endpoint_recheck(&mut s, &mut due, start + Duration::from_secs(9));
        assert!(
            s.chat_probe_dispatch,
            "5s after arrival the endpoint is asked again as usual"
        );
    }

    /// Every cell a `TestBackend` frame painted, trimmed — `""` for a frame the
    /// render gate suppressed. Shared by the two gate tests below so they assert
    /// on the same thing.
    fn painted(term: &ratatui::Terminal<ratatui::backend::TestBackend>) -> String {
        term.backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>()
            .trim()
            .to_string()
    }

    #[test]
    fn a_claimed_shutdown_stops_the_dashboard_painting_another_frame() {
        // The render gate itself, not just the latch predicate underneath it.
        // `restore_terminal()` runs on a Tokio worker while frames are drawn on
        // the `block_on` thread, and nothing locks the terminal — so a frame that
        // *starts* after the restore would hide the cursor again and repaint a
        // stale dashboard over the restored screen. The claim happens before the
        // restore begins, so gating on it is what makes that impossible.
        //
        // Driven against a `TestBackend` and a local latch: no process-global
        // state, no real terminal, and the assertion is on painted cells rather
        // than on the predicate the gate happens to call.
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        // Control: with nothing claimed the gate must let the frame through,
        // otherwise the assertion below would pass on a helper that never draws.
        let mut s = st();
        let open = AtomicBool::new(false);
        let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
        draw_frame_unless_shutting_down(&mut term, &mut s, None, &open)
            .expect("drawing to a TestBackend cannot fail");
        assert!(
            !painted(&term).is_empty(),
            "with no shutdown claimed the dashboard must paint a frame"
        );

        // The real case: a watcher (or a typed Ctrl-C) has claimed the shutdown
        // and the restore is under way.
        let mut s = st();
        let claimed = AtomicBool::new(false);
        assert!(claim_shutdown(&claimed), "the test must win its own latch");
        let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
        draw_frame_unless_shutting_down(&mut term, &mut s, None, &claimed)
            .expect("the gate must not turn a suppressed frame into an error");
        assert_eq!(
            painted(&term),
            "",
            "once the shutdown is claimed no further frame may be painted — a \
             late frame lands after `restore_terminal()` and undoes it"
        );
    }

    #[test]
    fn a_frame_cannot_paint_while_a_teardown_owns_the_terminal() {
        // The half of the gate the latch cannot provide on its own, and the
        // defect the WSL2 E2E lane caught as `dash-sigint-restores-terminal`:
        // "alternate_screen=false, cursor_hidden=true" — the alt-screen left, but
        // the cursor still invisible.
        //
        // Reading the latch before drawing stops a frame that *starts* after the
        // claim. It cannot stop the frame already in flight when the claim lands,
        // and that frame is the problem: `Terminal::draw` ends by emitting `Hide`
        // unconditionally, so its tail undoes the restore's `Show` while the
        // alt-screen stays left (`EnterAlternateScreen` is never re-emitted) —
        // exactly the half-restored terminal the lane reported. Reproduced
        // outside the harness by signalling a real `rocm dash --demo` under a
        // pty: the restore landed *inside* a frame's bytes, with `ESC[?25l` last.
        //
        // So the gate must take `lock_terminal_writer()` FIRST and read the latch
        // under it. Modelled with the teardown's half of that lock held by another
        // thread: this thread asks to draw while the teardown owns the terminal,
        // and must paint nothing, because the claim happens-before the unlock it
        // is waiting on. Delete the lock from the gate and the frame paints
        // immediately instead, which is the bug.
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let latch = AtomicBool::new(false);
        let mut s = st();
        let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
        let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
        let (drawing_tx, drawing_rx) = std::sync::mpsc::channel::<()>();

        std::thread::scope(|scope| {
            // `mpsc::Receiver` is `Send` but not `Sync`, so the halves the
            // teardown thread uses are moved into it; the latch is shared as a
            // plain reference (the whole point is that both threads see it).
            let latch = &latch;
            scope.spawn(move || {
                // Stands in for `restore_terminal()`. It writes nothing: the
                // claim is what this test is about, not the escape bytes (those
                // are covered by `write_restore_sequences_leaves_alt_screen_…`).
                let guard = lock_terminal_writer();
                held_tx.send(()).expect("the drawing thread is alive");
                drawing_rx.recv().expect("the drawing thread is alive");
                // Only to make the unfixed code reliably red: an ungated draw
                // paints in microseconds, so it would certainly have painted
                // within this window. The fixed path does not depend on the
                // duration — the claim below happens-before the unlock either
                // way, so the assertion holds even if this were zero.
                std::thread::sleep(std::time::Duration::from_millis(200));
                assert!(
                    claim_shutdown(latch),
                    "the teardown must win a latch nothing else can see"
                );
                drop(guard);
            });

            held_rx.recv().expect("the teardown thread is alive");
            drawing_tx.send(()).expect("the teardown thread is alive");
            draw_frame_unless_shutting_down(&mut term, &mut s, None, latch)
                .expect("the gate must not turn a suppressed frame into an error");
        });

        assert_eq!(
            painted(&term),
            "",
            "a frame asked for while a teardown owned the terminal must not paint \
             — its trailing `Hide` would land after the restore's `Show` and leave \
             the user on the normal screen with an invisible cursor"
        );
    }

    #[test]
    fn ctrl_c_exits_once_the_console_job_has_finished() {
        // The gesture the PR exists to fix, in the state that used to swallow it.
        // Nothing clears `active_job` when a job completes (only an Esc/Enter
        // dismissal does), so the console stays on screen after the job is done.
        // While the exemption keyed on "a console is displayed" rather than "a
        // job is running", Ctrl-C there fell through to `on_console_key` →
        // `CancelJob`, which the reducer drops on a terminal job: nothing
        // happened at all, and the user stayed in raw mode on the alt-screen.
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        let mut s = st();
        let _ = open_overlay_for_focus(&mut s, Focus::Examine); // auto-runs a job
        let job_id = s
            .active_job_id()
            .expect("opening Examine must start a job and show its console")
            .to_string();
        assert!(
            !ctrl_c_should_exit(&s, ctrl_c),
            "while the job is still running, Ctrl+C must cancel the job"
        );

        // The job finishes. The console is NOT dismissed — this is the review
        // state the user is left sitting in.
        s.jobs.apply(rocm_dash_core::state::StateEvent::JobDone {
            id: job_id.clone(),
            code: 0,
        });
        assert!(
            s.jobs
                .job(&job_id)
                .is_some_and(rocm_dash_core::state::JobState::is_terminal),
            "the job must have reached a terminal state"
        );
        assert!(
            s.has_active_console(),
            "the finished console must still be displayed — that is the whole \
             point of this case"
        );
        assert!(
            ctrl_c_should_exit(&s, ctrl_c),
            "Ctrl+C over a FINISHED job console must end the session; there is no \
             job left to cancel, so exempting it makes the keystroke a silent \
             no-op and traps the user in raw mode"
        );
    }

    #[test]
    fn seed_registry_probe_and_hosting_wires_both_fields_onto_state() {
        // Covers only `seed_registry_probe_and_hosting` itself — that it
        // assigns `managed_registry_probe` and `launcher_hosted` onto the
        // right fields, not swapped or dropped. It does NOT cover whether
        // `run_async` actually calls this at its own call site with the
        // right arguments: that would need the full async `event_loop` run,
        // which only the `@requires-os:linux` e2e lane drives (any
        // `dash.feature` scenario that opens a real dashboard/chat session
        // with a managed model present exercises it for real). Each half
        // (the bin producing the probe, `AppState::has_live_instance`/
        // `ui::quit_confirm::quit_confirm_body` consuming it) is tested elsewhere; this is
        // only the field-assignment logic in between.
        use crate::registry_probe::{ManagedRegistrySnapshot, StaticManagedRegistrySnapshot};

        let mut s = st();
        assert!(s.managed_registry_probe.is_none());
        assert!(!s.launcher_hosted);

        let probe: crate::registry_probe::SharedManagedRegistryProbe =
            std::sync::Arc::new(StaticManagedRegistrySnapshot(ManagedRegistrySnapshot {
                has_live_service: true,
                managed_ids: std::iter::once("svc-a".to_string()).collect(),
                ..Default::default()
            }));
        seed_registry_probe_and_hosting(&mut s, Some(probe.clone()), true);

        assert!(s.launcher_hosted);
        assert_eq!(
            s.managed_registry_probe
                .as_ref()
                .map(|p| std::sync::Arc::ptr_eq(p, &probe)),
            Some(true)
        );
    }

    #[test]
    fn polls_managed_registry_state_matrix() {
        // The only caller is `event_loop`, which only the Linux e2e lane
        // drives, and the Windows arm is the one that matters. `windows` is
        // injected so every row runs on every platform's CI job.
        assert!(
            polls_managed_registry(None, false, true),
            "Windows dashboard polls"
        );
        assert!(
            !polls_managed_registry(None, false, false),
            "Linux has a daemon"
        );
        assert!(
            !polls_managed_registry(None, true, true),
            "--demo/--replay must not show this host's real services"
        );
        for focus in [Focus::Setup, Focus::Serve, Focus::Examine] {
            assert!(
                !polls_managed_registry(Some(focus), false, true),
                "a focused host draws no instance list: {focus:?}"
            );
        }
    }

    fn probe_with(
        ids: &[&str],
    ) -> (
        crate::registry_probe::SharedManagedRegistryProbe,
        Vec<rocm_dash_core::metrics::Instance>,
    ) {
        use crate::registry_probe::{ManagedRegistrySnapshot, StaticManagedRegistrySnapshot};
        let instances: Vec<_> = ids
            .iter()
            .map(|id| rocm_dash_core::metrics::Instance {
                container_id: (*id).to_string(),
                status: rocm_dash_core::metrics::InstanceStatus::Ready,
                port: Some(11_400),
                ..Default::default()
            })
            .collect();
        let probe = std::sync::Arc::new(StaticManagedRegistrySnapshot(ManagedRegistrySnapshot {
            instances: instances.clone(),
            ..Default::default()
        }));
        (probe, instances)
    }

    #[tokio::test]
    async fn managed_registry_poller_posts_the_registry_list_immediately_and_repeatedly() {
        // The first poll must not wait a full period: a service already
        // running when the dashboard opens is listed at once, not after
        // "Nothing running" has been on screen for a second.
        //
        // The period is deliberately much longer than the first read's deadline
        // (1s vs 250ms), because the deadline only discriminates if one period
        // does not fit inside it: with a period as short as the bound, a poller
        // that slept a full period before its first read would clear it anyway
        // and the test would pass on the very bug it exists to catch.
        const PERIOD: Duration = Duration::from_secs(1);
        const FIRST_READ_DEADLINE: Duration = Duration::from_millis(250);

        let (probe, expected) = probe_with(&["svc-a"]);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let handle = spawn_managed_registry_poller(probe, tx, PERIOD);

        // Poll 0 is the immediate one and gets the tight bound; poll 1 only has
        // to prove the loop repeats, so it is allowed a full period plus slack.
        for poll in 0..2 {
            let deadline = if poll == 0 {
                FIRST_READ_DEADLINE
            } else {
                PERIOD + FIRST_READ_DEADLINE
            };
            let msg = tokio::time::timeout(deadline, rx.recv())
                .await
                .unwrap_or_else(|_| {
                    panic!("poll {poll} did not arrive within {deadline:?} (period {PERIOD:?})")
                })
                .expect("channel open");
            let ClientMsg::ManagedInstances(got) = msg else {
                panic!("unexpected message: {msg:?}");
            };
            assert_eq!(got.len(), expected.len());
            assert_eq!(got[0].container_id, "svc-a");
        }

        drop(rx);
        tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("the poller stops once the receiver is gone")
            .expect("poller did not panic");
    }

    #[tokio::test]
    async fn managed_registry_poller_survives_a_panicking_probe() {
        // A probe panic (under `spawn_blocking`) must not end the poll loop and
        // freeze the instance list for the rest of the session.
        #[derive(Debug, Default)]
        struct PanicsOnce(std::sync::atomic::AtomicBool);
        impl crate::registry_probe::ManagedRegistryProbe for PanicsOnce {
            fn snapshot(&self) -> crate::registry_probe::ManagedRegistrySnapshot {
                assert!(
                    self.0.swap(true, std::sync::atomic::Ordering::SeqCst),
                    "first read fails"
                );
                crate::registry_probe::ManagedRegistrySnapshot::default()
            }
        }

        // This test reaches the poller's `warn!` callsite too, so it must warm
        // the interest cache for the same reason
        // `managed_registry_poller_warns_when_the_probe_panics` does — see
        // `warm_tracing_interest_cache`. Without the call here, whichever of
        // the two tests registers that callsite first decides whether it is
        // ever enabled, and this one has no subscriber of its own.
        warm_tracing_interest_cache();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let handle = spawn_managed_registry_poller(
            std::sync::Arc::new(PanicsOnce::default()),
            tx,
            Duration::from_millis(20),
        );

        let msg = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("a later poll arrived")
            .expect("channel open");
        assert!(matches!(msg, ClientMsg::ManagedInstances(_)), "{msg:?}");
        handle.abort();
    }

    /// Minimal `tracing::Subscriber` recording each event's level and message
    /// text, so a test can assert that a SPECIFIC diagnostic fired — not
    /// merely that something was logged. Counting events alone would stay
    /// green if the `warn!` were downgraded to `debug!` or its text removed.
    /// `agent/clients.rs`'s `CapturedWarnEvents` does the same for that
    /// module's warnings; it is private to that test module, so this is the
    /// local equivalent rather than a shared helper.
    #[derive(Default)]
    struct CapturedWarnings(std::sync::Mutex<Vec<(tracing::Level, String)>>);

    impl CapturedWarnings {
        fn warned(&self, message: &str) -> bool {
            self.0
                .lock()
                .unwrap()
                .iter()
                .any(|(level, text)| *level == tracing::Level::WARN && text == message)
        }
    }

    impl tracing::Subscriber for CapturedWarnings {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct MessageVisitor(Option<String>);
            impl tracing::field::Visit for MessageVisitor {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    // tracing wraps the message in an internal type whose
                    // `Debug` forwards to `Display`, so `{value:?}` is the
                    // message text itself, unquoted.
                    if field.name() == "message" {
                        self.0 = Some(format!("{value:?}"));
                    }
                }
            }
            let mut visitor = MessageVisitor(None);
            event.record(&mut visitor);
            if let Some(message) = visitor.0 {
                self.0
                    .lock()
                    .unwrap()
                    .push((*event.metadata().level(), message));
            }
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// Register one always-interested process-wide default subscriber before
    /// any test can reach the poller's `warn!` callsite.
    ///
    /// tracing-core caches a callsite's `Interest` the first time that
    /// callsite executes, by asking the dispatcher in scope on whichever
    /// thread happens to get there first. Under threaded `cargo test` that is
    /// a race between this module's two panicking-probe tests, and the other
    /// one carries no subscriber — so without this, "never interested" can be
    /// cached before the capturing test ever installs its own, and the
    /// assertion below fails for a reason that has nothing to do with the
    /// production code. A permanent global default whose `enabled()` is
    /// always `true` makes "nobody is interested yet" impossible from the
    /// first registration onward. Its own buffer is never read; only the
    /// thread-local override installed in the test is. Same remedy, and same
    /// reasoning, as `agent/clients.rs`'s `warm_tracing_interest_cache`.
    fn warm_tracing_interest_cache() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let _ = tracing::subscriber::set_global_default(CapturedWarnings::default());
        });
    }

    #[tokio::test]
    async fn managed_registry_poller_warns_when_the_probe_panics() {
        // Surviving the panic (above) is not enough: a probe that panics on
        // every tick degrades this feature for a whole session, and without a
        // log line the operator sees only a permanently empty instance list
        // with nothing anywhere to explain it.
        #[derive(Debug)]
        struct AlwaysPanics;
        impl crate::registry_probe::ManagedRegistryProbe for AlwaysPanics {
            fn snapshot(&self) -> crate::registry_probe::ManagedRegistrySnapshot {
                panic!("registry read blew up");
            }
        }

        // Thread-local, not global: `#[tokio::test]` runs a current-thread
        // runtime, so the poller task is polled on this very thread and the
        // `warn!` dispatches through this subscriber. The global default the
        // warming installs is only there to keep the callsite's cached
        // `Interest` from being decided by a subscriber-less thread.
        warm_tracing_interest_cache();
        let captured = std::sync::Arc::new(CapturedWarnings::default());
        let guard = tracing::subscriber::set_default(captured.clone());

        let (tx, _rx) = mpsc::unbounded_channel();
        let handle = spawn_managed_registry_poller(
            std::sync::Arc::new(AlwaysPanics),
            tx,
            Duration::from_millis(20),
        );

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !captured.warned(MANAGED_REGISTRY_PROBE_PANIC) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "a panicking probe must log {MANAGED_REGISTRY_PROBE_PANIC:?} at WARN, not fail silently"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        handle.abort();
        drop(guard);
    }
}
