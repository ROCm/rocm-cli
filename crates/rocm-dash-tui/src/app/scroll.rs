// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Scroll state: the job-console, log-dock, chat and instance-detail scroll
//! offsets (`ScrollState`'s doc says which clamp through it), the
//! follow-the-tail measurement the growing surfaces share (`TailViewport`), and
//! recording the scrollbar tracks a mouse grab resolves against.
//!
//! A further `impl AppState` block, split out of `app/mod.rs` to keep the core
//! reducer focused. Deliberately not named `scrollbar`: `app/scrollbar.rs` is
//! the mouse hit-testing module, and `actions.rs` must never name that token.

use crate::ui::log_lines::LogLineSelection;

use super::{AppState, ScrollDrag, ScrollTarget, ScrollbarHandle};

/// A scroll offset together with the largest offset it may take.
///
/// The one place the "add a signed delta, clamp into `[0, max]`, saturate to
/// `u16`" arithmetic lives, so the job console (both axes), the LOGS dock and
/// the instance Detail modal clamp identically. It is a short-lived value:
/// `AppState` keeps its plain `u16` offsets (the renderer and the scrollbar
/// hit-testing read those directly), and the scroll methods below build a
/// `ScrollState` from the stored offset and the bound they currently know,
/// call [`ScrollState::scroll_by`], then store `pos` back.
///
/// Because it is rebuilt per call rather than stored, "one implementation"
/// holds by convention, not by construction: nothing stops a new scrollable
/// surface from repeating the clamp arithmetic inline instead of building a
/// `ScrollState`. Storing it in `AppState` would enforce it, at the cost of
/// changing the plain `u16` offsets the renderer and hit-testing read.
///
/// Other surfaces clamp their own way: the chat transcript with a `min()`
/// against its measured bound (`set_chat_scroll`), the approval dialogs drawn
/// through `draw_approval_scrolled`, the quit prompt among them, through
/// `ui/approval.rs`'s `scrolled` (its doc says why; a dialog drawn through
/// plain `draw_approval` does not scroll), and the GPU list, where
/// `scroll_to_show` in `ui/tabs/hardware.rs` keeps the selection in view and a
/// `min()` in its caller `draw_gpus_compact` bounds the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScrollState {
    /// Current offset, in lines (or columns for a horizontal axis).
    pub(crate) pos: u16,
    /// Largest offset `scroll_by` will produce.
    pub(crate) max: u16,
}

/// A scrolled surface that stays pinned to the newest content until the user
/// scrolls away from it.
///
/// Where [`ScrollState`] answers "how far may this offset move", this answers
/// "where should the offset be, now that content has been appended". The
/// difference is `follow`: a surface fed by a growing buffer — the chat
/// transcript, the job console — has to move its own offset as rows arrive, or
/// the newest row walks off the bottom of the viewport and the surface looks
/// stalled while the work behind it is still running.
///
/// Measured by the renderer, because that is the only place that knows how many
/// rows the content occupies once wrapped and how many rows the viewport has;
/// the caller stores the results back onto `AppState` for the key handlers and
/// the scrollbar hit-testing to read.
///
/// A surface fed by a growing buffer, whose offset counts from the top, reuses
/// this instead of re-deriving the follow rule; a fixed-size body has no tail to
/// follow and stays on the clamp it already uses (see [`ScrollState`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TailViewport {
    /// Rows the content occupies in the renderer's own measure. That is after
    /// wrapping for the chat transcript, and one row per output line for the
    /// job console, which pans horizontally instead of wrapping. Also the
    /// scrollbar's content length.
    pub(crate) rendered_rows: usize,
    /// Rows the viewport shows at once. Also the scrollbar's viewport length.
    pub(crate) viewport_rows: usize,
    /// Largest offset that still fills the viewport: the offset at which the
    /// last content row is the last row on screen, with no blank space past it.
    pub(crate) max_scroll: u16,
    /// Offset to render at this frame.
    pub(crate) scroll: u16,
    /// Whether the surface is still pinned to the newest content.
    pub(crate) follow: bool,
}

impl TailViewport {
    /// Resolve this frame's offset from the measured content and whatever the
    /// previous frame left behind.
    ///
    /// Following wins over the stored offset, which is what makes appended rows
    /// pull the viewport down. A stored offset *past* the new bound means the
    /// content shrank out from under it — the console's ring dropped its oldest
    /// lines, the viewport grew — and that re-arms following rather than
    /// leaving the surface stranded at a bound that no longer exists.
    pub(crate) fn measure(
        rendered_rows: usize,
        viewport_rows: usize,
        old_scroll: u16,
        old_follow: bool,
    ) -> Self {
        let max_scroll =
            u16::try_from(rendered_rows.saturating_sub(viewport_rows)).unwrap_or(u16::MAX);
        let scroll = if old_follow {
            max_scroll
        } else {
            old_scroll.min(max_scroll)
        };
        let follow = old_follow || old_scroll > max_scroll;
        Self {
            rendered_rows,
            viewport_rows,
            max_scroll,
            scroll,
            follow,
        }
    }
}

impl ScrollState {
    pub(crate) const fn new(pos: u16, max: u16) -> Self {
        Self { pos, max }
    }

    /// Like [`ScrollState::new`] for a bound computed as a `usize` content
    /// length; a bound beyond `u16::MAX` saturates to it, the same ceiling a
    /// `u16` offset saturates to.
    pub(crate) fn capped_at(pos: u16, max: usize) -> Self {
        Self::new(pos, u16::try_from(max).unwrap_or(u16::MAX))
    }

    /// Move by `delta` (negative = toward 0), landing in `[0, max]`. An offset
    /// already past `max` (content shrank since it was set) is pulled back to
    /// `max`. A delta larger than the remaining distance stops at `0`/`max`
    /// instead of overflowing, so `i16::MIN`/`i16::MAX` ("jump to start/end")
    /// reach the ends for any range of up to 32767 lines.
    pub(crate) fn scroll_by(&mut self, delta: i16) {
        let next = (i32::from(self.pos) + i32::from(delta)).clamp(0, i32::from(self.max));
        // `next` is in `[0, max]` and `max` is a `u16`, so the conversion cannot
        // fail; `unwrap_or` is a no-panic guard, not a reachable fallback.
        self.pos = u16::try_from(next).unwrap_or(u16::MAX);
    }
}

impl AppState {
    /// Pan the active job console. `dv`/`dh` are line/column deltas (negative =
    /// up/left). Clamps at 0; the horizontal offset is clamped against the
    /// active job's widest line, so it can't pan past the content into blank
    /// space.
    ///
    /// The vertical axis clamps against `console_max_scroll` — the bound the
    /// renderer measured against the viewport it actually drew — rather than
    /// against the raw line count. Those differ by a viewport: bounding by the
    /// line count would let the last line be dragged up to the first row with
    /// an empty console beneath it, and would put "the bottom" somewhere the
    /// tail is not, which is the one position following has to agree on.
    ///
    /// Landing on that bound re-arms following, so paging down to the end is
    /// how the user resumes it; moving off the bound pauses it.
    pub(crate) fn scroll_console(&mut self, dv: i16, dh: i16) {
        let max_h = self
            .active_job_id()
            .and_then(|id| self.jobs.job(id))
            .map_or(0, |j| {
                j.output
                    .iter()
                    .filter(|line| {
                        self.logs_view
                            .as_ref()
                            .is_none_or(|logs| logs.line_matches(line))
                    })
                    .map(|l| l.chars().count())
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(1)
            });
        let mut v = ScrollState::new(self.console_scroll, self.console_max_scroll);
        let mut h = ScrollState::capped_at(self.console_hscroll, max_h);
        v.scroll_by(dv);
        h.scroll_by(dh);
        if dv != 0
            || self
                .logs_view
                .as_ref()
                .is_none_or(|logs| logs.selection.index.is_none())
        {
            self.set_console_scroll(usize::from(v.pos));
        }
        self.console_hscroll = h.pos;
    }

    /// Put the shared console view back to "following an empty buffer".
    ///
    /// The one place that *resets* all four console-view fields, so no caller
    /// can clear three and leave the fourth carrying the previous run's state.
    /// The renderer also writes three of them, but only to store back a
    /// measurement it just made (`ui::draw_active_manager`); it never resets.
    pub(crate) const fn reset_console_view(&mut self) {
        self.console_scroll = 0;
        self.console_hscroll = 0;
        self.console_max_scroll = 0;
        self.console_follow = true;
    }

    /// Point the shared console view at a job run, resetting it when that is a
    /// different run than the view was last showing.
    ///
    /// `close_overlays` resets the view when an overlay *opens*, which is not
    /// the only time the console changes what it is showing: every manager
    /// re-runs its job in place (Examine's `r`, the install and update
    /// retries) by reassigning its own `active_job` without going near
    /// `close_overlays`.
    ///
    /// Keyed on [`JobState::run`] rather than the id, because those re-runs
    /// reuse a *stable* id — `EXAMINE_JOB` is the literal `"examine"` both
    /// times — so an id comparison is equal across exactly the boundary where
    /// the output ring was thrown away and replaced. `run` is the reducer's
    /// per-start counter and is the only thing that differs.
    ///
    /// Without this, a console paused at the very top of a previous run stays
    /// paused over the new one: the new buffer is empty, so the stored offset
    /// of 0 is not past the new bound of 0 and `TailViewport`'s re-arm clause
    /// never fires. That is the original bug, re-entered through a re-run —
    /// and the top is one `Home` press away.
    pub(crate) fn sync_console_to_job(&mut self, job_id: &str, run: u64) {
        if self
            .console_job
            .as_ref()
            .is_some_and(|(id, r)| id == job_id && *r == run)
        {
            return;
        }
        self.console_job = Some((job_id.to_owned(), run));
        self.reset_console_view();
    }

    /// Apply an absolute console offset against the latest measured viewport and
    /// derive follow-tail state from whether it lands on the bottom.
    ///
    /// The console's counterpart to [`AppState::set_chat_scroll`]. Every
    /// *input* path that moves the vertical offset — the pan above, a
    /// scrollbar grab — goes through here, so none of them can move the view
    /// off the tail without also pausing the follow, or back onto it without
    /// resuming.
    ///
    /// The renderer is the exception and is deliberately not routed here: it
    /// writes the offset and the follow flag together from the measurement it
    /// just took, under `TailViewport`'s sticky rule rather than this
    /// equality. Only it knows the laid-out height, which is the whole reason
    /// the measurement lives there.
    pub(super) fn set_console_scroll(&mut self, position: usize) {
        if let Some(logs) = &mut self.logs_view {
            logs.selection = LogLineSelection::default();
        }
        self.console_scroll = u16::try_from(position)
            .unwrap_or(u16::MAX)
            .min(self.console_max_scroll);
        self.console_follow = self.console_scroll == self.console_max_scroll;
    }

    /// Total log lines the wide-layout LOGS dock aggregates across all jobs.
    /// Single source for both the renderer's window and the scroll clamp.
    pub(crate) fn dock_logs_total(&self) -> usize {
        self.jobs.jobs.values().map(|j| j.output.len()).sum()
    }

    /// Scroll the wide-layout LOGS dock by `dv` lines (negative = toward newer).
    /// Counted up from the tail and clamped against the buffer minus the dock's
    /// visible height (derived from the last drawn dock rect).
    pub(crate) fn scroll_dock(&mut self, dv: i16) {
        let cap = self
            .last_dock_area
            .map_or(0, |r| r.height.saturating_sub(3) as usize);
        let mut scroll = ScrollState::capped_at(
            self.dock_logs_scroll,
            self.dock_logs_total().saturating_sub(cap),
        );
        scroll.scroll_by(dv);
        self.dock_logs_scroll = scroll.pos;
    }

    /// Apply an absolute chat offset against the latest measured viewport and
    /// derive follow-tail state from whether the viewport is at its bottom.
    pub(super) fn set_chat_scroll(&mut self, position: usize) {
        self.chat_scroll = u16::try_from(position)
            .unwrap_or(u16::MAX)
            .min(self.chat_max_scroll);
        self.chat_follow = self.chat_scroll == self.chat_max_scroll;
    }

    /// Arm a scrollbar drag and apply `position` in the target's own offset
    /// units. The grab offset is retained for subsequent pointer moves.
    pub(crate) fn apply_scroll_grab(
        &mut self,
        target: ScrollTarget,
        position: usize,
        grab_offset: u16,
    ) {
        self.scroll_drag = Some(ScrollDrag {
            target,
            grab_offset,
        });
        let p = u16::try_from(position).unwrap_or(u16::MAX);
        match target {
            ScrollTarget::Console => self.set_console_scroll(position),
            ScrollTarget::ConsoleH => self.console_hscroll = p,
            ScrollTarget::Chat => self.set_chat_scroll(position),
            ScrollTarget::DockLogs => self.dock_logs_scroll = p,
            ScrollTarget::InstanceDetail => self.instance_detail_scroll = p,
        }
    }

    /// Record a scrollbar drawn this frame for later mouse hit-testing.
    ///
    /// `area` is the rect passed to the scrollbar helper and `drawn` its return
    /// value; when they're equal no bar was drawn (content fit) and nothing is
    /// recorded. The 1-cell track strip is derived from `area` and `horizontal`.
    pub(crate) fn record_scrollbar(
        &self,
        area: ratatui::layout::Rect,
        drawn: ratatui::layout::Rect,
        horizontal: bool,
        content_len: usize,
        viewport_len: usize,
        target: ScrollTarget,
    ) {
        if let Some(h) =
            ScrollbarHandle::new(area, drawn, horizontal, content_len, viewport_len, target)
        {
            self.scrollbars.borrow_mut().push(h);
        }
    }

    /// Reset the instance Detail modal's scroll offset (called when opening
    /// the modal, so a stale offset never carries over from a previous
    /// instance's selection).
    pub const fn reset_instance_detail_scroll(&mut self) {
        self.instance_detail_scroll = 0;
        self.instance_detail_max_scroll = 0;
    }

    /// Adjust the instance Detail modal's scroll. `delta` is in lines;
    /// clamped against `[0, instance_detail_max_scroll]` (the latter is last
    /// written back by the renderer, see `instance_detail_max_scroll`), so
    /// `i16::MIN`/`i16::MAX` ("jump to start/end") land exactly on
    /// `0`/`instance_detail_max_scroll` instead of overflowing into an offset
    /// far past the real content length.
    pub fn scroll_instance_detail(&mut self, delta: i16) {
        let mut scroll =
            ScrollState::new(self.instance_detail_scroll, self.instance_detail_max_scroll);
        scroll.scroll_by(delta);
        self.instance_detail_scroll = scroll.pos;
    }
}

#[cfg(test)]
mod tests {
    use super::{ScrollState, TailViewport};
    use crate::app::ScrollTarget;
    use crate::app::test_support::st;
    use ratatui::layout::Rect;

    fn scrolled(pos: u16, max: u16, delta: i16) -> u16 {
        let mut s = ScrollState::new(pos, max);
        s.scroll_by(delta);
        s.pos
    }

    #[test]
    fn scroll_state_moves_within_bounds() {
        assert_eq!(scrolled(3, 10, 4), 7);
        assert_eq!(scrolled(7, 10, -4), 3);
        assert_eq!(scrolled(3, 10, 0), 3, "zero delta is a no-op");
    }

    #[test]
    fn scroll_state_clamps_at_zero() {
        assert_eq!(scrolled(3, 10, -4), 0, "overshoot up clamps to 0");
        assert_eq!(scrolled(0, 10, -1), 0, "already at 0 stays at 0");
    }

    #[test]
    fn scroll_state_clamps_at_max() {
        assert_eq!(scrolled(8, 10, 5), 10, "overshoot down clamps to max");
        assert_eq!(scrolled(10, 10, 1), 10, "already at max stays at max");
        assert_eq!(scrolled(0, 0, 5), 0, "zero max pins to 0");
        assert_eq!(scrolled(0, 0, -5), 0);
    }

    #[test]
    fn scroll_state_pulls_a_stale_offset_back_to_max() {
        // The content shrank after the offset was set: even a no-op or an
        // upward nudge that stays past `max` lands on `max`.
        assert_eq!(scrolled(50, 10, 0), 10);
        assert_eq!(scrolled(50, 10, -5), 10);
        assert_eq!(scrolled(50, 10, -45), 5, "a move back inside max is kept");
    }

    #[test]
    fn scroll_state_large_deltas_land_exactly_on_the_ends() {
        assert_eq!(scrolled(4, 9, i16::MAX), 9, "jump to end");
        assert_eq!(scrolled(4, 9, i16::MIN), 0, "jump to start");
        assert_eq!(scrolled(u16::MAX, u16::MAX, i16::MIN), 32_767);
    }

    #[test]
    fn scroll_state_saturates_at_the_u16_ceiling() {
        assert_eq!(scrolled(u16::MAX, u16::MAX, i16::MAX), u16::MAX);
        assert_eq!(scrolled(u16::MAX - 1, u16::MAX, 5), u16::MAX);
        assert_eq!(scrolled(u16::MAX, u16::MAX, 0), u16::MAX);
    }

    #[test]
    fn scroll_state_capped_at_saturates_an_oversized_bound() {
        let mut s = ScrollState::capped_at(0, usize::MAX);
        assert_eq!(s.max, u16::MAX, "bound saturates to the u16 ceiling");
        s.scroll_by(i16::MAX);
        s.scroll_by(i16::MAX);
        s.scroll_by(i16::MAX);
        assert_eq!(s.pos, u16::MAX, "offset saturates rather than wrapping");
        assert_eq!(ScrollState::capped_at(2, 7), ScrollState::new(2, 7));
    }

    #[test]
    fn scroll_dock_clamps_against_buffer() {
        let mut s = st();
        // Dock 10 rows tall → ~7 visible lines after border/padding.
        s.last_dock_area = Some(Rect::new(0, 0, 52, 10));
        s.jobs.apply(rocm_dash_core::state::StateEvent::StartJob {
            id: "logs".into(),
            cmd: "rocm".into(),
            args: vec!["logs".into()],
        });
        for i in 0..20 {
            s.jobs.apply(rocm_dash_core::state::StateEvent::JobLine {
                id: "logs".into(),
                line: format!("line {i}"),
            });
        }
        // 20 lines, ~7 visible → max scroll-up is bounded, never past the top.
        s.scroll_dock(100);
        assert!(s.dock_logs_scroll <= 13, "clamped: {}", s.dock_logs_scroll);
        assert!(s.dock_logs_scroll > 0, "scrolled up some");
        s.scroll_dock(-100);
        assert_eq!(s.dock_logs_scroll, 0, "back to the tail");
    }

    #[test]
    fn scroll_instance_detail_clamps_to_measured_max() {
        let mut s = st();
        s.instance_detail_max_scroll = 9;
        // i16::MAX is the jump-to-end gesture; it must land on the measured
        // max, not overflow past it.
        s.scroll_instance_detail(i16::MAX);
        assert_eq!(s.instance_detail_scroll, 9, "jump-to-end clamps to max");
        // i16::MIN is jump-to-start; it must land on 0, not underflow.
        s.scroll_instance_detail(i16::MIN);
        assert_eq!(s.instance_detail_scroll, 0, "jump-to-start clamps to 0");
    }

    #[test]
    fn scroll_console_clamps_and_tracks_output() {
        let mut s = st();
        // No console → both axes clamp to 0 (no content to pan over).
        s.scroll_console(5, 5);
        assert_eq!(s.console_scroll, 0);
        assert_eq!(s.console_hscroll, 0, "no console → horizontal clamps to 0");
        s.jobs.apply(rocm_dash_core::state::StateEvent::StartJob {
            id: "logs".into(),
            cmd: "rocm".into(),
            args: vec!["logs".into()],
        });
        for i in 0..4 {
            s.jobs.apply(rocm_dash_core::state::StateEvent::JobLine {
                id: "logs".into(),
                line: format!("line {i}"),
            });
        }
        s.logs_view = Some(crate::ui::logs_view::LogsViewState {
            active_job: Some("logs".into()),
            ..Default::default()
        });
        // The vertical bound is the one the renderer measured, not the line
        // count: 4 lines in a 3-row body leaves exactly one row of travel.
        s.console_scroll = 0;
        s.console_max_scroll = 1;
        s.scroll_console(100, 0);
        assert_eq!(
            s.console_scroll, 1,
            "clamped to the measured viewport bound"
        );
        s.scroll_console(-100, 0);
        assert_eq!(s.console_scroll, 0);
        // Horizontal clamps to the widest line minus one ("line 0" = 6 chars).
        s.scroll_console(0, 100);
        assert_eq!(s.console_hscroll, 5, "clamped to max line width - 1");
        s.scroll_console(0, -100);
        assert_eq!(s.console_hscroll, 0);
    }

    #[test]
    fn scrolling_the_console_off_the_tail_pauses_follow_and_returning_resumes_it() {
        // The whole point of the vertical bound being the *measured* one: it is
        // the position "following" means, so moving off it must pause and
        // landing back on it must resume. A bound taken from the line count
        // would put the tail a viewport's worth of rows past where the content
        // ends, and following would chase a position the user can never reach.
        let mut s = st();
        s.console_max_scroll = 20;
        s.console_scroll = 20;
        s.console_follow = true;

        s.scroll_console(-5, 0);
        assert_eq!(s.console_scroll, 15);
        assert!(!s.console_follow, "scrolling back must pause following");

        s.scroll_console(3, 0);
        assert!(!s.console_follow, "still short of the tail, still paused");

        s.scroll_console(i16::MAX, 0);
        assert_eq!(s.console_scroll, 20);
        assert!(s.console_follow, "landing on the tail resumes following");
    }

    #[test]
    fn a_console_scrollbar_grab_follows_only_when_it_lands_on_the_tail() {
        // The mouse path writes the offset through a different door than the
        // keys do; it has to reach the same follow decision, or dragging the
        // bar to the bottom would leave a console that never moves again.
        let mut s = st();
        s.console_max_scroll = 20;
        s.console_follow = true;

        s.apply_scroll_grab(ScrollTarget::Console, 8, 0);
        assert_eq!(s.console_scroll, 8);
        assert!(
            !s.console_follow,
            "a grab short of the tail pauses following"
        );

        s.apply_scroll_grab(ScrollTarget::Console, 20, 0);
        assert_eq!(s.console_scroll, 20);
        assert!(s.console_follow, "a grab onto the tail resumes following");

        // A position past the bound has to land ON the bound, not past it.
        // Following is derived from the offset equalling the bound, so an
        // offset allowed above it would read as "not at the tail" forever and
        // the console would never follow again — a console wedged by one stale
        // frame, which is exactly the bug this change exists to remove. The
        // handle a drag resolves against is drawn a frame before the mouse
        // event arrives, so it can outlive the buffer it was measured from.
        s.apply_scroll_grab(ScrollTarget::Console, 9_999, 0);
        assert_eq!(s.console_scroll, 20, "clamped to the measured bound");
        assert!(s.console_follow, "and still recognised as the tail");
    }

    #[test]
    fn re_running_a_job_under_the_same_id_stops_carrying_the_old_runs_position() {
        // The case the job-id key cannot see, and the one that actually
        // happens: Examine's `r`, and the install and update retries, all
        // re-run under a stable literal id, so the id is equal across exactly
        // the boundary where the output ring was replaced.
        //
        // The top of the buffer is what makes it bite. At any other offset
        // `TailViewport`'s re-arm clause rescues it, because the stored offset
        // is past the new run's bound of 0; at 0 it is not past it, so a
        // paused console stays paused over a run that has printed nothing.
        // `Home` — which this change binds — puts a reader there in one press.
        let mut s = st();
        s.sync_console_to_job("examine", 1);
        s.console_max_scroll = 50;
        s.set_console_scroll(0);
        assert!(
            !s.console_follow,
            "fixture check: the reader paused at the top"
        );

        s.sync_console_to_job("examine", 2);

        assert!(s.console_follow, "a re-run starts following again");
        assert_eq!(s.console_max_scroll, 0, "and with no bound carried over");
    }

    #[test]
    fn a_console_redrawn_for_the_same_run_keeps_the_readers_position() {
        // The other half: this runs on every frame, so resetting whenever it
        // is called would wipe the reader's position on every repaint and make
        // scrolling back impossible.
        let mut s = st();
        s.sync_console_to_job("install-sdk", 7);
        s.console_max_scroll = 50;
        s.set_console_scroll(20);

        s.sync_console_to_job("install-sdk", 7);

        assert_eq!(s.console_scroll, 20, "the same run keeps its position");
        assert!(!s.console_follow, "and stays paused");
    }

    #[test]
    fn the_reducer_gives_every_run_of_a_stable_id_its_own_number() {
        // What the test above stands on: `sync_console_to_job` can only tell
        // two runs apart if the reducer numbers them apart, and both runs here
        // carry the one id the managers reuse.
        use rocm_dash_core::state::{State, StateEvent};
        let mut jobs = State::default();
        let start = || StateEvent::StartJob {
            id: "examine".into(),
            cmd: "rocm".into(),
            args: vec!["examine".into()],
        };
        jobs.apply(start());
        let first = jobs.job("examine").unwrap().run;
        // A re-run only happens once the previous one finished: `StartJob` is
        // deliberately a no-op against a job that is still running.
        jobs.apply(StateEvent::JobDone {
            id: "examine".into(),
            code: 0,
        });
        jobs.apply(start());
        let second = jobs.job("examine").unwrap().run;

        assert_ne!(
            first, second,
            "two runs of one id must not share a run number"
        );
    }

    #[test]
    fn tail_viewport_follows_appended_rows_until_the_reader_scrolls_away() {
        // Content that fits needs no travel, and a surface over it is trivially
        // at its own tail.
        let fits = TailViewport::measure(4, 10, 0, true);
        assert_eq!(fits.max_scroll, 0);
        assert_eq!(fits.scroll, 0);
        assert!(fits.follow);

        // Following: the offset is pulled to the tail as rows arrive, so the
        // newest row stays the last one on screen.
        let following = TailViewport::measure(30, 10, 0, true);
        assert_eq!(following.max_scroll, 20);
        assert_eq!(following.scroll, 20, "a following surface renders the tail");

        // Not following: the reader's position is kept even as rows arrive
        // beneath it — that is what makes the output readable at all.
        let held = TailViewport::measure(30, 10, 5, false);
        assert_eq!(held.scroll, 5);
        assert!(!held.follow);
        let more_arrived = TailViewport::measure(60, 10, 5, false);
        assert_eq!(
            more_arrived.scroll, 5,
            "appended rows must not move a reader"
        );
        assert!(!more_arrived.follow);

        // An offset past the bound means the content shrank or the window grew
        // under it; that re-arms following rather than stranding the surface.
        let shrank = TailViewport::measure(12, 10, 40, false);
        assert_eq!(shrank.scroll, 2);
        assert!(shrank.follow);
    }

    #[test]
    fn tail_viewport_bound_leaves_no_blank_space_past_the_last_row() {
        // The bound is content minus viewport, never content minus one: the
        // latter would let the last row be dragged up to the first line with an
        // empty surface beneath it.
        let v = TailViewport::measure(30, 10, 0, true);
        assert_eq!(v.max_scroll, 20);
        assert_eq!(
            v.rendered_rows - usize::from(v.max_scroll),
            v.viewport_rows,
            "at the bound, the remaining rows exactly fill the viewport"
        );
    }

    #[test]
    fn tail_viewport_saturates_rather_than_wrapping_on_a_huge_buffer() {
        let v = TailViewport::measure(usize::MAX, 10, 0, true);
        assert_eq!(v.max_scroll, u16::MAX);
        assert_eq!(v.scroll, u16::MAX);
    }
}
