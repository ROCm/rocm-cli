// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Plain-text progress for a long step that has no terminal of its own to
//! animate: the one component an engine crate uses to say "still working" and
//! "this much has arrived".
//!
//! `apps/rocm`'s `cli_progress` spinners repaint one line in place and are
//! gated on a terminal, but an engine crate may not depend on `apps/rocm`
//! (`cargo xtask check-crate-edges`), and a line rewritten in place is no use
//! in a redirected log. A [`StepProgress`] writes whole lines, so the same
//! output reaches a terminal and a file. A step the CLI owns (a download, a
//! subprocess it waits on) uses the `cli_progress` spinners; a step an engine
//! runs in-process uses this.
//!
//! Two things come out of it, and both are measured against the last line
//! written, so while its thread runs the output is never silent for longer than
//! [`ProgressConfig::heartbeat_period`] (a thread that cannot be started leaves
//! the step without a heartbeat, which does not fail the step):
//!
//! - a progress line for every [`Sample`] reported, throttled to one per
//!   [`ProgressConfig::min_progress_interval`] (a new file, and the moment a
//!   file completes, are always written);
//! - a heartbeat line when nothing has been written for a full heartbeat
//!   period, naming the step, the bytes last seen if any, and how long it has
//!   been running.
//!
//! A line is written with SIGPIPE ignored ([`crate::with_sigpipe_ignored`]), so a
//! reader that went away does not end the step the line only reports on. That
//! disposition is process-wide: for as long as a write lasts, and a reader that
//! stops draining a full pipe makes it last as long as it stays stopped, another
//! thread's write to a closed pipe returns an error (a `println!` panics) instead of
//! ending the process quietly. The engine stdio client accepts the same window for
//! its stderr forwarding (the module doc of `rocm-engine-protocol`'s `stdio_client`).
//!
//! What this module adds to a line is ASCII, so redirected output is never
//! misdecoded; a label or file name is written as its caller gave it. Dropping a
//! [`StepProgress`] stops its thread before returning, so a finished step
//! prints nothing further.

use std::fmt::Write as _;
use std::io::Write;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::human_format::format_bytes;

/// Longest a [`StepProgress`] stays silent.
///
/// Kept under ten seconds, the longest silence the README promises for an engine
/// install ("not quiet for more than about ten seconds"), so scheduling jitter
/// still lands inside it; `heartbeat_period_stays_inside_the_silence_budget` pins
/// that.
pub const HEARTBEAT_PERIOD: Duration = Duration::from_secs(8);

/// Fewest seconds between two throttled progress lines. Below
/// [`HEARTBEAT_PERIOD`], so a stream of samples keeps the heartbeat quiet.
pub const MIN_PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

/// The shortest a thread sleeps between checks, so a zero or tiny period in a
/// test cannot spin.
const MIN_WAIT: Duration = Duration::from_millis(5);

/// How often a [`StepProgress`] speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgressConfig {
    /// Silence after which the heartbeat writes a line.
    pub heartbeat_period: Duration,
    /// Fewest time between two throttled progress lines.
    pub min_progress_interval: Duration,
}

impl Default for ProgressConfig {
    fn default() -> Self {
        Self {
            heartbeat_period: HEARTBEAT_PERIOD,
            min_progress_interval: MIN_PROGRESS_INTERVAL,
        }
    }
}

/// One reading of a transfer: which file, how many bytes so far, and the total
/// when the source knows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sample<'a> {
    /// 1-based position of this file and the number of files, when known.
    pub file: Option<(u32, u32)>,
    /// The file's name, when known.
    pub name: Option<&'a str>,
    /// Bytes received so far for this file.
    pub bytes: u64,
    /// Bytes expected for this file; `None` or `0` when the source cannot say.
    pub total: Option<u64>,
}

/// The trailing `" <bytes> / <total> (<pct>%)"` (or `" <bytes>"` when the
/// total is unknown) portion of a progress label, kept apart from the
/// operation prefix so a caller can always keep it visible.
///
/// This is the one "bytes / total (percent)" formatter, shared by the CLI's
/// spinners and [`StepProgress`]: a new progress display reuses it rather than
/// formatting its own.
pub fn format_progress_suffix(bytes: u64, total: Option<u64>) -> String {
    match total {
        Some(total) if total > 0 => {
            // Floor rather than round: a multi-gigabyte transfer sitting at
            // 99.5% must not be shown as "complete" while bytes are still
            // outstanding. 100% is reserved for `bytes >= total`. Integer
            // arithmetic in u128 (rather than an f64 ratio) avoids adjacent
            // huge u64 values collapsing to the same float and reporting
            // 100% early.
            let pct = if bytes >= total {
                100
            } else {
                ((u128::from(bytes) * 100) / u128::from(total)) as u64
            };
            format!(
                " {} / {} ({pct}%)",
                format_bytes(bytes),
                format_bytes(total)
            )
        }
        _ => format!(" {}", format_bytes(bytes)),
    }
}

/// A duration as `5s`, `2m 10s` or `1h 02m`.
pub fn format_elapsed(elapsed: Duration) -> String {
    let secs = elapsed.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

/// The file a run of samples belongs to.
type FileKey = (Option<(u32, u32)>, Option<String>);

/// What to print and when, with the clock passed in so every state is testable
/// without sleeping.
#[derive(Debug)]
struct Core {
    label: String,
    config: ProgressConfig,
    started: Instant,
    last_emit: Instant,
    current: Option<FileKey>,
    file_started: Instant,
    file_base_bytes: u64,
    last_bytes: Option<u64>,
    completed: bool,
}

impl Core {
    fn new(label: &str, config: ProgressConfig, now: Instant) -> Self {
        Self {
            label: label.to_owned(),
            config,
            started: now,
            last_emit: now,
            current: None,
            file_started: now,
            file_base_bytes: 0,
            last_bytes: None,
            completed: false,
        }
    }

    fn on_sample(&mut self, now: Instant, sample: &Sample<'_>) -> Option<String> {
        let key = (sample.file, sample.name.map(str::to_owned));
        // A count that goes backwards is a retried transfer starting over.
        let new_file = self.current.as_ref() != Some(&key)
            || self.last_bytes.is_some_and(|prev| sample.bytes < prev);
        if new_file {
            self.current = Some(key);
            self.file_started = now;
            self.file_base_bytes = sample.bytes;
            self.completed = false;
        }
        self.last_bytes = Some(sample.bytes);
        let complete = sample.total.is_some_and(|t| t > 0 && sample.bytes >= t);
        let due = new_file
            || (complete && !self.completed)
            || now.saturating_duration_since(self.last_emit) >= self.config.min_progress_interval;
        if !due {
            return None;
        }
        if complete {
            self.completed = true;
        }
        self.last_emit = now;
        Some(self.progress_line(now, sample))
    }

    fn progress_line(&self, now: Instant, sample: &Sample<'_>) -> String {
        let mut line = format!("{}:", self.label);
        if let Some((index, count)) = sample.file {
            let _ = write!(line, " [{index}/{count}]");
        }
        if let Some(name) = sample.name {
            line.push(' ');
            line.push_str(name);
        }
        line.push_str(&format_progress_suffix(sample.bytes, sample.total));
        let file_elapsed = now.saturating_duration_since(self.file_started);
        let moved = sample.bytes.saturating_sub(self.file_base_bytes);
        if file_elapsed >= Duration::from_secs(1) && moved > 0 {
            let rate = (moved as f64 / file_elapsed.as_secs_f64()) as u64;
            if rate > 0 {
                let _ = write!(line, ", {}/s", format_bytes(rate));
                if let Some(total) = sample.total.filter(|t| *t > sample.bytes) {
                    let eta = Duration::from_secs((total - sample.bytes) / rate);
                    let _ = write!(line, ", ETA {}", format_elapsed(eta));
                }
            }
        }
        let _ = write!(
            line,
            ", {} elapsed",
            format_elapsed(now.saturating_duration_since(self.started))
        );
        line
    }

    fn on_tick(&mut self, now: Instant) -> Option<String> {
        if now.saturating_duration_since(self.last_emit) < self.config.heartbeat_period {
            return None;
        }
        self.last_emit = now;
        let elapsed = format_elapsed(now.saturating_duration_since(self.started));
        Some(match self.last_bytes {
            Some(bytes) => format!(
                "{} still running, {} so far ({elapsed} elapsed)",
                self.label,
                format_bytes(bytes)
            ),
            None => format!("{} still running ({elapsed} elapsed)", self.label),
        })
    }

    fn next_tick_in(&self, now: Instant) -> Duration {
        self.config
            .heartbeat_period
            .saturating_sub(now.saturating_duration_since(self.last_emit))
            .max(MIN_WAIT)
    }
}

struct Inner {
    core: Core,
    out: Box<dyn Write + Send>,
    stop: bool,
}

impl Inner {
    fn write_line(&mut self, line: &str) {
        // One write per line so another writer to the same stream cannot land
        // in the middle of it. A closed stream has nobody left to tell, and
        // `rocm` ends on SIGPIPE by default (`reset_sigpipe` in `apps/rocm`), so
        // the write runs with it ignored: a reader that went away must not end
        // the step this line only reports on.
        let out = &mut self.out;
        let _ = crate::with_sigpipe_ignored(|| {
            out.write_all(format!("{line}\n").as_bytes())?;
            out.flush()
        });
    }
}

struct Shared {
    inner: Mutex<Inner>,
    wake: Condvar,
}

fn lock(shared: &Shared) -> MutexGuard<'_, Inner> {
    shared.inner.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Progress for one long step: write [`Sample`]s as they arrive and let the
/// heartbeat cover the gaps. Drop it when the step ends.
pub struct StepProgress {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl StepProgress {
    /// Start reporting `label` on stderr with the default timing.
    pub fn start(label: &str) -> Self {
        Self::start_with(
            label,
            ProgressConfig::default(),
            Box::new(std::io::stderr()),
        )
    }

    /// Start reporting `label` to `out` with `config`.
    pub fn start_with(label: &str, config: ProgressConfig, out: Box<dyn Write + Send>) -> Self {
        let shared = Arc::new(Shared {
            inner: Mutex::new(Inner {
                core: Core::new(label, config, Instant::now()),
                out,
                stop: false,
            }),
            wake: Condvar::new(),
        });
        let worker = Arc::clone(&shared);
        // A thread that cannot be started leaves the step without a heartbeat,
        // which must not fail the step it decorates.
        let thread = thread::Builder::new()
            .name("step-progress".to_owned())
            .spawn(move || heartbeat_loop(&worker))
            .ok();
        Self { shared, thread }
    }

    /// Report one reading. Writes a line when one is due.
    pub fn report(&self, sample: &Sample<'_>) {
        let mut inner = lock(&self.shared);
        if let Some(line) = inner.core.on_sample(Instant::now(), sample) {
            inner.write_line(&line);
        }
    }

    /// A callback with the shape [`crate::download_file_to_path_with_progress`]
    /// takes, reporting one file under `name`.
    pub fn download_callback(&self, name: Option<&str>) -> impl FnMut(u64, Option<u64>) + '_ {
        let name = name.map(str::to_owned);
        move |bytes, total| {
            self.report(&Sample {
                file: None,
                name: name.as_deref(),
                bytes,
                total,
            });
        }
    }
}

fn heartbeat_loop(shared: &Shared) {
    let mut inner = lock(shared);
    while !inner.stop {
        let now = Instant::now();
        if let Some(line) = inner.core.on_tick(now) {
            inner.write_line(&line);
        }
        let wait = inner.core.next_tick_in(Instant::now());
        inner = match shared.wake.wait_timeout(inner, wait) {
            Ok((guard, _)) => guard,
            Err(poisoned) => poisoned.into_inner().0,
        };
    }
}

impl Drop for StepProgress {
    fn drop(&mut self) {
        lock(&self.shared).stop = true;
        self.shared.wake.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);
    const GIB: u64 = 1024 * 1024 * 1024;

    fn core(base: Instant) -> Core {
        Core::new("Installing backend", ProgressConfig::default(), base)
    }

    fn sample(bytes: u64, total: Option<u64>) -> Sample<'static> {
        Sample {
            file: Some((1, 2)),
            name: Some("llama.zip"),
            bytes,
            total,
        }
    }

    #[test]
    fn format_progress_suffix_shows_bytes_and_percent_when_total_is_known() {
        assert_eq!(
            format_progress_suffix(GIB, Some(4 * GIB)),
            " 1.0 GiB / 4.0 GiB (25%)"
        );
    }

    #[test]
    fn format_progress_suffix_omits_total_when_unknown() {
        let rendered = format_progress_suffix(883_147_264, None);
        assert!(
            !rendered.contains('/') && !rendered.contains('%'),
            "no total means no fraction or percentage: {rendered}"
        );
        assert!(
            rendered.starts_with(' '),
            "format_progress_suffix's None-total branch must keep its own leading space: {rendered}"
        );
    }

    #[test]
    fn format_progress_suffix_treats_a_zero_total_as_unknown() {
        assert_eq!(format_progress_suffix(2048, Some(0)), " 2.0 KiB");
    }

    #[test]
    fn format_progress_suffix_clamps_percent_at_100_when_bytes_exceeds_total() {
        let rendered = format_progress_suffix(105, Some(100));
        assert!(
            rendered.contains("(100%)"),
            "a server sending a few bytes past its declared length must not report over 100%: {rendered}"
        );
    }

    #[test]
    fn format_progress_suffix_does_not_round_up_to_100_before_completion() {
        let rendered = format_progress_suffix(995, Some(1000));
        assert!(
            rendered.contains("(99%)"),
            "99.5% must floor to 99%, not round up to a premature 100%: {rendered}"
        );
    }

    #[test]
    fn format_progress_suffix_does_not_round_up_to_100_for_huge_totals() {
        // An f64 ratio can't distinguish adjacent values this close to
        // u64::MAX — it collapses to 1.0 and would misreport 100% while a
        // byte is still outstanding. Integer arithmetic must not.
        let rendered = format_progress_suffix(u64::MAX - 1, Some(u64::MAX));
        assert!(
            !rendered.contains("(100%)"),
            "a single outstanding byte out of u64::MAX must not show as complete: {rendered}"
        );
    }

    #[test]
    fn format_elapsed_scales_from_seconds_to_hours() {
        assert_eq!(format_elapsed(Duration::from_secs(5)), "5s");
        assert_eq!(format_elapsed(Duration::from_secs(130)), "2m 10s");
        assert_eq!(format_elapsed(Duration::from_mins(62)), "1h 02m");
    }

    #[test]
    fn heartbeat_period_stays_inside_the_silence_budget() {
        // The README's promise: no silent gap beyond about ten seconds.
        assert!(HEARTBEAT_PERIOD <= Duration::from_secs(10));
        assert!(MIN_PROGRESS_INTERVAL < HEARTBEAT_PERIOD);
    }

    #[test]
    fn the_first_sample_is_written_at_once() {
        let base = Instant::now();
        let mut core = core(base);
        assert_eq!(
            core.on_sample(base, &sample(GIB / 2, Some(2 * GIB)))
                .as_deref(),
            Some("Installing backend: [1/2] llama.zip 512.0 MiB / 2.0 GiB (25%), 0s elapsed")
        );
    }

    #[test]
    fn samples_inside_the_throttle_window_are_not_written() {
        let base = Instant::now();
        let mut core = core(base);
        core.on_sample(base, &sample(1, Some(GIB)));
        assert_eq!(
            core.on_sample(base + 4 * SECOND, &sample(2, Some(GIB))),
            None
        );
        assert!(
            core.on_sample(base + 5 * SECOND, &sample(3, Some(GIB)))
                .is_some()
        );
    }

    #[test]
    fn an_unknown_total_shows_bytes_and_elapsed_but_no_percent_or_eta() {
        let base = Instant::now();
        let mut core = core(base);
        core.on_sample(base, &sample(0, None));
        assert_eq!(
            core.on_sample(base + 6 * SECOND, &sample(6 * 1024 * 1024, None))
                .as_deref(),
            Some("Installing backend: [1/2] llama.zip 6.0 MiB, 1.0 MiB/s, 6s elapsed")
        );
    }

    #[test]
    fn a_known_total_adds_rate_and_eta() {
        let base = Instant::now();
        let mut core = core(base);
        core.on_sample(base, &sample(0, Some(60 * 1024 * 1024)));
        assert_eq!(
            core.on_sample(
                base + 6 * SECOND,
                &sample(6 * 1024 * 1024, Some(60 * 1024 * 1024))
            )
            .as_deref(),
            Some(
                "Installing backend: [1/2] llama.zip 6.0 MiB / 60.0 MiB (10%), 1.0 MiB/s, ETA 54s, 6s elapsed"
            )
        );
    }

    #[test]
    fn a_new_file_is_written_at_once_and_counts_its_rate_from_zero() {
        let base = Instant::now();
        let mut core = core(base);
        core.on_sample(base, &sample(10 * 1024 * 1024, Some(20 * 1024 * 1024)));
        let second = |bytes: u64| Sample {
            file: Some((2, 2)),
            name: Some("rocm.zip"),
            bytes,
            total: Some(GIB),
        };
        assert_eq!(
            core.on_sample(base + SECOND, &second(0)).as_deref(),
            Some("Installing backend: [2/2] rocm.zip 0 B / 1.0 GiB (0%), 1s elapsed")
        );
        // Six seconds into the second file, 6 MiB in: the rate is that file's own,
        // counted from where it began (the first file's 10 MiB and its start time
        // play no part), and the ETA follows from it.
        assert_eq!(
            core.on_sample(base + 7 * SECOND, &second(6 * 1024 * 1024))
                .as_deref(),
            Some(
                "Installing backend: [2/2] rocm.zip 6.0 MiB / 1.0 GiB (0%), 1.0 MiB/s, ETA 16m 58s, 7s elapsed"
            )
        );
    }

    #[test]
    fn a_count_that_goes_backwards_is_a_retry_and_is_written_at_once() {
        let base = Instant::now();
        let mut core = core(base);
        let mib = 1024 * 1024;
        core.on_sample(base, &sample(10 * mib, Some(60 * mib)));
        assert!(
            core.on_sample(base + SECOND, &sample(mib, Some(60 * mib)))
                .is_some()
        );
        // Six seconds later, 6 MiB further: the rate is counted from where the retry
        // began, not from the 10 MiB the failed attempt had reached, and the ETA
        // follows from it.
        assert_eq!(
            core.on_sample(base + 7 * SECOND, &sample(7 * mib, Some(60 * mib)))
                .as_deref(),
            Some(
                "Installing backend: [1/2] llama.zip 7.0 MiB / 60.0 MiB (11%), 1.0 MiB/s, ETA 53s, 7s elapsed"
            )
        );
    }

    #[test]
    fn completion_is_written_at_once_and_only_once() {
        let base = Instant::now();
        let mut core = core(base);
        core.on_sample(base, &sample(0, Some(1000)));
        let line = core
            .on_sample(base + SECOND, &sample(1000, Some(1000)))
            .expect("the completing sample is due");
        assert!(line.contains("(100%)"), "{line}");
        assert_eq!(
            core.on_sample(base + 2 * SECOND, &sample(1000, Some(1000))),
            None
        );
    }

    #[test]
    fn nothing_is_written_before_a_step_has_been_quiet_for_a_full_period() {
        let base = Instant::now();
        let mut core = core(base);
        assert_eq!(
            core.on_tick(base + HEARTBEAT_PERIOD.saturating_sub(SECOND)),
            None
        );
    }

    #[test]
    fn a_quiet_step_gets_one_heartbeat_per_period() {
        let base = Instant::now();
        let mut core = core(base);
        assert_eq!(
            core.on_tick(base + HEARTBEAT_PERIOD).as_deref(),
            Some("Installing backend still running (8s elapsed)")
        );
        assert_eq!(core.on_tick(base + HEARTBEAT_PERIOD + SECOND), None);
        assert_eq!(
            core.on_tick(base + 2 * HEARTBEAT_PERIOD).as_deref(),
            Some("Installing backend still running (16s elapsed)")
        );
    }

    #[test]
    fn everything_the_module_adds_to_a_line_is_ascii() {
        let base = Instant::now();
        let mut core = core(base);
        let mut lines = Vec::new();
        lines.extend(core.on_sample(base, &sample(0, Some(60 * 1024 * 1024))));
        lines.extend(core.on_sample(
            base + 6 * SECOND,
            &sample(6 * 1024 * 1024, Some(60 * 1024 * 1024)),
        ));
        lines.extend(core.on_sample(base + 12 * SECOND, &sample(7 * 1024 * 1024, None)));
        lines.extend(core.on_tick(base + 20 * SECOND));
        lines.extend(core.on_tick(base + Duration::from_hours(2)));
        let mut quiet = self::core(base);
        lines.extend(quiet.on_tick(base + HEARTBEAT_PERIOD));
        // One line of each shape: progress with and without a total, with rate
        // and ETA, and the heartbeat with and without a byte count.
        assert_eq!(lines.len(), 6, "{lines:#?}");
        for line in &lines {
            assert!(line.is_ascii(), "{line}");
        }
    }

    #[test]
    fn a_heartbeat_after_samples_names_the_bytes_last_seen() {
        let base = Instant::now();
        let mut core = core(base);
        core.on_sample(base, &sample(GIB, Some(4 * GIB)));
        assert_eq!(
            core.on_tick(base + HEARTBEAT_PERIOD).as_deref(),
            Some("Installing backend still running, 1.0 GiB so far (8s elapsed)")
        );
    }

    #[test]
    fn a_written_progress_line_keeps_the_heartbeat_quiet() {
        let base = Instant::now();
        let mut core = core(base);
        core.on_sample(base + 6 * SECOND, &sample(1, None));
        assert_eq!(core.on_tick(base + HEARTBEAT_PERIOD + SECOND), None);
    }

    /// A writer the test can read back while the thread owns the other end.
    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl SharedBuf {
        fn text(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap_or_else(PoisonError::into_inner))
                .into_owned()
        }
    }

    fn quick(period_ms: u64) -> ProgressConfig {
        ProgressConfig {
            heartbeat_period: Duration::from_millis(period_ms),
            min_progress_interval: Duration::from_millis(period_ms / 2),
        }
    }

    #[test]
    fn a_running_step_prints_heartbeats_and_a_finished_one_prints_nothing_more() {
        let buf = SharedBuf::default();
        let progress = StepProgress::start_with("Extracting", quick(30), Box::new(buf.clone()));
        thread::sleep(Duration::from_millis(250));
        drop(progress);
        let written = buf.text();
        let lines: Vec<&str> = written.lines().collect();
        assert!(
            lines.len() >= 2,
            "expected repeated heartbeats: {written:?}"
        );
        assert!(
            lines
                .iter()
                .all(|l| l.starts_with("Extracting still running (")),
            "{written:?}"
        );
        thread::sleep(Duration::from_millis(150));
        assert_eq!(buf.text(), written, "a dropped step must not print again");
    }

    #[test]
    fn a_step_that_ends_before_the_first_period_prints_nothing_and_drops_promptly() {
        let buf = SharedBuf::default();
        let progress = StepProgress::start_with(
            "Extracting",
            ProgressConfig::default(),
            Box::new(buf.clone()),
        );
        // Let the thread reach its wait first: dropped before that, it would
        // see the stop flag without ever sleeping and the wake-up goes untested.
        thread::sleep(Duration::from_millis(150));
        let started = Instant::now();
        drop(progress);
        assert!(
            started.elapsed() < SECOND * 2,
            "drop must wake the thread, not wait out the heartbeat period"
        );
        assert_eq!(buf.text(), "");
    }

    #[test]
    fn report_writes_a_progress_line_through_the_live_step() {
        let buf = SharedBuf::default();
        let progress = StepProgress::start_with(
            "Downloading engine",
            ProgressConfig::default(),
            Box::new(buf.clone()),
        );
        progress.download_callback(Some("lemonade.zip"))(2048, Some(4096));
        drop(progress);
        assert!(
            buf.text()
                .starts_with("Downloading engine: lemonade.zip 2.0 KiB / 4.0 KiB (50%), "),
            "{:?}",
            buf.text()
        );
    }

    /// A line for a reader that has gone away must not end the process. `rocm`
    /// runs with SIGPIPE at its default action (`reset_sigpipe` in `apps/rocm`),
    /// under which the write to a closed pipe is fatal unless the writer ignores
    /// the signal. The disposition is process-wide and the harness leaves it
    /// ignored, so the check runs in a re-executed child that installs the
    /// default first, as `sigpipe::tests` do.
    #[cfg(unix)]
    #[test]
    #[allow(unsafe_code)] // libc::signal, to install the default action in the child
    fn a_progress_line_for_a_reader_that_has_gone_does_not_end_the_process() {
        use std::process::{Command, Stdio};

        const ARM: &str = "ROCM_TEST_STEP_PROGRESS_SIGPIPE_ARM";
        if std::env::var_os(ARM).is_some() {
            // SAFETY: installing a signal disposition is always safe.
            unsafe {
                libc::signal(libc::SIGPIPE, libc::SIG_DFL);
            }
            let mut reader = Command::new("true")
                .stdin(Stdio::piped())
                .spawn()
                .expect("spawn a process that exits immediately");
            let stdin = reader.stdin.take().expect("its stdin");
            reader.wait().expect("reap it, so the read end is closed");
            let progress =
                StepProgress::start_with("Installing", ProgressConfig::default(), Box::new(stdin));
            progress.report(&sample(1, None));
            return;
        }

        let output = Command::new(std::env::current_exe().expect("current test executable"))
            .args([
                "step_progress::tests::a_progress_line_for_a_reader_that_has_gone_does_not_end_the_process",
                "--exact",
                "--nocapture",
            ])
            .env(ARM, "1")
            .output()
            .expect("re-exec the test arm in a child process");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "the child failed (signal {:?}; SIGPIPE is {}): {:?}\nstdout: {stdout}\nstderr: {stderr}",
            std::os::unix::process::ExitStatusExt::signal(&output.status),
            libc::SIGPIPE,
            output.status
        );
        // A filter that matches no test also exits 0, so a renamed test would
        // pass here without the child having run.
        assert!(
            stdout.contains(
                "test step_progress::tests::a_progress_line_for_a_reader_that_has_gone_does_not_end_the_process ... ok"
            ),
            "the child did not run the test arm:\n{stdout}"
        );
    }
}
