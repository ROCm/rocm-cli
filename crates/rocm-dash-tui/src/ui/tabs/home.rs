// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Home tab — the landing "instrument cluster".
//!
//! Composes the home layout against live `AppState` (read-only): a hero GPU
//! gauge + spark, a stacked VRAM/TEMP/POWER mini-spark cluster, and Running /
//! Health / Updates tiles. Empty/absent telemetry renders honest placeholders
//! rather than synthetic numbers — and pairs every "nothing to show" state
//! with a hint at the tab/key that would produce something, so no tile is a
//! dead end.
//!
//! Home is the default tab (`ActiveTab::Home`) and is reachable by Tab / digit `1`.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use rocm_dash_core::metrics::Instance;
use rocm_dash_core::state::JobStatus;

use crate::app::{AppState, ConnState, UpdateStatus};
use crate::ui::format;
use crate::ui::gradient::GradientGauge;
use crate::ui::panel::{self, BoxRole};
use crate::ui::sparkline::BrailleSparkline;
use crate::ui::theme::Theme;

/// Summed VRAM used / summed VRAM total across all GPUs, as a percentage.
/// `total == 0` is a legitimate state (e.g. the Windows collector can't
/// correlate a multi-adapter host to specific VRAM sizes) — must read as
/// `0.0`, not `used / 1 * 100`.
fn vram_used_pct(snap: &rocm_dash_core::metrics::Snapshot) -> f64 {
    // Only GPUs with a known total count, on both sides of the ratio: an
    // unknown-total GPU's used VRAM must not inflate the others' percentage.
    let known = || snap.gpus.iter().filter(|g| g.vram_total_mb > 0);
    let used: u64 = known().map(|g| g.vram_used_mb).sum();
    let total: u64 = known().map(|g| g.vram_total_mb).sum();
    if total > 0 {
        used as f64 / total as f64 * 100.0
    } else {
        0.0
    }
}

/// History series helper: map each snapshot to a 0..=100 magnitude via `pick`.
///
/// Delegates the GPU-less skip to [`crate::ui::widgets::gpu_history`], which
/// owns that rule for every panel that draws a GPU series.
fn history<F: Fn(&rocm_dash_core::metrics::Snapshot) -> f64>(
    state: &AppState,
    pick: F,
) -> Vec<u64> {
    crate::ui::widgets::gpu_history(state.history.iter(), pick)
}

/// The POWER trace: the node's usable board power over the recent snapshots,
/// scaled to a nominal 1 kW ceiling (power can exceed 100 W, the trace is 0-100).
///
/// It uses the same filtered sum as the headline label beside it, so a faulty
/// sensor cannot show in one and not the other.
fn power_trace(state: &AppState) -> Vec<u64> {
    history(state, |s| {
        rocm_dash_core::efficiency::node_power_w(&s.gpus) / 10.0
    })
}

/// Label for the node-load sparkline: no data → `—`; simulated telemetry is
/// never labeled "live" (it reads `sim`); otherwise a live feed.
const fn node_load_label(hist_empty: bool, simulated: bool) -> &'static str {
    if hist_empty {
        "—"
    } else if simulated {
        "sim"
    } else {
        "live"
    }
}

/// True until the first snapshot has arrived at all. Drives only the hero
/// title's "Detecting GPU…" placeholder — a snapshot that arrived but
/// carries no GPUs (or a legitimately-zero field) is a known state, not a
/// still-loading one, and reads "Unknown GPU" instead (see
/// `node_throughput_title`). Uses the sticky `has_received_gpu_snapshot`
/// rather than `latest`: `latest` is wiped on disconnect, replay end, and
/// seek, none of which mean detection restarted. `Connected` arrives before
/// the first snapshot, so it still reads pending, but a `Disconnected`
/// before any snapshot is a failed connection (the reconnect loop never
/// delivers one), not a loading window, and reads "Unknown GPU". For the
/// numeric "—" placeholders, see `gpu_data_unavailable`.
const fn gpu_telemetry_pending(state: &AppState) -> bool {
    !state.has_received_gpu_snapshot
        && state.latest.is_none()
        && !matches!(state.conn, ConnState::Disconnected { .. })
}

/// True when there's no usable per-GPU data to show a number for: either no
/// snapshot has arrived yet, or one arrived but carries no GPUs at all.
/// Drives the headline util/vram/temp/power "—" placeholders — distinct
/// from `gpu_telemetry_pending`, which only gates the hero title.
fn gpu_data_unavailable(state: &AppState) -> bool {
    state.latest.as_ref().is_none_or(|s| s.gpus.is_empty())
}

/// Peak GPU utilization across the GPUs in a snapshot (the headline metric).
fn snap_util(s: &rocm_dash_core::metrics::Snapshot) -> f64 {
    s.gpus
        .iter()
        .map(|g| f64::from(g.gpu_utilization_pct))
        .fold(0.0, f64::max)
}

/// Sums the finite values `pick` yields across instances, or `None` when no
/// instance contributed one. The `Option` is the point: "nothing reported a
/// value" has to stay distinct from "every reporter measured zero", which a
/// bare sum cannot express. A single NaN/Infinity sample is dropped rather
/// than allowed to poison the total, as `gen_tps_cell` does per instance.
/// `Iterator::sum` is deliberately avoided — its `f64` identity is `-0.0`, so
/// an empty iterator sums to `-0.0` and renders as `"-0"`.
fn instance_aggregate<F>(state: &AppState, pick: F) -> Option<f64>
where
    F: Fn(&rocm_dash_core::metrics::Instance) -> Option<f64>,
{
    state
        .instances
        .values()
        .filter_map(pick)
        .filter(|v| v.is_finite())
        .fold(None, |acc, v| Some(acc.unwrap_or(0.0) + v))
}

/// A labeled one-row instrument: `LABEL ▁▂▃▅▆▇  value`. Port of the mock's
/// `mini_spark`; `accent` picks the flat throughput tint, else value-gradient.
fn mini_spark(
    f: &mut Frame,
    area: Rect,
    label: &str,
    val: &str,
    data: &[u64],
    accent: bool,
    theme: &Theme,
) {
    if area.height == 0 {
        return;
    }
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            label,
            Style::default().fg(theme.muted),
        ))),
        Rect::new(area.x, area.y, area.width.min(6), 1),
    );
    let lw = label.chars().count() as u16 + 1;
    let vw = val.chars().count() as u16 + 1;
    let sw = area.width.saturating_sub(lw + vw);
    if sw > 1 {
        let sa = Rect::new(area.x + lw, area.y, sw, 1);
        let mut s = BrailleSparkline::new(data).max(100);
        s = if accent {
            s.style(Style::default().fg(theme.accent))
        } else {
            s.style(Style::default().fg(theme.accent))
                .gradient(theme.ok, theme.warn, theme.err)
        };
        f.render_widget(s, sa);
    }
    let vx = area.x + area.width.saturating_sub(vw - 1);
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            val,
            Style::default().fg(if accent { theme.accent } else { theme.fg }),
        ))),
        Rect::new(vx, area.y, vw, 1),
    );
}

/// Hero card title in the mock's form: `Node throughput · N × MODEL · ROCm V`.
/// Falls back to `Detecting GPU…` while no telemetry has arrived at all yet
/// (see `gpu_telemetry_pending`), or to `Unknown GPU` when telemetry arrived
/// but didn't carry a model name — and drops the count/ROCm segments that
/// aren't known rather than inventing them.
fn node_throughput_title(state: &AppState) -> String {
    if gpu_telemetry_pending(state) {
        return "Node throughput · Detecting GPU…".to_string();
    }
    let info = state
        .latest
        .as_ref()
        .and_then(|s| s.gpu_system_info.as_ref());
    let n = state.latest.as_ref().map_or(0, |s| s.gpus.len());
    let model = info
        .map(|g| g.gpu_model.trim())
        .filter(|m| !m.is_empty())
        .map_or_else(
            || "Unknown GPU".to_string(),
            |m| {
                if n > 1 {
                    format!("{n} × {m}")
                } else {
                    m.to_string()
                }
            },
        );
    let rocm = info
        .and_then(|g| g.rocm_version.as_ref())
        .map_or_else(String::new, |v| format!(" · ROCm {v}"));
    format!("Node throughput · {model}{rocm}")
}

/// A bento card: titled bordered block, returns the inner content rect.
fn card(f: &mut Frame, area: Rect, title: &str, role: BoxRole, theme: &Theme) -> Rect {
    panel::bento(f, area, Some(title), role, false, theme)
}

pub fn draw(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(11),
            Constraint::Length(8),
            Constraint::Min(0),
        ])
        .split(area);

    draw_hero_band(f, rows[0], state, theme);
    draw_tiles(f, rows[1], state, theme);
    draw_activity(f, rows[2], state, theme);
}

/// "Activity · node" block: a node-load mini-spark over a recent-activity feed
/// derived from live state (running services + recent jobs). Honest placeholder
/// when there's nothing to show.
fn draw_activity(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    if area.height < 2 {
        return;
    }
    let inner = card(f, area, "Activity · node", BoxRole::Muted, theme);
    if inner.height == 0 {
        return;
    }
    let load_hist = history(state, snap_util);
    mini_spark(
        f,
        Rect::new(inner.x, inner.y, inner.width, 1),
        "node load ",
        node_load_label(load_hist.is_empty(), state.simulated),
        &load_hist,
        false,
        theme,
    );
    if inner.height < 3 {
        return;
    }
    let feed = Rect::new(inner.x, inner.y + 2, inner.width, inner.height - 2);
    let mut lines: Vec<Line> = Vec::new();
    // Running services first (most relevant "what's live now").
    for inst in format::running_instances(state)
        .into_iter()
        .take(feed.height as usize)
    {
        let port = inst.port.map_or_else(String::new, |p| format!(" on :{p}"));
        if inst.status.is_serving() {
            lines.push(Line::from(vec![
                Span::styled("● ", Style::default().fg(theme.ok)),
                Span::styled(inst.model_name.clone(), Style::default().fg(theme.fg)),
                Span::styled(format!("{port} serving"), Style::default().fg(theme.muted)),
            ]));
        } else {
            lines.push(Line::from(vec![
                Span::styled("◌ ", Style::default().fg(theme.warn)),
                Span::styled(inst.model_name.clone(), Style::default().fg(theme.fg)),
                Span::styled(
                    format!("{port} {}", format::stage_text(inst.status)),
                    Style::default().fg(theme.muted),
                ),
            ]));
        }
    }
    // Then recent jobs (tools run), newest-relevant first. The Home tab's own
    // update-check job is plumbing, not user activity — never show it here.
    for job in state
        .jobs
        .jobs
        .iter()
        .filter(|(id, _)| id.as_str() != crate::app::HOME_UPDATE_CHECK_JOB_ID)
        .map(|(_, job)| job)
        .take(feed.height as usize)
    {
        let glyph = job.status.glyph();
        let color = theme.job_status_color(&job.status);
        lines.push(Line::from(vec![
            Span::styled(format!("{glyph} "), Style::default().fg(color)),
            Span::styled(job.cmd.clone(), Style::default().fg(theme.fg)),
        ]));
    }
    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "no recent activity — serve a model or run an action to populate this",
            Style::default().fg(theme.muted),
        )));
    }
    // Glyph key, appended last: `truncate` below already drops it whenever
    // there's no spare room, so it never displaces real activity on a
    // squeezed card — no separate room check needed. Built from
    // `JobStatus::legend_glyphs()` so the key can't drift from the real
    // glyphs.
    let [done, warn, failed, running, cancelled] = JobStatus::legend_glyphs();
    lines.push(Line::from(Span::styled(
        format!(
            "● live  {done} done  {warn} warn  {failed} failed  {running} running  {cancelled} cancelled"
        ),
        Style::default().fg(theme.muted),
    )));
    lines.truncate(feed.height as usize);
    f.render_widget(Paragraph::new(lines), feed);
}

fn draw_hero_band(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let title = node_throughput_title(state);
    let hero = card(f, area, &title, BoxRole::Secondary, theme);
    if hero.width >= 8 && hero.height >= 1 {
        let hcols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .spacing(2)
            .split(hero);
        draw_hero_left(f, hcols[0], state, theme);
        draw_hero_right(f, hcols[1], state, theme);
    }
}

/// One-row slots for a hero column, top to bottom. Slots past the column's
/// height come back zero-height, so a short terminal drops the bottom rows
/// (the legends first) rather than the whole hero.
fn hero_rows(area: Rect) -> [Rect; 6] {
    std::array::from_fn(|i| {
        let i = u16::try_from(i).unwrap_or(u16::MAX);
        if i < area.height {
            Rect::new(area.x, area.y + i, area.width, 1)
        } else {
            Rect::new(area.x, area.y, area.width, 0)
        }
    })
}

fn draw_hero_left(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let lh = hero_rows(area);
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            "GPU UTILIZATION",
            Style::default().fg(theme.muted),
        ))),
        lh[0],
    );
    let util = state.latest.as_ref().map_or(0.0, snap_util);
    let util_label = if gpu_data_unavailable(state) {
        "—".to_string()
    } else {
        format::pct(util as f32)
    };
    let g = GradientGauge::new(util / 100.0)
        .stops(theme.ok, theme.warn, theme.err)
        .track_bg(theme.surface_2)
        .label(&util_label)
        .label_fg(theme.fg);
    f.render_widget(g, lh[1]);
    let util_hist = history(state, snap_util);
    f.render_widget(
        BrailleSparkline::new(&util_hist)
            .max(100)
            .style(Style::default().fg(theme.accent))
            .gradient(theme.ok, theme.warn, theme.err),
        lh[2],
    );
    // Tokens/watt: summed across running instances when available.
    // Mark held if any contributing instance has a held gen_tps observation
    // (tok/W derives from gen_tps; aggregate inherits held status).
    // `live_tokens_per_watt` leaves out an efficiency derived from a Lemonade
    // last-request rate, for the same reason as the T/S hero.
    let tpw = instance_aggregate(state, Instance::live_tokens_per_watt);
    let any_tpw_held = state.instances.values().any(|i| {
        i.live_tokens_per_watt().is_some_and(f64::is_finite)
            && i.gen_tps_observation
                .as_ref()
                .is_some_and(|m| m.freshness == rocm_dash_core::metrics::ObservationFreshness::Held)
    });
    // The marker and the legend that explains it share fate: the legend row
    // is the first thing a short hero drops, and a bare "*" with nothing on
    // screen to define it is worse than an unannotated prior-window value.
    let legend_fits = lh[5].height > 0;
    let tpw_label = match tpw {
        None => "⎓ tokens / watt —".to_string(),
        Some(v) => {
            let marker = if any_tpw_held && legend_fits {
                crate::ui::format::HELD_MARKER
            } else {
                ""
            };
            format!("⎓ {v:.1} tokens / watt{marker}")
        }
    };
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            tpw_label,
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))),
        lh[4],
    );
    // Show the shared HELD_LEGEND only when the tok/W aggregate is actually
    // held, so an unmeasured aggregate (which prints "tokens / watt —" with no
    // marker) never shows an unexplained legend.
    //
    // `any_tpw_held` already implies `tpw.is_some()`: it requires some instance
    // with a finite `tokens_per_watt`, and `instance_aggregate` folds exactly
    // those into `Some` over the same `state.instances` set. The extra
    // `tpw.is_some() &&` term was unreachable-false, so it is gone rather than
    // left to read as a real second condition.
    if any_tpw_held {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format::HELD_LEGEND,
                Style::default().fg(theme.muted),
            ))),
            lh[5],
        );
    }
}

fn draw_hero_right(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let rh = hero_rows(area);
    // In demo/replay this is not a live feed — say so rather than "LIVE".
    let (feed_label, feed_color) = if state.simulated {
        ("SIMULATED · last 60s", theme.warn)
    } else {
        ("LIVE · last 60s", theme.muted)
    };
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            feed_label,
            Style::default().fg(feed_color),
        ))),
        rh[0],
    );
    let latest = state.latest.as_ref();
    let unavailable = gpu_data_unavailable(state);
    let vram = latest.map_or(0.0, vram_used_pct);
    let vram_total: u64 = latest.map_or(0, |s| s.gpus.iter().map(|g| g.vram_total_mb).sum());
    let temp = latest.map_or(0.0, |s| {
        s.gpus
            .iter()
            .map(|g| f64::from(g.temperature_c))
            .fold(0.0, f64::max)
    });
    let power = latest.map_or(0.0, |s| rocm_dash_core::efficiency::node_power_w(&s.gpus));
    // While there's no GPU telemetry at all, show "—" rather than 0%/0°C/0W
    // — those look like real (broken) readings rather than a loading/unknown
    // state. The same applies per-metric once data has arrived but a given
    // metric reads exactly zero: a multi-adapter Windows host can't
    // correlate VRAM totals per-device (`vram_total_mb == 0`, see
    // `vram_used_pct`), and temp/power read 0.0 with no ADLX reading — a
    // real GPU is never actually at 0°C/0W, so an exact zero there means
    // "not measured", not "measured as zero".
    let vram_label = if unavailable || vram_total == 0 {
        "—".to_string()
    } else {
        format::pct(vram as f32)
    };
    let temp_label = if unavailable || temp == 0.0 {
        "—".to_string()
    } else {
        format::celsius(temp as f32)
    };
    let power_label = if unavailable || power == 0.0 {
        "—".to_string()
    } else {
        format::watts(power)
    };
    mini_spark(
        f,
        rh[1],
        "VRAM ",
        &vram_label,
        &history(state, vram_used_pct),
        false,
        theme,
    );
    mini_spark(
        f,
        rh[2],
        "TEMP ",
        &temp_label,
        &history(state, |s| {
            s.gpus
                .iter()
                .map(|g| f64::from(g.temperature_c))
                .fold(0.0, f64::max)
        }),
        false,
        theme,
    );
    mini_spark(
        f,
        rh[3],
        "POWER",
        &power_label,
        &power_trace(state),
        false,
        theme,
    );
    // The same aggregate, and the same notion of "held", as the Observe heroes:
    // a held instance at zero tok/s must not mark a figure that comes from fresh
    // ones.
    let throughput = rocm_dash_core::efficiency::node_throughput(state.instances.values());
    let tps = throughput.map(|t| t.tokens_per_sec);
    let any_tps_held = throughput.is_some_and(|t| t.held());
    // The held marker is suppressed with the legend row that explains it, as
    // in `draw_hero_left`.
    let legend_fits = rh[5].height > 0;
    let tps_str = match tps {
        None => "—".to_string(),
        Some(v) if any_tps_held && legend_fits => {
            format!("{:.0}{}", v, crate::ui::format::HELD_MARKER)
        }
        Some(v) => format!("{v:.0}"),
    };
    mini_spark(f, rh[4], "T/S  ", &tps_str, &[], true, theme);
    // Show the shared HELD_LEGEND only when the tok/s aggregate is actually
    // held — keeps the hero quiet when data is fully fresh.
    if any_tps_held {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format::HELD_LEGEND,
                Style::default().fg(theme.muted),
            ))),
            rh[5],
        );
    }
}

fn draw_tiles(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    let mid = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(40),
            Constraint::Percentage(30),
            Constraint::Percentage(30),
        ])
        .split(area);

    // Starting services count too: until the readiness probe passes they are
    // the only sign the serve command did something.
    let live = format::running_instances(state);
    let running = card(
        f,
        mid[0],
        &format!("Running · {}", live.len()),
        BoxRole::Success,
        theme,
    );
    if running.height > 0 {
        let lines = if live.is_empty() {
            let mut lines = vec![Line::from(Span::styled(
                "Nothing running",
                Style::default().fg(theme.muted),
            ))];
            if running.height > 1 {
                lines.push(Line::from(Span::styled(
                    "Press 3 → Serving to launch a model",
                    Style::default().fg(theme.muted),
                )));
            }
            lines
        } else {
            live.iter()
                .take(running.height as usize)
                .map(|i| {
                    if i.status.is_serving() {
                        Line::from(vec![
                            Span::styled("● ", Style::default().fg(theme.ok)),
                            Span::styled(
                                i.model_name.clone(),
                                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                            ),
                        ])
                    } else {
                        Line::from(vec![
                            Span::styled("◌ ", Style::default().fg(theme.warn)),
                            // Stage first so a long model id cannot push it off
                            // a narrow tile.
                            Span::styled(
                                format!("{} ", format::stage_text(i.status)),
                                Style::default().fg(theme.muted),
                            ),
                            Span::styled(
                                i.model_name.clone(),
                                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                            ),
                        ])
                    }
                })
                .collect()
        };
        f.render_widget(Paragraph::new(lines), running);
    }

    // Health tile — derive from snapshot/system-info presence + conn state.
    let health = card(f, mid[1], "Health", BoxRole::Secondary, theme);
    if health.height > 0 {
        let info = state
            .latest
            .as_ref()
            .and_then(|s| s.gpu_system_info.as_ref());
        let rocm = info
            .and_then(|i| i.rocm_version.clone())
            .map_or_else(|| "ROCm —".to_string(), |v| format!("ROCm {v}"));
        let gpu_ok = state.latest.as_ref().is_some_and(|s| !s.gpus.is_empty());
        let mark = |ok: bool| {
            if ok {
                Span::styled("✓ ", Style::default().fg(theme.ok))
            } else {
                Span::styled("· ", Style::default().fg(theme.muted))
            }
        };
        f.render_widget(
            Paragraph::new(vec![
                Line::from(vec![
                    mark(gpu_ok),
                    Span::styled("GPU", Style::default().fg(theme.fg)),
                ]),
                Line::from(vec![
                    mark(info.is_some()),
                    Span::styled("Driver", Style::default().fg(theme.fg)),
                ]),
                Line::from(vec![
                    mark(info.and_then(|i| i.rocm_version.as_ref()).is_some()),
                    Span::styled(rocm, Style::default().fg(theme.fg)),
                ]),
            ]),
            health,
        );
    }

    // Updates tile — backed by the periodic `home-update-check` job
    // (`refresh_update_status`, driven off the tick loop). `state.simulated`
    // sessions never spawn that job, so they always render `Unknown` — same
    // as before the check existed, keeping "SIMULATED DATA never looks live".
    let updates = card(f, mid[2], "Updates", BoxRole::Muted, theme);
    if updates.height > 0 {
        let hint = Line::from(Span::styled(
            "Press 2 → ROCm → Check for updates",
            Style::default().fg(theme.muted),
        ));
        let mut lines = if state.update_status_pending {
            vec![Line::from(Span::styled(
                "Checking…",
                Style::default().fg(theme.muted),
            ))]
        } else {
            match &state.update_status {
                UpdateStatus::Unknown => {
                    vec![Line::from(Span::styled(
                        "unknown",
                        Style::default().fg(theme.muted),
                    ))]
                }
                UpdateStatus::UpToDate => vec![Line::from(Span::styled(
                    "Up to date",
                    Style::default().fg(theme.fg),
                ))],
                UpdateStatus::UpdateAvailable { latest_version } => vec![
                    Line::from(Span::styled(
                        "Update available",
                        Style::default().fg(theme.warn).add_modifier(Modifier::BOLD),
                    )),
                    Line::from(Span::styled(
                        latest_version.clone(),
                        Style::default().fg(theme.warn),
                    )),
                ],
                UpdateStatus::NoManagedRuntimes => vec![Line::from(Span::styled(
                    "no managed runtimes",
                    Style::default().fg(theme.muted),
                ))],
                UpdateStatus::Error => vec![Line::from(Span::styled(
                    "check failed",
                    Style::default().fg(theme.muted),
                ))],
            }
        };
        // No fabricated status, but never leave the tile a dead end — point at
        // the one place that actually runs a real check on demand.
        let wants_hint = !state.update_status_pending
            && matches!(
                state.update_status,
                UpdateStatus::Unknown | UpdateStatus::Error
            );
        if wants_hint && updates.height > 1 {
            lines.push(hint);
        }
        f.render_widget(Paragraph::new(lines), updates);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{ActiveTab, ConnState};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use rocm_dash_core::metrics::{
        GpuMetrics, GpuSystemInfo, Instance, InstanceStatus, ObservationFreshness,
        ObservationMetadata, Snapshot, SystemMetrics,
    };
    use rocm_dash_core::state::{JobState, JobStatus};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn node_load_label_never_marks_simulated_live() {
        assert_eq!(node_load_label(true, false), "—");
        assert_eq!(node_load_label(true, true), "—");
        assert_eq!(node_load_label(false, false), "live");
        assert_eq!(node_load_label(false, true), "sim");
    }

    fn render(state: &AppState, cols: u16, rows: u16) -> String {
        let backend = TestBackend::new(cols, rows);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, f.area(), state, &state.theme))
            .unwrap();
        term.backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    fn state_with_gpu() -> AppState {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        s.latest = Some(Snapshot {
            host: SystemMetrics::default(),
            gpus: vec![GpuMetrics {
                device_id: "GPU0".into(),
                vram_used_mb: 80_000,
                vram_total_mb: 192_000,
                gpu_utilization_pct: 62.0,
                temperature_c: 51.0,
                power_w: 420.0,
                power_limit_w: None,
                clock_mhz: Some(2100.0),
            }],
            gpu_system_info: Some(GpuSystemInfo {
                gpu_model: "Instinct MI355X".into(),
                rocm_version: Some("6.2".into()),
                ..Default::default()
            }),
            ..Default::default()
        });
        s
    }

    #[test]
    fn home_renders_hero_and_tiles() {
        let out = render(&state_with_gpu(), 160, 30);
        assert!(
            out.contains("GPU UTILIZATION"),
            "hero label missing: {out:?}"
        );
        assert!(out.contains("Running"), "running tile missing");
        assert!(out.contains("Health"), "health tile missing");
        assert!(out.contains("Updates"), "updates tile missing");
        assert!(out.contains("Instinct MI355X"), "gpu model missing");
        // Hero title is the node-throughput line (mock parity), not bare model.
        assert!(
            out.contains("Node throughput"),
            "node-throughput title missing: {out:?}"
        );
        // Activity block present.
        assert!(out.contains("Activity"), "activity block missing");
    }

    #[test]
    fn node_throughput_title_formats_and_falls_back() {
        // Multi-GPU + ROCm → "Node throughput · N × MODEL · ROCm V".
        let s = state_with_gpu();
        let t = node_throughput_title(&s);
        assert!(t.starts_with("Node throughput · "), "prefix: {t}");
        assert!(t.contains("Instinct MI355X"), "model: {t}");
        assert!(t.contains("ROCm 6.2"), "rocm version: {t}");
        // No telemetry at all yet → "detecting", not a bogus "Unknown GPU".
        let empty = AppState::new("t".into(), "default-dark".into());
        let t2 = node_throughput_title(&empty);
        assert_eq!(t2, "Node throughput · Detecting GPU…");
    }

    #[test]
    fn node_throughput_title_unknown_gpu_only_when_telemetry_present_but_unnamed() {
        // Telemetry arrived (a GPU is present) but carried no model name —
        // distinct from "nothing has arrived yet" and must still read
        // "Unknown GPU", not the pending/detecting placeholder.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.latest = Some(Snapshot {
            host: SystemMetrics::default(),
            gpus: vec![GpuMetrics {
                device_id: "GPU0".into(),
                vram_used_mb: 0,
                vram_total_mb: 0,
                gpu_utilization_pct: 0.0,
                temperature_c: 0.0,
                power_w: 0.0,
                power_limit_w: None,
                clock_mhz: None,
            }],
            gpu_system_info: None,
            ..Default::default()
        });
        assert_eq!(node_throughput_title(&s), "Node throughput · Unknown GPU");
    }

    #[test]
    fn gpu_telemetry_pending_only_tracks_whether_anything_arrived() {
        // Nothing has arrived yet → pending (drives the hero title).
        let empty = AppState::new("t".into(), "default-dark".into());
        assert!(gpu_telemetry_pending(&empty));
        // A snapshot with no GPUs at all is a known state, not "still
        // loading" — the title falls back to "Unknown GPU", not "Detecting".
        let mut no_gpus = AppState::new("t".into(), "default-dark".into());
        no_gpus.latest = Some(Snapshot::default());
        assert!(!gpu_telemetry_pending(&no_gpus));
        assert!(!gpu_telemetry_pending(&state_with_gpu()));
    }

    #[test]
    fn gpu_data_unavailable_distinguishes_no_data_from_legitimate_zero() {
        // Nothing has arrived yet → unavailable.
        let empty = AppState::new("t".into(), "default-dark".into());
        assert!(gpu_data_unavailable(&empty));
        // A snapshot with no GPUs at all → still unavailable (no number to show).
        let mut no_gpus = AppState::new("t".into(), "default-dark".into());
        no_gpus.latest = Some(Snapshot::default());
        assert!(gpu_data_unavailable(&no_gpus));
        // A real GPU present (even with legitimately-zero fields) → available.
        assert!(!gpu_data_unavailable(&state_with_gpu()));
    }

    #[test]
    fn hero_shows_dash_placeholders_not_fake_zeros_when_metrics_are_unmeasured() {
        // A real GPU is present (so the title isn't "Detecting GPU…"), but
        // vram_total/temp/power all read exactly zero — e.g. a Windows
        // multi-adapter host that can't correlate per-device VRAM totals,
        // or no ADLX reading for temp/power. Each must show "—", not a
        // fake-looking "0%"/"0°C"/"0W".
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        s.latest = Some(Snapshot {
            host: SystemMetrics::default(),
            gpus: vec![GpuMetrics {
                device_id: "GPU0".into(),
                vram_used_mb: 0,
                vram_total_mb: 0,
                gpu_utilization_pct: 12.0,
                temperature_c: 0.0,
                power_w: 0.0,
                power_limit_w: None,
                clock_mhz: None,
            }],
            gpu_system_info: Some(GpuSystemInfo {
                gpu_model: "Some GPU".into(),
                ..Default::default()
            }),
            ..Default::default()
        });
        let out = render(&s, 160, 30);
        // The buffer is row-major with no row separators, so bound each
        // check to the segment between consecutive labels — otherwise an
        // unrelated "0%"-shaped substring earlier in the row (e.g. the
        // "12.0%" utilization gauge) would false-positive the negative
        // assertions below.
        let vram_segment = out
            .split("VRAM")
            .nth(1)
            .and_then(|s| s.split("TEMP").next());
        let temp_segment = out
            .split("TEMP")
            .nth(1)
            .and_then(|s| s.split("POWER").next());
        let power_segment = out
            .split("POWER")
            .nth(1)
            .and_then(|s| s.split("T/S").next());
        let vram_segment = vram_segment.unwrap_or_else(|| panic!("vram row missing: {out:?}"));
        let temp_segment = temp_segment.unwrap_or_else(|| panic!("temp row missing: {out:?}"));
        let power_segment = power_segment.unwrap_or_else(|| panic!("power row missing: {out:?}"));
        assert!(
            vram_segment.contains('—'),
            "vram should read —: {vram_segment:?}"
        );
        assert!(
            !vram_segment.contains('%'),
            "vram should not show a fake 0%: {vram_segment:?}"
        );
        assert!(
            temp_segment.contains('—'),
            "temp should read —: {temp_segment:?}"
        );
        assert!(
            !temp_segment.contains('°'),
            "temp should not show a fake 0°C: {temp_segment:?}"
        );
        assert!(
            power_segment.contains('—'),
            "power should read —: {power_segment:?}"
        );
        assert!(
            !power_segment.contains('W'),
            "power should not show a fake 0W: {power_segment:?}"
        );
    }

    #[test]
    fn gpu_utilization_gauge_shows_dash_not_a_fake_zero_percent_when_no_gpus_are_reported() {
        // A snapshot arrived but carries no GPUs at all (`gpu_data_unavailable`
        // true) — the gauge label must read "—", not a fake "0.0%"
        // (draw_hero_left's `gpu_data_unavailable` branch).
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        s.latest = Some(Snapshot::default());
        let out = render(&s, 160, 30);
        let segment = out
            .split("GPU UTILIZATION")
            .nth(1)
            .and_then(|s| s.split("tokens / watt").next())
            .unwrap_or_else(|| panic!("gpu utilization row missing: {out:?}"));
        assert!(
            segment.contains('—'),
            "gpu utilization should read —, not a fake 0.0%: {segment:?}"
        );
        assert!(
            !segment.contains("0.0%"),
            "gpu utilization should not show a fake 0.0%: {segment:?}"
        );
    }

    #[test]
    fn gpu_telemetry_pending_while_connected_but_no_snapshot_yet() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.conn = ConnState::Connected {
            host: "x".into(),
            version: "1".into(),
        };
        assert!(gpu_telemetry_pending(&s));
        assert_eq!(
            node_throughput_title(&s),
            "Node throughput · Detecting GPU…"
        );
    }

    #[test]
    fn gpu_telemetry_not_pending_when_disconnected_before_any_snapshot() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.conn = ConnState::Disconnected {
            reason: "connection refused".into(),
        };
        assert!(!gpu_telemetry_pending(&s));
        assert_eq!(node_throughput_title(&s), "Node throughput · Unknown GPU");
    }

    #[test]
    fn gpu_telemetry_pending_does_not_resume_after_a_disconnect_or_replay_end() {
        // Once connected, losing the connection (end of `--replay`, a daemon
        // drop, ClientMsg::Disconnected) wipes `latest` but must not look
        // like detection restarted — the title should stay on "Unknown GPU",
        // never flip back to "Detecting GPU…".
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.conn = ConnState::Connected {
            host: "x".into(),
            version: "1".into(),
        };
        s.latest = Some(Snapshot::default());
        s.conn = ConnState::Disconnected {
            reason: "end of recording".into(),
        };
        s.push_host_gpu_snapshot(Snapshot::default());
        s.latest = None;
        assert!(!gpu_telemetry_pending(&s));
        s.conn = ConnState::Connecting;
        assert!(!gpu_telemetry_pending(&s), "reconnect must not revert");
        assert_eq!(node_throughput_title(&s), "Node throughput · Unknown GPU");
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn vram_used_pct_is_zero_not_garbage_when_total_is_unknown() {
        // vram_total_mb == 0 is a legitimate state (e.g. the Windows
        // collector can't correlate a multi-adapter host to specific VRAM
        // sizes) — must read as 0.0, not `used / 1 * 100` (would be 80800.0).
        let snap = Snapshot {
            host: SystemMetrics::default(),
            gpus: vec![GpuMetrics {
                device_id: "GPU0".into(),
                vram_used_mb: 808,
                vram_total_mb: 0,
                gpu_utilization_pct: 0.5,
                temperature_c: 0.0,
                power_w: 0.0,
                power_limit_w: None,
                clock_mhz: None,
            }],
            ..Default::default()
        };
        assert_eq!(vram_used_pct(&snap), 0.0);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn vram_used_pct_ignores_gpus_with_unknown_total() {
        let gpu = |used, total| GpuMetrics {
            device_id: "GPU".into(),
            vram_used_mb: used,
            vram_total_mb: total,
            gpu_utilization_pct: 0.0,
            temperature_c: 0.0,
            power_w: 0.0,
            power_limit_w: None,
            clock_mhz: None,
        };
        let snap = Snapshot {
            host: SystemMetrics::default(),
            gpus: vec![gpu(96000, 192_000), gpu(8000, 0)],
            ..Default::default()
        };
        assert_eq!(vram_used_pct(&snap), 50.0);
    }

    #[test]
    fn home_renders_placeholder_when_empty() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        let out = render(&s, 160, 30);
        assert!(out.contains("Nothing running"), "empty running tile");
    }

    #[test]
    fn running_tile_counts_and_lists_starting_service_with_stage() {
        use rocm_dash_core::metrics::StartupPhase;
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        s.instances.insert(
            "a".into(),
            Instance {
                container_id: "a".into(),
                model_name: "Loading-Model".into(),
                status: InstanceStatus::Starting {
                    phase: Some(StartupPhase::Loading),
                },
                ..Default::default()
            },
        );
        s.instances.insert(
            "b".into(),
            Instance {
                container_id: "b".into(),
                model_name: "Dead-Model".into(),
                status: InstanceStatus::Stopped,
                ..Default::default()
            },
        );
        let out = render(&s, 160, 30);
        assert!(out.contains("Running · 1"), "{out:?}");
        assert!(out.contains("Loading-Model"), "{out:?}");
        assert!(out.contains("loading"), "{out:?}");
        assert!(!out.contains("Nothing running"), "{out:?}");
        assert!(!out.contains("Dead-Model"), "{out:?}");
    }

    #[test]
    fn running_tile_starting_without_phase_says_starting() {
        use rocm_dash_core::metrics::Instance;
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        s.instances.insert(
            "a".into(),
            Instance {
                container_id: "a".into(),
                model_name: "Docker-Model".into(),
                status: InstanceStatus::Starting { phase: None },
                ..Default::default()
            },
        );
        let out = render(&s, 160, 30);
        assert!(out.contains("Running · 1"), "{out:?}");
        assert!(out.contains("starting"), "{out:?}");
        assert!(out.contains("Docker-Model"), "{out:?}");
    }

    #[test]
    fn running_tile_starting_in_warmup_says_warmup() {
        use rocm_dash_core::metrics::{Instance, StartupPhase};
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        s.instances.insert(
            "a".into(),
            Instance {
                container_id: "a".into(),
                model_name: "Warm-Model".into(),
                status: InstanceStatus::Starting {
                    phase: Some(StartupPhase::Warmup),
                },
                ..Default::default()
            },
        );
        let out = render(&s, 160, 30);
        assert!(out.contains("warmup"), "{out:?}");
    }

    #[test]
    fn running_tile_lists_serving_before_starting() {
        use rocm_dash_core::metrics::Instance;
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        // Names chosen so alphabetical order would put the starting one first.
        for (id, name, status) in [
            ("a", "A-Starting", InstanceStatus::Starting { phase: None }),
            ("b", "Z-Serving", InstanceStatus::Ready),
        ] {
            s.instances.insert(
                id.into(),
                Instance {
                    container_id: id.into(),
                    model_name: name.into(),
                    status,
                    ..Default::default()
                },
            );
        }
        let out = render(&s, 160, 30);
        assert!(out.contains("Running · 2"), "{out:?}");
        let serving = out.find("Z-Serving").expect("serving row");
        let starting = out.find("A-Starting").expect("starting row");
        assert!(serving < starting, "serving must precede starting: {out:?}");
    }

    #[test]
    fn activity_feed_lists_starting_service_with_stage() {
        use rocm_dash_core::metrics::{Instance, StartupPhase};
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        s.instances.insert(
            "a".into(),
            Instance {
                container_id: "a".into(),
                model_name: "Feed-Model".into(),
                port: Some(8123),
                status: InstanceStatus::Starting {
                    phase: Some(StartupPhase::Loading),
                },
                ..Default::default()
            },
        );
        let out = render(&s, 160, 40);
        assert!(
            out.contains("on :8123 loading"),
            "feed row missing stage: {out:?}"
        );
        assert!(!out.contains("no recent activity"), "{out:?}");
    }

    #[test]
    fn home_does_not_panic_when_squeezed() {
        let s = state_with_gpu();
        for h in [1u16, 2, 3, 5, 8, 11] {
            let _ = render(&s, 80, h);
        }
    }

    #[test]
    fn hero_drops_only_its_lowest_rows_in_a_short_terminal() {
        // A ~22-row terminal leaves the Home tab fewer rows than the six the
        // hero's columns ask for. The readings must still draw, and they must
        // go bottom-first: at every height the visible rows form a prefix of
        // this list, so one is missing only when all below it are too. That is
        // the promise docs/manual-testing.md 4c makes, pinned without naming
        // the height each row happens to appear at (POWER at 13, T/S at 15 —
        // thresholds that would otherwise drift silently).
        let s = state_with_gpu();
        let top_down = ["VRAM", "TEMP", "POWER", "T/S"];
        for h in 8u16..=24 {
            let out = render(&s, 160, h);
            assert!(
                out.contains("GPU UTILIZATION"),
                "the hero must never render as an empty card, at height {h}:\n{out}"
            );
            let present: Vec<bool> = top_down.iter().map(|l| out.contains(l)).collect();
            let kept = present.iter().take_while(|p| **p).count();
            assert!(
                present[kept..].iter().all(|p| !*p),
                "the hero dropped {} but kept a row below it, at height {h}:\n{out}",
                top_down[kept]
            );
        }
        // Without this the prefix check above would pass on a hero that
        // renders none of these rows at any height.
        let roomy = render(&s, 160, 24);
        for label in top_down {
            assert!(
                roomy.contains(label),
                "{label} missing from a hero with room for it:\n{roomy}"
            );
        }
    }

    fn instance_with_obs(gen_tps: f64, obs: Option<ObservationMetadata>) -> Instance {
        Instance {
            container_id: "m".into(),
            container_name: "m".into(),
            status: InstanceStatus::Running,
            model_name: "m".into(),
            gpu_ids: vec!["0".into()],
            gen_tps: Some(gen_tps),
            tokens_per_watt: Some(gen_tps / 300.0),
            gen_tps_observation: obs,
            ..Default::default()
        }
    }

    fn held_obs() -> ObservationMetadata {
        ObservationMetadata {
            observed_at: "2023-11-15T12:00:00Z".parse().unwrap(),
            freshness: ObservationFreshness::Held,
        }
    }

    fn fresh_obs() -> ObservationMetadata {
        ObservationMetadata {
            observed_at: "2023-11-15T12:00:00Z".parse().unwrap(),
            freshness: ObservationFreshness::Fresh,
        }
    }

    fn state_with_instance(inst: Instance) -> AppState {
        let mut s = state_with_gpu();
        s.instances.insert(inst.container_id.clone(), inst);
        s
    }

    /// The hero's T/S value, i.e. the text after the "T/S" label up to the
    /// panel border on that row.
    fn hero_tps_value(out: &str) -> &str {
        out.split("T/S")
            .nth(1)
            .and_then(|s| s.split('│').next())
            .unwrap_or_else(|| panic!("T/S row missing: {out:?}"))
            .trim()
    }

    #[test]
    fn hero_tps_shows_dash_not_negative_zero_when_nothing_reports_throughput() {
        // A GPU is reported but no instance is serving: the Windows in-process
        // collectors never send instances, and a Linux host with nothing
        // running is in the same state.
        let out = render(&state_with_gpu(), 160, 30);
        assert_eq!(hero_tps_value(&out), "—", "got:\n{out}");
    }

    #[test]
    fn hero_tps_shows_zero_when_an_instance_reports_zero_throughput() {
        let out = render(
            &state_with_instance(instance_with_obs(0.0, Some(fresh_obs()))),
            160,
            30,
        );
        assert_eq!(hero_tps_value(&out), "0", "got:\n{out}");
    }

    #[test]
    fn home_held_legend_visible_when_tpw_and_tps_held() {
        let out = render(
            &state_with_instance(instance_with_obs(300.0, Some(held_obs()))),
            160,
            30,
        );
        // Assert the specific rendered cells, not just `HELD_MARKER`'s bare
        // `"*"` — `HELD_LEGEND` itself contains `"*"`, so a bare-marker check
        // would pass even if the aggregates stopped being marked.
        assert!(
            out.contains(&format!("{:.0}{}", 300.0, format::HELD_MARKER)),
            "held tok/s aggregate must show the held marker; got:\n{out}"
        );
        assert!(
            out.contains(&format!("{:.1} tokens / watt{}", 1.0, format::HELD_MARKER)),
            "held tok/W aggregate must show the held marker; got:\n{out}"
        );
        assert!(
            out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must appear when instance data is held; got:\n{out}"
        );
    }

    /// The text of the screen row holding `needle`, for a `cols`-wide render.
    fn row_with(out: &str, cols: usize, needle: &str) -> String {
        let at = out
            .find(needle)
            .unwrap_or_else(|| panic!("{needle:?} not rendered:\n{out}"));
        let chars: Vec<char> = out.chars().collect();
        let row = out[..at].chars().count() / cols;
        chars[row * cols..(row + 1) * cols].iter().collect()
    }

    /// An idle Lemonade server keeps its last request's rate. The same numbers on
    /// a live instance fill the T/S and tokens/watt heroes; as a last-request rate
    /// they must not, and held metadata on it adds no marker or legend.
    #[test]
    fn home_heroes_leave_out_a_last_request_rate() {
        let live = render(
            &state_with_instance(instance_with_obs(300.0, Some(fresh_obs()))),
            160,
            30,
        );
        assert!(row_with(&live, 160, "T/S").contains("300"), "{live}");
        assert!(live.contains("1.0 tokens / watt"), "{live}");

        for obs in [fresh_obs(), held_obs()] {
            let mut inst = instance_with_obs(300.0, Some(obs));
            inst.gen_tps_last_request = true;
            let out = render(&state_with_instance(inst), 160, 30);
            let tps_row = row_with(&out, 160, "T/S");
            assert!(!tps_row.contains("300"), "{tps_row}");
            assert!(out.contains("tokens / watt —"), "{out}");
            assert!(!out.contains("1.0 tokens / watt"), "{out}");
            assert!(!out.contains(format::HELD_LEGEND), "{out}");
        }
    }

    /// Beside a live instance the totals are non-zero, so whether they are marked
    /// held is decided by the held check alone: a held last-request rate is left
    /// out of the totals and must not mark them held either.
    #[test]
    fn a_held_last_request_rate_does_not_mark_live_totals_held() {
        let mut s = state_with_instance(instance_with_obs(300.0, Some(fresh_obs())));
        let mut last = instance_with_obs(150.0, Some(held_obs()));
        last.container_id = "last".into();
        last.gen_tps_last_request = true;
        s.instances.insert(last.container_id.clone(), last);
        let out = render(&s, 160, 30);
        let tps_row = row_with(&out, 160, "T/S");
        assert!(tps_row.contains("300"), "{tps_row}");
        assert!(!tps_row.contains(format::HELD_MARKER), "{tps_row}");
        assert!(out.contains("1.0 tokens / watt"), "{out}");
        assert!(
            !out.contains(&format!("tokens / watt{}", format::HELD_MARKER)),
            "{out}"
        );
        assert!(!out.contains(format::HELD_LEGEND), "{out}");
    }

    #[test]
    fn hero_never_shows_a_held_marker_without_its_legend() {
        // Squeezing the hero drops the legend row before the value rows, so
        // every height has to be checked, not just the roomy one.
        let s = state_with_instance(instance_with_obs(300.0, Some(held_obs())));
        let marked_tps = format!("{:.0}{}", 300.0, format::HELD_MARKER);
        let marked_tpw = format!("{:.1} tokens / watt{}", 1.0, format::HELD_MARKER);
        let mut saw_unmarked_value = false;
        for h in 8u16..=30 {
            let out = render(&s, 160, h);
            if out.contains(&marked_tps) || out.contains(&marked_tpw) {
                assert!(
                    out.contains(format::HELD_LEGEND),
                    "held marker with no legend to explain it at height {h}:\n{out}"
                );
            }
            // The reading itself must survive the legend being dropped.
            if out.contains("T/S") && !out.contains(format::HELD_LEGEND) {
                assert!(
                    out.contains("300"),
                    "the T/S reading must stay once the marker is dropped, at height {h}:\n{out}"
                );
                saw_unmarked_value = true;
            }
        }
        assert!(
            saw_unmarked_value,
            "no height rendered T/S without the legend — the squeeze this guards never happened"
        );
    }

    #[test]
    fn home_power_label_skips_a_faulty_sensor_like_the_trace_beside_it() {
        // One GPU at 420 W and one reporting infinity: the label must show the
        // usable 420 W, not `inf W`, and agree with the sparkline's filtered sum.
        let mut state = state_with_gpu();
        if let Some(snap) = state.latest.as_mut() {
            let mut bad = snap.gpus[0].clone();
            bad.device_id = "gpu-1".into();
            bad.power_w = f32::INFINITY;
            snap.gpus.push(bad);
        }
        // ...and the trace beside it, drawn from the same snapshot, skips the
        // sensor too: 420 W / 10 = 42, where a raw sum would clamp to 100.
        if let Some(snap) = state.latest.clone() {
            state.history.push_back(snap);
        }
        assert_eq!(
            power_trace(&state),
            vec![42],
            "the trace must skip it as well"
        );
        let out = render(&state, 160, 30);
        assert!(out.contains("420.0 W"), "usable power missing:\n{out}");
        assert!(
            !out.contains("inf W") && !out.contains("NaN W"),
            "a faulty sensor reached the label:\n{out}"
        );
    }

    #[test]
    fn home_throughput_is_not_marked_held_by_a_held_instance_at_zero_tok_s() {
        // The same rule as the Observe heroes: an instance at zero tok/s adds
        // nothing to the throughput, so its freshness must not mark it.
        let mut state = state_with_instance(instance_with_obs(300.0, Some(fresh_obs())));
        let mut idle = instance_with_obs(0.0, Some(held_obs()));
        idle.container_id = "idle".into();
        idle.container_name = "idle".into();
        state.instances.insert(idle.container_id.clone(), idle);
        let out = render(&state, 160, 30);
        assert_eq!(hero_tps_value(&out), "300", "got:\n{out}");
        // ...while a held instance that does contribute still marks it.
        let mut state = state_with_instance(instance_with_obs(300.0, Some(fresh_obs())));
        let mut slow = instance_with_obs(5.0, Some(held_obs()));
        slow.container_id = "slow".into();
        slow.container_name = "slow".into();
        state.instances.insert(slow.container_id.clone(), slow);
        let out = render(&state, 160, 30);
        assert_eq!(
            hero_tps_value(&out),
            format!("305{}", format::HELD_MARKER),
            "got:\n{out}"
        );
    }

    #[test]
    fn home_held_legend_absent_when_all_fresh() {
        let out = render(
            &state_with_instance(instance_with_obs(300.0, Some(fresh_obs()))),
            160,
            30,
        );
        assert!(
            !out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must not appear when all fresh; got:\n{out}"
        );
    }

    #[test]
    fn home_held_legend_absent_for_legacy_none_metadata() {
        let out = render(
            &state_with_instance(instance_with_obs(300.0, None)),
            160,
            30,
        );
        assert!(
            !out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must not appear for legacy None metadata; got:\n{out}"
        );
    }

    /// An instance whose only reading is `tokens_per_watt`, held.
    fn tpw_only_instance(tokens_per_watt: Option<f64>) -> Instance {
        Instance {
            container_id: "m".into(),
            container_name: "m".into(),
            status: InstanceStatus::Running,
            model_name: "m".into(),
            gpu_ids: vec!["0".into()],
            gen_tps: None,
            tokens_per_watt,
            gen_tps_observation: Some(held_obs()),
            ..Default::default()
        }
    }

    #[test]
    fn home_tpw_shows_a_measured_zero_rather_than_a_dash() {
        // An instance that reports 0.0 tok/W measured it; only "no instance
        // reported one at all" is unmeasured. Mirrors the tok/s side, which
        // renders a reported 0 as "0" and reserves "—" for nothing reporting.
        let out = render(&state_with_instance(tpw_only_instance(Some(0.0))), 160, 30);
        assert!(
            out.contains(&format!("0.0 tokens / watt{}", format::HELD_MARKER)),
            "a measured zero tok/W must render as 0.0, not —; got:\n{out}"
        );
        assert!(
            out.contains(format::HELD_LEGEND),
            "the marked zero aggregate must still be explained; got:\n{out}"
        );
    }

    #[test]
    fn home_tpw_legend_absent_when_no_instance_reports_a_finite_value() {
        // The invariant the aggregate change must not break: held metadata
        // alone, with nothing finite to mark, must not conjure a legend.
        for tpw in [None, Some(f64::NAN), Some(f64::INFINITY)] {
            let out = render(&state_with_instance(tpw_only_instance(tpw)), 160, 30);
            assert!(
                out.contains("tokens / watt —"),
                "unmeasured tok/W must read —; got for {tpw:?}:\n{out}"
            );
            assert!(
                !out.contains(format::HELD_LEGEND),
                "HELD_LEGEND must not appear with nothing marked; got for {tpw:?}:\n{out}"
            );
        }
    }

    #[test]
    fn home_tps_aggregate_ignores_nonfinite_instance() {
        // A NaN `gen_tps` on one instance must not poison the summed hero
        // value for every other (finite) instance, nor suppress the held
        // marker/legend a genuinely held finite instance still earns.
        let mut s = state_with_gpu();
        let held = Instance {
            container_id: "held".into(),
            container_name: "held".into(),
            status: InstanceStatus::Running,
            model_name: "held".into(),
            gpu_ids: vec!["0".into()],
            gen_tps: Some(150.0),
            tokens_per_watt: None,
            gen_tps_observation: Some(held_obs()),
            ..Default::default()
        };
        let broken = Instance {
            container_id: "broken".into(),
            container_name: "broken".into(),
            status: InstanceStatus::Running,
            model_name: "broken".into(),
            gpu_ids: vec!["0".into()],
            gen_tps: Some(f64::NAN),
            tokens_per_watt: None,
            gen_tps_observation: Some(fresh_obs()),
            ..Default::default()
        };
        s.instances.insert(held.container_id.clone(), held);
        s.instances.insert(broken.container_id.clone(), broken);
        let out = render(&s, 160, 30);
        assert!(
            !out.contains("NaN"),
            "a non-finite instance must not poison the tok/s aggregate; got:\n{out}"
        );
        // Assert the specific rendered cell, not just `HELD_MARKER`'s bare
        // `"*"` — `HELD_LEGEND` itself contains `"*"`, so a bare-marker check
        // would pass even if the aggregate stopped being marked.
        assert!(
            out.contains(&format!("{:.0}{}", 150.0, format::HELD_MARKER)),
            "the finite held instance must still mark the tok/s aggregate; got:\n{out}"
        );
        assert!(
            out.contains(format::HELD_LEGEND),
            "the held tok/s aggregate must still be explained by the legend; got:\n{out}"
        );
    }

    #[test]
    fn home_tpw_aggregate_ignores_nonfinite_instance() {
        // Symmetric with the tok/s case above: an infinite `tokens_per_watt`
        // on one instance must not poison the summed tok/W aggregate.
        let mut s = state_with_gpu();
        let held = Instance {
            container_id: "held".into(),
            container_name: "held".into(),
            status: InstanceStatus::Running,
            model_name: "held".into(),
            gpu_ids: vec!["0".into()],
            gen_tps: None,
            tokens_per_watt: Some(0.5),
            gen_tps_observation: Some(held_obs()),
            ..Default::default()
        };
        let broken = Instance {
            container_id: "broken".into(),
            container_name: "broken".into(),
            status: InstanceStatus::Running,
            model_name: "broken".into(),
            gpu_ids: vec!["0".into()],
            gen_tps: None,
            tokens_per_watt: Some(f64::INFINITY),
            gen_tps_observation: Some(fresh_obs()),
            ..Default::default()
        };
        s.instances.insert(held.container_id.clone(), held);
        s.instances.insert(broken.container_id.clone(), broken);
        let out = render(&s, 160, 30);
        assert!(
            out.contains("0.5 tokens / watt"),
            "a non-finite instance must not poison the tok/W aggregate; got:\n{out}"
        );
        assert!(
            out.contains(format::HELD_LEGEND),
            "the finite held instance must still explain the aggregate; got:\n{out}"
        );
    }

    #[test]
    fn updates_tile_never_asserts_up_to_date_without_a_real_check() {
        // `state.conn` must never be read as a proxy for "checked and
        // current" — connectivity to the daemon says nothing about update
        // status. Only a resolved `UpdateStatus::UpToDate` may render it.
        let mut s = state_with_gpu();
        s.conn = ConnState::Connected {
            host: "localhost".into(),
            version: "1.0".into(),
        };
        let out = render(&s, 160, 30);
        assert!(
            !out.contains("Up to date"),
            "must not fabricate a version check from conn state: {out:?}"
        );
        assert!(
            out.contains("unknown"),
            "Updates tile should show unknown before any check resolves: {out:?}"
        );
    }

    #[test]
    fn updates_tile_shows_checking_while_pending() {
        // Must be connected here — otherwise the reverted conn-derived tile
        // would also render "Checking…" and this test couldn't discriminate.
        let mut s = state_with_gpu();
        s.conn = ConnState::Connected {
            host: "localhost".into(),
            version: "1.0".into(),
        };
        s.update_status_pending = true;
        let out = render(&s, 160, 30);
        assert!(
            out.contains("Checking…"),
            "Updates tile should show Checking… while a check is in flight: {out:?}"
        );
    }

    #[test]
    fn updates_tile_renders_up_to_date_from_a_real_check() {
        let mut s = state_with_gpu();
        s.update_status = UpdateStatus::UpToDate;
        let out = render(&s, 160, 30);
        assert!(
            out.contains("Up to date"),
            "a resolved UpToDate status should render: {out:?}"
        );
    }

    #[test]
    fn updates_tile_renders_update_available_with_version() {
        let mut s = state_with_gpu();
        s.update_status = UpdateStatus::UpdateAvailable {
            latest_version: "7.1.0".into(),
        };
        let out = render(&s, 160, 30);
        assert!(
            out.contains("Update available"),
            "should surface an available update: {out:?}"
        );
        assert!(out.contains("7.1.0"), "should show the version: {out:?}");
    }

    #[test]
    fn updates_tile_renders_no_managed_runtimes() {
        let mut s = state_with_gpu();
        s.update_status = UpdateStatus::NoManagedRuntimes;
        let out = render(&s, 160, 30);
        assert!(
            out.contains("no managed runtimes"),
            "should report nothing to check: {out:?}"
        );
    }

    #[test]
    fn updates_tile_hints_where_to_run_a_real_check() {
        // "unknown" alone is a dead end — the tile must point at the real
        // "Check for updates" verb (ROCm tab, digit 2) rather than leaving
        // the user with no next step. Same for a failed check.
        let s = state_with_gpu();
        let out = render(&s, 160, 30);
        assert!(
            out.contains("Check for updates"),
            "Updates tile should hint at the real check when unknown: {out:?}"
        );

        let mut s = state_with_gpu();
        s.update_status = UpdateStatus::Error;
        let out = render(&s, 160, 30);
        assert!(
            out.contains("check failed"),
            "should report the failure: {out:?}"
        );
        assert!(
            out.contains("Check for updates"),
            "Updates tile should hint at the real check when the check failed: {out:?}"
        );
    }

    #[test]
    fn running_tile_hints_when_empty() {
        // "Nothing running" alone is a dead end — hint at the Serving tab
        // (digit 3) that would actually launch a model.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Home;
        let out = render(&s, 160, 30);
        assert!(
            out.contains("Nothing running"),
            "empty running tile: {out:?}"
        );
        assert!(
            out.contains("Serving"),
            "Running tile should hint where to launch a model: {out:?}"
        );
    }

    fn named_instance_with_obs(name: &str, obs: Option<ObservationMetadata>) -> Instance {
        Instance {
            container_id: name.into(),
            container_name: name.into(),
            status: InstanceStatus::Running,
            model_name: name.into(),
            gpu_ids: vec!["0".into()],
            gen_tps: Some(200.0),
            tokens_per_watt: Some(200.0 / 300.0),
            gen_tps_observation: obs,
            ..Default::default()
        }
    }

    fn job(cmd: &str, status: JobStatus) -> JobState {
        JobState {
            run: 1,
            cmd: cmd.into(),
            args: Vec::new(),
            status,
            output: std::collections::VecDeque::default(),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn activity_glyph_key_present_with_room_to_spare() {
        // Exercise the Gherkin precondition literally: a real serving instance
        // plus a real job, not just the empty-feed placeholder line.
        let mut s = state_with_gpu();
        let inst = named_instance_with_obs("demo-model", None);
        s.instances.insert(inst.container_id.clone(), inst);
        s.jobs.jobs.insert(
            "build".into(),
            job("cargo build", JobStatus::Done { code: 0 }),
        );
        let out = render(&s, 160, 30);
        assert!(
            out.contains("demo-model") && out.contains("cargo build"),
            "expected real activity entries to render: {out:?}"
        );
        assert!(
            out.contains("live") && out.contains("done") && out.contains("failed"),
            "activity glyph key missing: {out:?}"
        );
        assert!(
            out.contains("cancelled"),
            "activity glyph key must document the cancelled glyph: {out:?}"
        );
        assert!(
            out.contains("warn"),
            "activity glyph key must document the nonzero-exit warn glyph: {out:?}"
        );
    }

    #[test]
    fn cancelled_job_renders_distinct_glyph_from_running() {
        // Characterization guard for pre-existing base behavior (the
        // `JobStatus::Cancelled` match arm predates this PR): it must not be
        // silently folded into the `⋯ running` glyph in some future change.
        // The glyph-key line documenting `○ cancelled`, which *is* new to this
        // PR, is covered separately by `activity_glyph_key_present_with_room_to_spare`.
        // Assert on the job's own rendered line (not just presence of '○'
        // anywhere in the frame — the glyph key appended below the feed also
        // contains '○', so that alone wouldn't catch a regression back to the
        // shared wildcard arm).
        let mut s = state_with_gpu();
        s.jobs
            .jobs
            .insert("cancel-me".into(), job("long task", JobStatus::Cancelled));
        let out = render(&s, 160, 30);
        assert!(
            out.contains("○ long task"),
            "cancelled job should render its own ○ glyph: {out:?}"
        );
        assert!(
            !out.contains("⋯ long task"),
            "cancelled job must not render the running glyph: {out:?}"
        );
    }

    #[test]
    fn home_update_check_job_never_shown_in_activity_feed() {
        // The Home tab's own background update-check job is plumbing, not
        // user activity, even when there's ample spare room in the feed.
        let mut s = state_with_gpu();
        s.jobs.jobs.insert(
            crate::app::HOME_UPDATE_CHECK_JOB_ID.to_owned(),
            job("/path/to/rocm", JobStatus::Running),
        );
        let out = render(&s, 160, 30);
        assert!(
            !out.contains("/path/to/rocm"),
            "the update-check job must never render in the activity feed: {out:?}"
        );
    }

    #[test]
    fn activity_feed_glyphs_match_shared_job_status_glyphs() {
        // The previous version of this test only asserted that each glyph
        // appeared *somewhere* in the whole rendered frame via
        // `out.contains(glyph)`. That's satisfied by the glyph key line
        // alone (which always renders all five glyphs), so it would still
        // pass even if every activity row used the wrong glyph. Assert
        // instead that each job's own row pairs the *correct* glyph
        // immediately before its command name, mirroring
        // `activity_feed_colors_match_shared_job_status_color`'s per-row
        // approach below.
        use rocm_dash_core::state::StateEvent;

        let mut s = state_with_gpu();
        s.jobs
            .jobs
            .insert("ok".into(), job("ok-job", JobStatus::Done { code: 0 }));
        s.jobs
            .jobs
            .insert("warn".into(), job("warn-job", JobStatus::Done { code: 7 }));
        // Driven through the real state machine (unlike the other jobs in
        // this test, which are hand-built `JobState` values) so this test
        // still proves `StateEvent::JobErr` actually produces the `Failed`
        // status it asserts against, not just that the renderer paints a
        // pre-built `Failed` status correctly.
        s.jobs.apply(StateEvent::StartJob {
            id: "failed".into(),
            cmd: "failed-job".into(),
            args: vec![],
        });
        s.jobs.apply(StateEvent::JobErr {
            id: "failed".into(),
            message: "boom".into(),
        });
        s.jobs.jobs.insert(
            "cancelled".into(),
            job("cancelled-job", JobStatus::Cancelled),
        );
        s.jobs
            .jobs
            .insert("running".into(), job("running-job", JobStatus::Running));

        let out = render(&s, 160, 30);
        for (name, status) in [
            ("ok-job", JobStatus::Done { code: 0 }),
            ("warn-job", JobStatus::Done { code: 7 }),
            (
                "failed-job",
                JobStatus::Failed {
                    message: "boom".into(),
                },
            ),
            ("cancelled-job", JobStatus::Cancelled),
            ("running-job", JobStatus::Running),
        ] {
            let glyph = status.glyph();
            let expected = format!("{glyph} {name}");
            assert!(
                out.contains(&expected),
                "expected glyph {glyph:?} immediately before {name}'s row, got: {out:?}"
            );
        }
    }

    #[test]
    fn activity_feed_colors_match_shared_job_status_color() {
        // Regression coverage for `job_status_color()` centralization: each
        // activity-feed row's glyph must render in the color the shared
        // helper defines for that job's status, not a renderer-local guess.
        let mut s = state_with_gpu();
        s.jobs
            .jobs
            .insert("ok".into(), job("ok-job", JobStatus::Done { code: 0 }));
        s.jobs
            .jobs
            .insert("warn".into(), job("warn-job", JobStatus::Done { code: 7 }));
        s.jobs.jobs.insert(
            "failed".into(),
            job(
                "failed-job",
                JobStatus::Failed {
                    message: "boom".into(),
                },
            ),
        );
        s.jobs.jobs.insert(
            "cancelled".into(),
            job("cancelled-job", JobStatus::Cancelled),
        );
        s.jobs
            .jobs
            .insert("running".into(), job("running-job", JobStatus::Running));

        let backend = TestBackend::new(160, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, f.area(), &s, &s.theme)).unwrap();
        let buf = term.backend().buffer();
        let width = buf.area().width as usize;
        let theme = s.theme;

        // Locate the row containing the job's name, then find the glyph cell
        // within that row by its actual rendered symbol (from
        // `JobStatus::glyph()`) rather than a fixed column offset from the
        // name — so this test doesn't silently break if the spacing between
        // the glyph and the job name ever changes.
        let glyph_color_for = |name: &str, status: &JobStatus| {
            let row = buf
                .content()
                .chunks(width)
                .find(|row| {
                    row.iter()
                        .map(ratatui::buffer::Cell::symbol)
                        .collect::<String>()
                        .contains(name)
                })
                .unwrap_or_else(|| panic!("row for {name} not found"));
            let glyph = status.glyph();
            let glyph_col = row
                .iter()
                .position(|cell| cell.symbol() == glyph)
                .unwrap_or_else(|| panic!("glyph {glyph:?} not found in {name}'s row"));
            row[glyph_col].fg
        };

        assert_eq!(
            glyph_color_for("ok-job", &JobStatus::Done { code: 0 }),
            theme.ok
        );
        assert_eq!(
            glyph_color_for("warn-job", &JobStatus::Done { code: 7 }),
            theme.warn
        );
        assert_eq!(
            glyph_color_for(
                "failed-job",
                &JobStatus::Failed {
                    message: "boom".into()
                }
            ),
            theme.err
        );
        assert_eq!(
            glyph_color_for("cancelled-job", &JobStatus::Cancelled),
            theme.muted
        );
        assert_eq!(
            glyph_color_for("running-job", &JobStatus::Running),
            theme.accent
        );
    }

    #[test]
    fn history_skips_snapshots_with_no_gpus() {
        // Every `pick` folds or sums over `gpus`, so a GPU-less snapshot comes
        // out as 0. Since the widget now draws a baseline for every sample it
        // is handed, letting those through would paint a host with no GPU as
        // one idling at 0 °C and 0 W.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.history.push_back(Snapshot::default());
        s.history.push_back(Snapshot::default());
        assert!(
            history(&s, snap_util).is_empty(),
            "a GPU-less snapshot reached the series"
        );

        let mut with_gpu = Snapshot::default();
        with_gpu.gpus.push(GpuMetrics {
            gpu_utilization_pct: 50.0,
            ..Default::default()
        });
        s.history.push_back(with_gpu);
        assert_eq!(history(&s, snap_util), vec![50]);
    }
}
