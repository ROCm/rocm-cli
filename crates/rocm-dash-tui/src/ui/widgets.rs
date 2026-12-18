// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Small UI helpers shared across tabs.
//!
//! Includes the append-only text-field edit (`apply_char_key`, `apply_char_key_filtered`)
//! that form key handlers use, and `shortcut_key`, which folds a letter's case so shortcuts
//! fire with Caps Lock on.

use crossterm::event::KeyCode;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use rocm_dash_core::metrics::{GpuMetrics, Instance, Snapshot};

use crate::ui::theme::Theme;

/// Temperature warning threshold (°C). At or above → warn color.
pub const TEMP_WARN_C: f32 = 60.0;
/// Temperature critical threshold (°C). At or above → err color.
pub const TEMP_CRIT_C: f32 = 80.0;

/// Fraction of a GPU's power limit at or above which power is colored warn.
///
/// Fixed semantic thresholds make temperature and power colors mean "near the limit"
/// rather than "near the largest value seen this session". The power thresholds
/// are relative to the device's own cap, so the colors mean "near this part's
/// limit" on any GPU, not "near an MI355X's".
pub const POWER_WARN_FRAC: f32 = 0.70;
/// Fraction of the power limit at or above which board power is colored err.
pub const POWER_CRIT_FRAC: f32 = 0.93;

/// Truncate `s` to at most `n` characters (not bytes).
pub fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n).collect()
    }
}

/// Fold a letter key to lowercase so a letter shortcut fires whatever its case.
///
/// With Caps Lock on, the terminal delivers the uppercase letter, and on Unix
/// crossterm reports it exactly like Shift+letter (`Char('S')` with `SHIFT`),
/// so the two cannot be told apart. A shortcut match on `Char('s')` alone
/// therefore ignores the key. Match shortcuts on `shortcut_key(key.code)`
/// instead. Never pass text-entry keys through it (chat input, form fields,
/// filters, [`apply_char_key`]): that would lose the case the user typed.
pub const fn shortcut_key(code: KeyCode) -> KeyCode {
    match code {
        KeyCode::Char(c) => KeyCode::Char(c.to_ascii_lowercase()),
        other => other,
    }
}

/// Apply an append-only text-edit key to `buf`.
///
/// `Char` appends and `Backspace` pops one char. Returns `true` when `key` is
/// one of those two, whether or not `buf` changed, so callers can reset their
/// own state on any edit key.
pub fn apply_char_key(buf: &mut String, key: KeyCode) -> bool {
    apply_char_key_filtered(buf, key, |_| true)
}

/// [`apply_char_key`] where a `Char` is appended only if `accept` allows it.
///
/// A rejected `Char` is still consumed (swallowed); `Backspace` is never
/// filtered.
pub fn apply_char_key_filtered(
    buf: &mut String,
    key: KeyCode,
    accept: impl Fn(char) -> bool,
) -> bool {
    match key {
        KeyCode::Char(c) => {
            if accept(c) {
                buf.push(c);
            }
            true
        }
        KeyCode::Backspace => {
            buf.pop();
            true
        }
        _ => false,
    }
}

/// Color a temperature value per the instinct-dash conventions.
pub fn temperature_style(c: f32, theme: &Theme) -> Style {
    let color = if c >= TEMP_CRIT_C {
        theme.err
    } else if c >= TEMP_WARN_C {
        theme.warn
    } else {
        theme.ok
    };
    Style::default().fg(color)
}

/// Color a board-power value against the GPU's own power limit
/// ([`POWER_WARN_FRAC`] / [`POWER_CRIT_FRAC`] of it), mirroring
/// [`temperature_style`].
///
/// With no known limit (or a non-positive one) there is nothing to compare
/// against, so the value is drawn in the plain foreground color rather than
/// judged against another part's TDP.
pub fn power_style(w: f32, limit_w: Option<f32>, theme: &Theme) -> Style {
    let color = match limit_w.filter(|l| l.is_finite() && *l > 0.0) {
        None => theme.fg,
        Some(limit) if w >= limit * POWER_CRIT_FRAC => theme.err,
        Some(limit) if w >= limit * POWER_WARN_FRAC => theme.warn,
        Some(_) => theme.ok,
    };
    Style::default().fg(color)
}

/// Trailing run of ASCII digits in `s` (e.g. `"gpu-3"` → `"3"`, `"3"` → `"3"`).
/// Returns `None` when `s` has no trailing digits.
fn trailing_digits(s: &str) -> Option<&str> {
    let start = s.len() - s.chars().rev().take_while(char::is_ascii_digit).count();
    if start == s.len() {
        None
    } else {
        Some(&s[start..])
    }
}

/// Instances scheduled on the GPU identified by `device_id`.
///
/// GPU `device_id` (`"gpu-3"`) and `Instance.gpu_ids` (`"3"`) use different
/// shapes, so matching normalizes both to their trailing digit run before
/// comparing. A bare `"3"` device_id also matches `"3"`.
pub fn instances_on_gpu<'a>(device_id: &str, instances: &'a [Instance]) -> Vec<&'a Instance> {
    let want = trailing_digits(device_id);
    instances
        .iter()
        .filter(|inst| {
            inst.gpu_ids.iter().any(|gid| {
                // match on normalized trailing digits, falling back to raw eq
                match (want, trailing_digits(gid)) {
                    (Some(a), Some(b)) => a == b,
                    _ => gid == device_id,
                }
            })
        })
        .collect()
}

/// One-line GPU stats: id, util, vram, temp, power.
pub fn gpu_stats_line<'a>(g: &'a GpuMetrics, theme: &Theme) -> Line<'a> {
    let vram_pct = if g.vram_total_mb > 0 {
        100.0 * g.vram_used_mb as f64 / g.vram_total_mb as f64
    } else {
        0.0
    };
    Line::from(vec![
        Span::styled(
            format!("{:<8}", g.device_id),
            Style::default().fg(theme.accent),
        ),
        Span::styled(
            format!(" util {:5.1}%", g.gpu_utilization_pct),
            Style::default().fg(theme.fg),
        ),
        Span::styled(
            format!(
                "  vram {:>5}/{:<5} MB ({:4.1}%)",
                g.vram_used_mb, g.vram_total_mb, vram_pct
            ),
            Style::default().fg(theme.muted),
        ),
        Span::styled(
            format!("  {:>5.1}°C", g.temperature_c),
            temperature_style(g.temperature_c, theme),
        ),
        Span::styled(
            format!("  {:>5.1} W", g.power_w),
            power_style(g.power_w, g.power_limit_w, theme),
        ),
    ])
}

/// Map snapshots to a sparkline series, skipping those with no GPUs.
///
/// Every GPU `pick` folds or sums over `gpus`, so a GPU-less snapshot yields 0.
/// The braille widgets draw a baseline for every sample they are handed, so
/// letting those through paints a host with no GPU as one sitting at 0 — a
/// measured zero rather than an absent reading. One rule, one place: `home`,
/// `dock` and the GPU panels all go through here.
pub fn gpu_history<'a, I, F>(snapshots: I, pick: F) -> Vec<u64>
where
    I: IntoIterator<Item = &'a Snapshot>,
    F: Fn(&Snapshot) -> f64,
{
    snapshots
        .into_iter()
        .filter(|s| !s.gpus.is_empty())
        .map(|s| pick(s).clamp(0.0, 100.0) as u64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(name: &str, gpu_ids: &[&str], gen_tps: Option<f64>) -> Instance {
        Instance {
            container_name: name.into(),
            model_name: name.into(),
            gpu_ids: gpu_ids
                .iter()
                .map(std::string::ToString::to_string)
                .collect(),
            gen_tps,
            ..Default::default()
        }
    }

    #[test]
    fn trunc_keeps_short_strings() {
        assert_eq!(trunc("abc", 5), "abc");
        assert_eq!(trunc("abcde", 5), "abcde");
    }

    #[test]
    fn trunc_cuts_long_strings_by_chars() {
        assert_eq!(trunc("abcdefgh", 5), "abcde");
        assert_eq!(trunc("αβγδεζη", 3), "αβγ");
    }

    #[test]
    fn power_style_is_relative_to_the_gpu_limit() {
        let theme = Theme::default_dark();
        // Same wattage, different parts: 600 W is critical on a 600 W card but
        // comfortably fine on a 1000 W one.
        assert_eq!(power_style(600.0, Some(600.0), &theme).fg, Some(theme.err));
        assert_eq!(power_style(600.0, Some(1000.0), &theme).fg, Some(theme.ok));
        assert_eq!(power_style(500.0, Some(600.0), &theme).fg, Some(theme.warn));
        assert_eq!(power_style(300.0, Some(600.0), &theme).fg, Some(theme.ok));
        // Boundaries are inclusive.
        assert_eq!(
            power_style(1000.0 * POWER_CRIT_FRAC, Some(1000.0), &theme).fg,
            Some(theme.err)
        );
        assert_eq!(
            power_style(1000.0 * POWER_WARN_FRAC, Some(1000.0), &theme).fg,
            Some(theme.warn)
        );
    }

    #[test]
    fn power_style_without_a_limit_is_neutral_not_judged() {
        let theme = Theme::default_dark();
        for limit in [None, Some(0.0), Some(f32::NAN), Some(-5.0)] {
            assert_eq!(power_style(720.0, limit, &theme).fg, Some(theme.fg));
        }
    }

    #[test]
    fn full_panel_colors_power_by_limit_not_by_temperature() {
        let theme = Theme::default_dark();
        // A cool GPU at 95% of its cap: power is critical even though the
        // temperature is fine, the same as in the compact row.
        let g = GpuMetrics {
            device_id: "gpu-0".into(),
            temperature_c: 40.0,
            power_w: 712.5,
            power_limit_w: Some(750.0),
            ..GpuMetrics::default()
        };
        let line = gpu_stats_line(&g, &theme);
        let temp = line
            .spans
            .iter()
            .find(|s| s.content.contains("°C"))
            .unwrap();
        let power = line
            .spans
            .iter()
            .find(|s| s.content.contains(" W"))
            .unwrap();
        assert_eq!(temp.style.fg, Some(theme.ok));
        assert_eq!(power.style.fg, Some(theme.err));
    }

    #[test]
    fn temperature_style_uses_named_thresholds() {
        let theme = Theme::default_dark();
        assert_eq!(temperature_style(85.0, &theme).fg, Some(theme.err));
        assert_eq!(temperature_style(65.0, &theme).fg, Some(theme.warn));
        assert_eq!(temperature_style(40.0, &theme).fg, Some(theme.ok));
    }

    #[test]
    fn trailing_digits_extracts_index() {
        assert_eq!(trailing_digits("gpu-3"), Some("3"));
        assert_eq!(trailing_digits("3"), Some("3"));
        assert_eq!(trailing_digits("gpu-12"), Some("12"));
        assert_eq!(trailing_digits("gpu"), None);
        assert_eq!(trailing_digits(""), None);
    }

    #[test]
    fn instances_on_gpu_matches_normalized_index() {
        let xs = vec![
            inst("vllm-a", &["0", "1"], Some(10.0)),
            inst("vllm-b", &["3"], Some(20.0)),
        ];
        // "gpu-3" device_id normalizes to "3" → matches vllm-b
        let on3 = instances_on_gpu("gpu-3", &xs);
        assert_eq!(on3.len(), 1);
        assert_eq!(on3[0].model_name, "vllm-b");
        // bare "0" matches the "0" gpu_id
        let on0 = instances_on_gpu("0", &xs);
        assert_eq!(on0.len(), 1);
        assert_eq!(on0[0].model_name, "vllm-a");
    }

    #[test]
    fn instances_on_gpu_empty_when_no_match() {
        let xs = vec![inst("vllm-a", &["0"], Some(10.0))];
        assert!(instances_on_gpu("gpu-7", &xs).is_empty());
        assert!(instances_on_gpu("gpu-7", &[]).is_empty());
    }

    #[test]
    fn apply_char_key_appends_chars_in_order() {
        let mut buf = String::from("ab");
        assert!(apply_char_key(&mut buf, KeyCode::Char('c')));
        assert!(apply_char_key(&mut buf, KeyCode::Char(' ')));
        assert_eq!(buf, "abc ");
    }

    #[test]
    fn apply_char_key_backspace_pops_one_char_not_one_byte() {
        let mut buf = String::from("aé");
        assert!(apply_char_key(&mut buf, KeyCode::Backspace));
        assert_eq!(buf, "a");
    }

    #[test]
    fn apply_char_key_backspace_on_empty_is_consumed_and_a_no_op() {
        let mut buf = String::new();
        assert!(apply_char_key(&mut buf, KeyCode::Backspace));
        assert_eq!(buf, "");
    }

    #[test]
    fn apply_char_key_ignores_non_text_keys() {
        for key in [
            KeyCode::Enter,
            KeyCode::Esc,
            KeyCode::Tab,
            KeyCode::Up,
            KeyCode::Left,
            KeyCode::Delete,
        ] {
            let mut buf = String::from("keep");
            assert!(
                !apply_char_key(&mut buf, key),
                "{key:?} must not be consumed"
            );
            assert_eq!(buf, "keep", "{key:?} must not edit the buffer");
        }
    }

    #[test]
    fn apply_char_key_filtered_swallows_a_rejected_char() {
        let mut buf = String::from("80");
        assert!(apply_char_key_filtered(&mut buf, KeyCode::Char('x'), |c| c.is_ascii_digit()));
        assert_eq!(buf, "80", "rejected char is consumed but not appended");
        assert!(apply_char_key_filtered(&mut buf, KeyCode::Char('1'), |c| c.is_ascii_digit()));
        assert_eq!(buf, "801");
    }

    #[test]
    fn apply_char_key_filtered_never_filters_backspace() {
        let mut buf = String::from("ab");
        assert!(apply_char_key_filtered(
            &mut buf,
            KeyCode::Backspace,
            |_| false
        ));
        assert_eq!(buf, "a");
    }

    #[test]
    fn shortcut_key_folds_letters_and_leaves_every_other_key_alone() {
        assert_eq!(shortcut_key(KeyCode::Char('S')), KeyCode::Char('s'));
        assert_eq!(shortcut_key(KeyCode::Char('s')), KeyCode::Char('s'));
        for key in [
            KeyCode::Char('1'),
            KeyCode::Char('?'),
            KeyCode::Char('{'),
            KeyCode::Char('é'),
            KeyCode::Enter,
            KeyCode::Esc,
        ] {
            assert_eq!(shortcut_key(key), key, "{key:?} must pass through");
        }
    }

    #[test]
    fn gpu_history_skips_snapshots_with_no_gpus() {
        // One rule for home, dock and the GPU panels: a snapshot with no GPUs
        // is absent from the series, not a measured zero. Every `pick` folds
        // over `gpus`, so letting one through would draw a baseline for a host
        // that reported nothing.
        let with_gpu = |util: f32| Snapshot {
            gpus: vec![GpuMetrics {
                gpu_utilization_pct: util,
                ..Default::default()
            }],
            ..Default::default()
        };
        let snaps = [Snapshot::default(), with_gpu(40.0), Snapshot::default()];
        let series = gpu_history(snaps.iter(), |s| {
            s.gpus
                .iter()
                .map(|g| f64::from(g.gpu_utilization_pct))
                .fold(0.0, f64::max)
        });
        assert_eq!(series, vec![40], "a GPU-less snapshot reached the series");
        assert!(
            gpu_history([Snapshot::default()].iter(), |_| 0.0).is_empty(),
            "a host with no GPU at all should draw nothing"
        );
    }
}
