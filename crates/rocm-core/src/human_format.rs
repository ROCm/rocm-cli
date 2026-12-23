// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Text for sizes, written once so the same quantity reads the same wherever
//! the CLI prints it.
//!
//! **Byte sizes** ([`format_bytes`]) are binary units written `B`, `KiB`,
//! `MiB`, `GiB` and `TiB`. A count under 1 KiB is a whole number followed by
//! `B`; every larger size has one decimal. A size moves up a unit as soon as
//! the tenths it would print reach 1024, so nothing reads as `1024.0 KiB`.
//! There is no variant: a command that needs another form says why at its call
//! site.
//!
//! **GiB figures** ([`format_gib`], [`format_gib_tenths`]) print one decimal,
//! rounded the way [`GibRounding`] says, and the choice follows what the figure
//! is:
//!
//! - a measured figure (free memory, the RAM or VRAM a host reports, the size
//!   of a file) floors. A card with 8176 MiB would otherwise read `8.0 GiB`
//!   beside an `8 GiB` requirement it does not meet;
//! - a requirement or an estimate a user must cover rounds up, so it is never
//!   understated;
//! - a derived figure that is neither (a share of RAM, a kernel ceiling) rounds
//!   to nearest.
//!
//! [`format_gib`] leaves the decimal off a whole number (`8 GiB`);
//! [`format_gib_tenths`] always prints it (`8.0 GiB`), for figures that sit in
//! a column or a sum. [`format_gib_summary`] is the one deliberate variant: the
//! `system_ram` line of `rocm examine` drops the decimal from 10 GiB up, so a
//! summary line stays short and stable. A count of GiB that is already an
//! integer from the catalog (a recipe's minimum) is printed as it is.
//!
//! The kernel-ceiling and RAM-share figures in `diagnose/linux.rs` are derived
//! estimates written inline as `{:.1} GiB`, which is the nearest rounding
//! spelled by hand; that file is at its size limit, so they stay as they are.
//!
//! **Shortened text** is cut by characters, never inside one, and a cut ends in
//! [`ELLIPSIS`] (`...`, which a console on a legacy code page can show):
//!
//! - [`truncate_chars`] keeps the first N characters and puts the marker after
//!   them, so the result can be N plus the marker. It is for an excerpt, where
//!   N says how much of the source is kept;
//! - [`truncate_within`] never returns more than N characters, marker
//!   included, unless N is smaller than the marker, when it returns the marker
//!   alone. It is for a slot of fixed size, such as a progress label;
//! - [`truncate_chars_with`] takes the marker, for `truncate_to_chars` in
//!   `process/bounded.rs`, which quotes captured output with `...[truncated]`
//!   so the cut cannot be taken for the output's own text.
//!
//! A cut written by hand elsewhere belongs here unless it is named below.
//! `truncate_to_width` in `apps/rocm/src/cli_progress.rs` counts terminal
//! columns, which `rocm-core` has no table for, and ends in the one-column `…`.
//! `echoed_answer` in `confirm.rs` puts the marker after the closing quote of a
//! typed answer, so it takes the cut from [`truncate_chars_with`] and adds the
//! marker itself.

/// The units [`format_bytes`] prints, smallest first.
const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];

/// Human-readable byte size, e.g. `1.5 GiB`.
pub fn format_bytes(bytes: u64) -> String {
    let mut value = bytes as f64;
    let mut unit = 0;
    // Promote while the value AS PRINTED would reach 1024, not merely while the
    // raw value does. 1_048_525 divides to 1023.95…, which stops a `>= 1024.0`
    // loop one unit early and then renders as "1024.0 KiB" once `:.1` rounds it
    // — a size shown in a unit it has outgrown, in the user-facing out-of-space
    // message. Comparing the rounded tenths closes that gap at every boundary.
    while unit + 1 < UNITS.len() && (value * 10.0).round() >= 10_240.0 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// How a GiB figure is cut to the one decimal it prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GibRounding {
    /// To the nearest tenth.
    Nearest,
    /// Down to the tenth below, so a figure is never shown larger than it is.
    Floor,
    /// Up to the tenth above, so a figure is never shown smaller than it is.
    Ceil,
}

/// `value` GiB with exactly one decimal, cut as `rounding` says: `8.0 GiB`.
pub fn format_gib_tenths(value: f64, rounding: GibRounding) -> String {
    let tenths = match rounding {
        GibRounding::Nearest => value,
        GibRounding::Floor => (value * 10.0).floor() / 10.0,
        GibRounding::Ceil => (value * 10.0).ceil() / 10.0,
    };
    format!("{tenths:.1} GiB")
}

/// `value` GiB: `8 GiB` for a whole number, else one decimal cut as `rounding`
/// says (`7.9 GiB`).
///
/// A figure that only reaches a whole number by rounding keeps its decimal:
/// `Ceil` of 7.98 is `8.0 GiB`.
pub fn format_gib(value: f64, rounding: GibRounding) -> String {
    if value.fract().abs() < f64::EPSILON {
        format!("{value:.0} GiB")
    } else {
        format_gib_tenths(value, rounding)
    }
}

/// A host's memory on a summary line: no decimal from 10 GiB up (`64 GiB`), one
/// below (`7.6 GiB`), rounded to nearest.
pub fn format_gib_summary(value: f64) -> String {
    if value >= 10.0 {
        format!("{value:.0} GiB")
    } else {
        format!("{value:.1} GiB")
    }
}

/// What a cut-short text ends in.
pub const ELLIPSIS: &str = "...";

/// The first `keep_chars` characters of `text` followed by `marker` where
/// anything was cut, and `text` as it is where nothing was.
pub fn truncate_chars_with(text: &str, keep_chars: usize, marker: &str) -> String {
    match text.char_indices().nth(keep_chars) {
        Some((cut, _)) => format!("{}{marker}", &text[..cut]),
        None => text.to_owned(),
    }
}

/// The first `keep_chars` characters of `text` followed by [`ELLIPSIS`] where
/// anything was cut: an excerpt, which can be `keep_chars` plus the marker long.
pub fn truncate_chars(text: &str, keep_chars: usize) -> String {
    truncate_chars_with(text, keep_chars, ELLIPSIS)
}

/// `text` as it is if it fits in `max_chars`, else cut so that it and its
/// [`ELLIPSIS`] together fit: for a slot of fixed size. A `max_chars` smaller
/// than the marker gets the marker alone.
pub fn truncate_within(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_owned()
    } else {
        truncate_chars(text, max_chars.saturating_sub(ELLIPSIS.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_bytes_scales_units() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
    }

    /// Just below a unit boundary the value rounds up to a full 1024 of the
    /// SMALLER unit, which has to be reported as 1.0 of the larger one. These
    /// are the minimal failing inputs
    /// [`format_bytes_renders_a_size_in_its_own_unit`] shrank to; they are
    /// pinned as examples too so the specific defect stays named even if the
    /// generator is retuned. The last one names the property's lower edge.
    #[test]
    fn format_bytes_promotes_a_value_that_rounds_up_to_a_full_unit() {
        assert_eq!(format_bytes(1_048_525), "1.0 MiB");
        assert_eq!(format_bytes(1_048_575), "1.0 MiB");
        assert_eq!(format_bytes(1_073_741_823), "1.0 GiB");
        assert_eq!(format_bytes(1_099_511_627_775), "1.0 TiB");
        // A terabyte is a TiB, not "1024.0 GiB": `rocm storage` used to stop at
        // GiB and print that.
        assert_eq!(format_bytes(1_099_511_627_776), "1.0 TiB");
        // The value just below the rounding band still belongs to the smaller
        // unit — promotion must not reach down and swallow it.
        assert_eq!(format_bytes(1_048_524), "1023.9 KiB");
    }

    /// A card's real VRAM total sits just under its nameplate size (an 8 GiB
    /// card reports 8176 MiB, 7.9844 GiB), so rounding a measured figure to
    /// nearest prints `8.0 GiB` against an `8 GiB` recipe minimum on a verdict
    /// that says the card falls short. Flooring keeps the printed figure
    /// honestly below the minimum it failed to meet.
    #[test]
    fn a_measured_figure_floors_rather_than_rounding_up_to_the_minimum() {
        let real_eight_gib_card = 8176.0 / 1024.0;
        assert_eq!(
            format_gib(real_eight_gib_card, GibRounding::Floor),
            "7.9 GiB"
        );
        assert_eq!(
            format_gib(real_eight_gib_card, GibRounding::Nearest),
            "8.0 GiB",
            "the contrast that makes the floor necessary"
        );
    }

    /// A whole number has no decimal in `format_gib` whatever the rounding, and
    /// always has one in `format_gib_tenths`.
    #[test]
    fn a_whole_number_of_gib_drops_its_decimal_only_where_asked() {
        for rounding in [GibRounding::Nearest, GibRounding::Floor, GibRounding::Ceil] {
            assert_eq!(format_gib(8.0, rounding), "8 GiB");
            assert_eq!(format_gib_tenths(8.0, rounding), "8.0 GiB");
        }
    }

    /// A requirement the user has to cover is never printed smaller than it is.
    #[test]
    fn a_requirement_rounds_up() {
        assert_eq!(format_gib_tenths(7.01, GibRounding::Ceil), "7.1 GiB");
        assert_eq!(format_gib(7.98, GibRounding::Ceil), "8.0 GiB");
    }

    /// A value a hair either side of a tenth boundary still cuts to the tenth
    /// the rounding names, a whole tenth from the value in the far direction.
    #[test]
    fn a_value_next_to_a_tenth_boundary_cuts_to_the_tenth_the_rounding_names() {
        assert_eq!(
            format_gib_tenths(0.099_999_999_9, GibRounding::Floor),
            "0.0 GiB"
        );
        assert_eq!(format_gib_tenths(1e-10, GibRounding::Ceil), "0.1 GiB");
        assert_eq!(
            format_gib_tenths(0.099_999_999_9, GibRounding::Nearest),
            "0.1 GiB"
        );
    }

    #[test]
    fn the_summary_figure_drops_its_decimal_from_ten_gib_up() {
        assert_eq!(format_gib_summary(64.0), "64 GiB");
        assert_eq!(format_gib_summary(31.4), "31 GiB");
        assert_eq!(format_gib_summary(10.0), "10 GiB");
        assert_eq!(format_gib_summary(7.6), "7.6 GiB");
        assert_eq!(format_gib_summary(9.96), "10.0 GiB");
    }

    #[test]
    fn an_excerpt_keeps_n_characters_with_the_marker_on_top() {
        assert_eq!(truncate_chars("abcdef", 3), "abc...");
        assert_eq!(truncate_chars("abcdef", 0), "...");
        assert_eq!(truncate_chars("", 3), "");
    }

    /// A text that is exactly the limit was not cut, so it carries no marker;
    /// one character more was cut, so it does.
    #[test]
    fn a_text_at_the_limit_is_left_alone() {
        assert_eq!(truncate_chars("abc", 3), "abc");
        assert_eq!(truncate_chars("abcd", 3), "abc...");
        assert_eq!(truncate_within("abcdefgh", 8), "abcdefgh");
        assert_eq!(truncate_within("abcdefghi", 8), "abcde...");
    }

    #[test]
    fn a_cut_never_lands_inside_a_character() {
        assert_eq!(truncate_chars("héllo wörld", 2), "hé...");
        assert_eq!(truncate_chars("😀😀😀", 2), "😀😀...");
        assert_eq!(truncate_within("😀😀😀😀😀", 4), "😀...");
    }

    #[test]
    fn a_slot_is_never_overfilled_and_a_chosen_marker_is_used_as_given() {
        assert_eq!(truncate_within("abcdefghij", 8).chars().count(), 8);
        assert_eq!(
            truncate_chars_with("abcdef", 3, "...[truncated]"),
            "abc...[truncated]"
        );
        assert_eq!(truncate_chars_with("abcdef", 3, ""), "abc");
        assert_eq!(truncate_chars_with("abc", 3, "...[truncated]"), "abc");
    }

    // The examples above pin the values somebody thought to write down. The
    // property below states the contract that must hold for EVERY input, and
    // lets proptest look for the inputs that break it. Pure and in-process.

    /// Split a rendered size into its numeric part and its unit.
    fn split_rendered(rendered: &str) -> (f64, String) {
        let mut parts = rendered.split_whitespace();
        let value = parts
            .next()
            .expect("rendered size has a numeric part")
            .parse()
            .expect("numeric part parses");
        let unit = parts.next().expect("rendered size has a unit").to_owned();
        (value, unit)
    }

    proptest::proptest! {
        /// A cut keeps a prefix of the text, is unchanged exactly when the text
        /// fits, and has the length its kind promises: an excerpt at most
        /// `keep` plus the marker, a slot at most `max` (or the marker alone,
        /// where `max` is smaller than that).
        #[test]
        fn a_cut_keeps_a_prefix_and_the_length_its_kind_promises(
            text in "\\PC{0,40}",
            limit in 0usize..50,
        ) {
            let chars = text.chars().count();
            let excerpt = truncate_chars(&text, limit);
            let slot = truncate_within(&text, limit);
            if chars <= limit {
                proptest::prop_assert_eq!(&excerpt, &text);
                proptest::prop_assert_eq!(&slot, &text);
            } else {
                proptest::prop_assert!(excerpt.ends_with(ELLIPSIS));
                proptest::prop_assert!(slot.ends_with(ELLIPSIS));
                proptest::prop_assert_eq!(excerpt.chars().count(), limit + ELLIPSIS.len());
                proptest::prop_assert!(
                    slot.chars().count() <= limit.max(ELLIPSIS.len()),
                    "{slot:?} overfills a slot of {limit}",
                );
                let kept = &excerpt[..excerpt.len() - ELLIPSIS.len()];
                proptest::prop_assert!(text.starts_with(kept));
            }
        }

        /// Each rounding stays on its side of the value and within a tenth of
        /// it, and the three order as floor <= nearest <= ceil. The distance to
        /// the value is checked against a tenth plus 1e-9, because a value just
        /// above a tenth boundary (`1e-10`) ceils to a whole tenth away from
        /// it, and the slack only absorbs floating-point error and the decimal
        /// text.
        #[test]
        fn gib_rounding_stays_on_its_side_of_the_value(value in 0.0f64..4096.0) {
            let parse = |text: String| -> f64 {
                text.trim_end_matches(" GiB").parse().expect("a number then GiB")
            };
            let floor = parse(format_gib_tenths(value, GibRounding::Floor));
            let nearest = parse(format_gib_tenths(value, GibRounding::Nearest));
            let ceil = parse(format_gib_tenths(value, GibRounding::Ceil));
            proptest::prop_assert!(
                floor <= value + 1e-9 && value - floor <= 0.1 + 1e-9,
                "{value} floored to {floor}",
            );
            proptest::prop_assert!(
                ceil >= value - 1e-9 && ceil - value <= 0.1 + 1e-9,
                "{value} ceiled to {ceil}",
            );
            proptest::prop_assert!(
                (nearest - value).abs() <= 0.05 + 1e-9,
                "{value} rounded to {nearest}",
            );
            proptest::prop_assert!(
                floor <= nearest + 1e-9 && nearest <= ceil + 1e-9,
                "{value}: {floor} <= {nearest} <= {ceil} does not hold",
            );
        }

        /// A size is rendered in the unit it belongs to, which has two edges.
        ///
        /// Upper: never a unit it has outgrown. `1024.0 KiB` means the scaling
        /// loop stopped one unit too early: it exits while the value is below
        /// 1024, but the `:.1` rounding can then push the printed mantissa back
        /// up to 1024.0. Only the largest unit may carry a mantissa that big,
        /// because there is nothing to promote it to.
        ///
        /// Lower: never a unit it has not reached. A loop that promotes too
        /// eagerly renders `0.6 KiB` for 600 bytes; every unit above `B` is
        /// only entered by promotion, so its printed mantissa is at least 1.0.
        /// That alone still lets a loop promote slightly early — `1023.9 KiB`
        /// as `1.0 MiB` — so the lower edge is stated exactly: the next
        /// smaller unit would have printed 1024.0 or more.
        ///
        /// Every edge compares the mantissa as printed, in tenths, which is the
        /// same quantity the scaling loop decides on.
        #[test]
        fn format_bytes_renders_a_size_in_its_own_unit(bytes in byte_count_strategy()) {
            let rendered = format_bytes(bytes);
            let (value, unit) = split_rendered(&rendered);
            let tenths = (value * 10.0).round();
            let exponent = UNITS
                .iter()
                .position(|name| *name == unit)
                .expect("rendered unit is one of the known units");
            if exponent + 1 < UNITS.len() {
                proptest::prop_assert!(
                    tenths < 10_240.0,
                    "{bytes} rendered as {rendered}, which should have been \
                     promoted to the next unit",
                );
            }
            if exponent > 0 {
                proptest::prop_assert!(
                    tenths >= 10.0,
                    "{bytes} rendered as {rendered}, which was promoted before \
                     it reached a whole unit",
                );
                // Dividing by a power of two is exact, so this is the value the
                // smaller unit would have printed, not an approximation of it.
                let smaller = (1..exponent).fold(bytes as f64, |value, _| value / 1024.0);
                proptest::prop_assert!(
                    (smaller * 10.0).round() >= 10_240.0,
                    "{bytes} rendered as {rendered}, but still fits the smaller \
                     unit as {smaller:.1} {}",
                    UNITS[exponent - 1],
                );
            }
        }
    }

    /// Byte counts that actually visit the interesting regions.
    ///
    /// A uniform `u64` is useless on its own: almost every value drawn sits in
    /// the exabyte range, so the unit-boundary behaviour — the only place the
    /// scaling loop can go wrong — is never sampled. The naive version of this
    /// generator passed against a defect that was definitely present.
    ///
    /// So two more arms aim at the two edges of the contract:
    ///
    /// * Uniform within one unit's range, `[1024^k, 1024^(k+1))`, except
    ///   that the `B` range starts at 0 so zero is drawn too. About half
    ///   of each range lies below half of the next unit, so a loop that
    ///   promotes too early is caught on about half of the draws in every
    ///   range but the largest, where there is nothing left to promote to
    ///   — two fifths of this arm's draws, which is within a handful of
    ///   draws across the whole strategy.
    /// * A window just below each `1024^k` boundary. The window has to SCALE
    ///   with the boundary, because the band where `:.1` rounding pushes the
    ///   mantissa up to 1024.0 is itself proportional: it spans the top
    ///   `boundary / 20480` or so. A fixed-width window finds the defect at
    ///   the MiB boundary and misses it at TiB. `/ 16384` keeps that band
    ///   around three quarters of each window. The windows start at the MiB
    ///   boundary: at the KiB boundary `format_bytes` still prints a whole
    ///   number of bytes and never reaches `:.1`, so there is no band to find,
    ///   and the window there would hold only two values anyway.
    ///
    /// The generator is part of the specification; a careless one buys nothing
    /// but false confidence.
    fn byte_count_strategy() -> impl proptest::strategy::Strategy<Value = u64> {
        use proptest::prelude::*;
        prop_oneof![
            any::<u64>(),
            (0u32..=4).prop_flat_map(|exponent| {
                let low = if exponent == 0 {
                    0
                } else {
                    1024u64.pow(exponent)
                };
                low..1024u64.pow(exponent + 1)
            }),
            (2u32..=4).prop_flat_map(|exponent| {
                let boundary = 1024u64.pow(exponent);
                (boundary - boundary / 16384)..=(boundary + 1)
            }),
        ]
    }
}
