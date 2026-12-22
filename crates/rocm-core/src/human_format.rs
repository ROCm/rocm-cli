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
