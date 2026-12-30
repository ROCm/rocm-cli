// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Everything an emulated terminal still holds, as one text transcript.
//!
//! Split out of the TUI driver so the walk over `vt100`'s scrollback can be
//! driven by a bare parser, with no PTY and no child process. The driver's own
//! callers only ever substring-match the result, which catches a dropped line
//! but not a duplicated one — and duplication is the mistake this walk is
//! shaped to avoid, successive full windows overlapping being the obvious
//! implementation.

/// The retained scrollback, oldest first, then the live screen — joined with
/// newlines.
///
/// Takes `&mut` because reading the scrollback means moving the view there.
/// **The view is put back to the live screen before returning**, so a caller
/// holding the parser behind a lock can release it with nothing else able to
/// observe the shift: every other reader still sees the visible grid.
///
/// At offset `k` the view starts `k` lines above the live screen's top row, so
/// row 0 is the `k`-th retained line counting back from the newest. Walking `k`
/// down from `scrollback_len()` to 1 and taking only row 0 yields every
/// retained line exactly once, oldest first — which is why this is a row-0 walk
/// and not a sequence of whole-window reads.
#[must_use]
pub fn transcript_of(parser: &mut vt100::Parser<impl vt100::Callbacks>) -> String {
    let (_, cols) = parser.screen().size();
    let cols = cols.get();
    let retained = parser.screen().scrollback_len();
    let mut out: Vec<String> = Vec::with_capacity(retained + 1);
    for k in (1..=retained).rev() {
        parser.screen_mut().set_scrollback(k);
        if let Some(row) = parser.screen().rows(0, cols).next() {
            out.push(row);
        }
    }
    parser.screen_mut().set_scrollback(0);
    out.push(parser.screen().contents());
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::transcript_of;

    /// A bare parser of `rows` × `cols` with room for 100 retained lines — far
    /// more than any case here scrolls away, so nothing is lost to the bound.
    fn parser(rows: u16, cols: u16) -> vt100::Parser {
        vt100::Parser::new(
            std::num::NonZeroU16::new(rows).expect("a non-zero row count"),
            std::num::NonZeroU16::new(cols).expect("a non-zero column count"),
            100,
        )
    }

    /// More than a screen's worth of output, read back exactly.
    ///
    /// Twelve numbered lines on a four-row screen: eight scroll off and are
    /// retained, four remain live. The expectation is written out in full
    /// rather than derived from the input, so a walk that dropped a line, or
    /// one whose windows overlapped and repeated lines 5..=8, cannot satisfy
    /// it. Line 12 carries no trailing newline, so the live screen's last row
    /// is the one being written to — the ordinary state mid-scenario.
    #[test]
    fn every_line_appears_once_in_the_order_it_was_written() {
        let mut parser = parser(4, 20);
        parser.process(b"line 1\r\nline 2\r\nline 3\r\nline 4\r\n");
        parser.process(b"line 5\r\nline 6\r\nline 7\r\nline 8\r\n");
        parser.process(b"line 9\r\nline 10\r\nline 11\r\nline 12");

        let lines: Vec<String> = transcript_of(&mut parser)
            .lines()
            .map(|l| l.trim_end().to_string())
            .collect();

        assert_eq!(
            lines,
            vec![
                "line 1", "line 2", "line 3", "line 4", "line 5", "line 6", "line 7", "line 8",
                "line 9", "line 10", "line 11", "line 12",
            ],
            "the transcript must be every line written, once, in order"
        );
    }

    /// The scrollback offset is left on the live view, so the next reader of
    /// the same parser sees the visible grid and not a shifted window.
    ///
    /// This is the property the driver relies on to keep `screen_text`
    /// unchanged while sharing one parser behind a mutex; nothing else here
    /// would catch a walk that returned the right text and left the view moved.
    #[test]
    fn the_live_view_is_restored_before_returning() {
        let mut parser = parser(4, 20);
        parser.process(b"line 1\r\nline 2\r\nline 3\r\nline 4\r\nline 5\r\nline 6");
        let visible_before = parser.screen().contents();
        assert!(
            visible_before.contains("line 6") && !visible_before.contains("line 1"),
            "precondition: output has scrolled, so a moved view would be visible here"
        );

        let _ = transcript_of(&mut parser);

        assert_eq!(
            parser.screen().contents(),
            visible_before,
            "reading the transcript must not move what everyone else reads"
        );
    }

    /// Nothing scrolled: the transcript is the two written rows and nothing
    /// else — no leading blank run prepended by a walk that ran when there was
    /// no scrollback to walk.
    ///
    /// The expectation is a literal rather than `screen().contents()`, which
    /// is what the function returns in this case and so would hold however the
    /// walk behaved.
    #[test]
    fn a_screen_that_never_scrolled_contributes_only_its_rows() {
        let mut parser = parser(4, 20);
        parser.process(b"only line\r\nsecond line");

        assert_eq!(
            parser.screen().scrollback_len(),
            0,
            "precondition: nothing has scrolled off"
        );
        assert_eq!(transcript_of(&mut parser), "only line\nsecond line");
    }
}
