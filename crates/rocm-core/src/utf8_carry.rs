// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Keeping a character that a read cut in two whole for a sink that needs text.

/// U+FFFD in UTF-8, as bytes: a literal here would be a non-ASCII string in
/// production code, which the output contract forbids.
const REPLACEMENT_CHARACTER: &[u8] = &[0xEF, 0xBF, 0xBD];

/// Turns arbitrary chunks of a byte stream into text that is valid UTF-8 at every
/// boundary, for a sink that requires it.
///
/// Rust's stdio on a Windows console
/// refuses a write that is not valid UTF-8, so a chunk that ends in the middle of
/// a multi-byte character would fail, and a forwarding that discards that error
/// loses valid output. The incomplete trailing sequence is carried to the next
/// chunk instead; bytes that can never be valid are replaced with U+FFFD, and
/// what is still carried when the stream ends is flushed the same way.
#[derive(Default)]
pub struct Utf8Carry {
    pending: Vec<u8>,
}

impl Utf8Carry {
    /// The part of `pending + bytes` that is complete UTF-8 (with invalid bytes
    /// replaced), keeping an incomplete trailing sequence for the next call.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::with_capacity(self.pending.len());
        let mut rest = std::mem::take(&mut self.pending);
        loop {
            match std::str::from_utf8(&rest) {
                Ok(valid) => {
                    out.extend_from_slice(valid.as_bytes());
                    return out;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    out.extend_from_slice(&rest[..valid_up_to]);
                    match error.error_len() {
                        // The input ends inside a character: wait for the rest.
                        None => {
                            self.pending = rest[valid_up_to..].to_vec();
                            return out;
                        }
                        Some(len) => {
                            out.extend_from_slice(REPLACEMENT_CHARACTER);
                            rest.drain(..valid_up_to + len);
                        }
                    }
                }
            }
        }
    }

    /// What is carried at the end of the stream, replaced lossily.
    pub fn finish(&mut self) -> Vec<u8> {
        let pending = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&pending).into_owned().into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The multi-byte text the tests split: two, three and four byte characters.
    const MULTIBYTE: &str = "caf\u{e9} \u{2192} \u{1f4e6} done\n";

    /// A stream split at every possible boundary is forwarded whole: every chunk
    /// handed to the sink is valid UTF-8 on its own, and together they are the
    /// input. Pure, so it runs on the Windows job too.
    #[test]
    fn text_split_across_chunks_is_forwarded_whole_and_valid_at_every_boundary() {
        let bytes = MULTIBYTE.as_bytes();
        for first in 1..bytes.len() {
            for second in first..bytes.len() {
                let mut carry = Utf8Carry::default();
                let mut forwarded = Vec::new();
                for part in [&bytes[..first], &bytes[first..second], &bytes[second..]] {
                    let out = carry.push(part);
                    assert!(
                        std::str::from_utf8(&out).is_ok(),
                        "split {first}/{second}: a chunk was not valid UTF-8: {out:?}"
                    );
                    forwarded.extend(out);
                }
                forwarded.extend(carry.finish());
                assert_eq!(forwarded, bytes, "split {first}/{second}: bytes were lost");
            }
        }
    }

    /// Bytes that can never be text are replaced, and a character cut off by the
    /// end of the stream is flushed lossily, never dropped.
    #[test]
    fn bytes_that_are_not_text_are_replaced_and_a_cut_off_tail_is_flushed() {
        let mut carry = Utf8Carry::default();
        assert_eq!(
            carry.push(b"ok \xff\xfe done"),
            "ok \u{fffd}\u{fffd} done".as_bytes()
        );
        // A lead byte of a three-byte character with nothing after it.
        assert_eq!(carry.push(b"tail \xe2\x86"), b"tail ");
        assert_eq!(carry.finish(), "\u{fffd}".as_bytes());
        assert!(carry.finish().is_empty());
    }
}
