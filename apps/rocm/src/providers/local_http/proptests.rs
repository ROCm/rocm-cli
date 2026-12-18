// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Property tests for the local provider's transport readers — the SSE ones
//! for a 200 and the refusal one for anything else — declared from
//! `local_http.rs` so they sit with the readers they test.
//!
//! Each property re-frames one of the bodies the unit tests in `providers.rs`
//! and `local_http.rs` already use (plus the same shape with CRLF line endings
//! and multi-byte UTF-8 content): it re-chunks it, truncates it, stalls it, or
//! interrupts its reads. None of them generates body text from scratch.
//!
//! For the refusal reader (`read_refusal_body`) they check that de-framing is
//! layout-invariant, and that what it returns is always a capped, character-aligned
//! prefix of what the engine sent.

use super::*;
use crate::test_support::{proptest_cases, split_at_offsets};
use proptest::prelude::*;
use std::io::{BufReader, Cursor, ErrorKind, Read};

const OPENAI_FIXTURES: &[&str] = &[
    // providers/wire.rs `parses_openai_sse_chat_events`.
    "data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n",
    // Same body, CRLF line endings.
    "data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n",
    // Multi-byte content (2-, 3- and 4-byte sequences), CRLF, no space after
    // `data:`, a role-only first delta, and a usage chunk with empty choices.
    "data:{\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\r\n\r\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"caf\u{e9} \u{6f22}\u{5b57} \u{1f680}\"}}]}\r\n\r\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\" \u{4e16}\u{754c}\"}}]}\r\n\r\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":3}}\r\n\r\ndata: [DONE]\r\n\r\n",
];

/// The events an emitter produces while `read` feeds it, then finishes it.
fn collect_events(
    read: impl FnOnce(&mut OpenAiSseEmitter<'_>) -> Result<()>,
) -> Result<Vec<ProviderStreamEvent>> {
    let mut events = Vec::new();
    let mut on_event = |event: ProviderStreamEvent| {
        events.push(event);
        Ok(())
    };
    let mut emitter = OpenAiSseEmitter::new(&mut on_event);
    read(&mut emitter)?;
    emitter.finish()?;
    Ok(events)
}

/// The events the emitter produces for `body` delivered in one piece.
fn events_for_whole_body(body: &[u8]) -> Vec<ProviderStreamEvent> {
    collect_events(|emitter| {
        emitter.push_bytes(body).expect("fixture lines parse");
        Ok(())
    })
    .expect("fixture stream finishes")
}

/// Encode `body` with HTTP/1.1 chunked transfer coding, cutting chunks at
/// `offsets`, including the terminating zero chunk. Also returns the wire
/// offset of every chunk boundary (where a chunk-size line starts).
fn chunk_encode(body: &[u8], offsets: &[usize]) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::new();
    let mut boundaries = Vec::new();
    for piece in split_at_offsets(body, offsets) {
        if piece.is_empty() {
            continue;
        }
        boundaries.push(out.len());
        out.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
        out.extend_from_slice(piece);
        out.extend_from_slice(b"\r\n");
    }
    boundaries.push(out.len());
    out.extend_from_slice(b"0\r\n\r\n");
    (out, boundaries)
}

/// A reader over fixed bytes that panics once it has been asked to read past
/// end-of-stream an absurd number of times: a caller in that state is spinning,
/// not reading. A real socket at EOF behaves the same way (each `read` returns
/// `Ok(0)` immediately), so this is how a busy loop shows up — as a fast test
/// failure instead of a hung test run.
struct EofSpinGuard {
    inner: Cursor<Vec<u8>>,
    eof_reads: usize,
}

impl EofSpinGuard {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            inner: Cursor::new(bytes),
            eof_reads: 0,
        }
    }
}

impl Read for EofSpinGuard {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(buf)?;
        if read == 0 && !buf.is_empty() {
            self.eof_reads += 1;
            assert!(
                self.eof_reads < 10_000,
                "reader spun on end-of-stream {} times without returning",
                self.eof_reads
            );
        }
        Ok(read)
    }
}

/// A reader that fails its first read and every `every`-th one after it with
/// `ErrorKind::Interrupted` (what a socket read with a receive timeout returns
/// when a signal handler runs, since Linux does not restart it) and returns at
/// most `max_read` bytes from the others.
struct InterruptingReader {
    inner: Cursor<Vec<u8>>,
    every: usize,
    calls: usize,
    max_read: usize,
}

impl InterruptingReader {
    fn new(bytes: Vec<u8>, every: usize, max_read: usize) -> Self {
        Self {
            inner: Cursor::new(bytes),
            every,
            calls: 0,
            max_read,
        }
    }
}

impl Read for InterruptingReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let call = self.calls;
        self.calls += 1;
        if call.is_multiple_of(self.every) {
            return Err(std::io::Error::from(ErrorKind::Interrupted));
        }
        let len = buf.len().min(self.max_read);
        self.inner.read(&mut buf[..len])
    }
}

/// A reader that returns `bytes` and then fails every later read with
/// `ErrorKind::TimedOut` — an engine that stalled mid-answer without closing the
/// connection, as the socket's receive timeout reports it. The kind is this
/// fixture's own choice — a real socket reports `WouldBlock` on Unix and
/// `TimedOut` on Windows — which is why the unit tests in `local_http.rs`
/// share this fixture for a refusal body that stops part-way instead of
/// keeping a second one: the reader they drive discards the error.
pub(super) struct StallsAfter(pub(super) Cursor<Vec<u8>>);

impl Read for StallsAfter {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.0.read(buf)? {
            0 if !buf.is_empty() => Err(std::io::Error::from(ErrorKind::TimedOut)),
            read => Ok(read),
        }
    }
}

fn chunked_events<R: BufRead>(reader: &mut R) -> Result<Vec<ProviderStreamEvent>> {
    collect_events(|emitter| read_chunked_sse_body(reader, emitter))
}

/// Read `body` through the same framing dispatch the live client uses, with
/// `headers` choosing the framing.
fn framed_events<R: BufRead>(reader: &mut R, headers: &str) -> Result<Vec<ProviderStreamEvent>> {
    collect_events(|emitter| read_sse_body(reader, headers, emitter))
}

const CHUNKED_HEADERS: &str = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";

fn content_length_headers(length: usize) -> String {
    format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n")
}

fn close_delimited_events<R: Read>(reader: &mut R) -> Result<Vec<ProviderStreamEvent>> {
    collect_events(|emitter| read_close_delimited_sse_body(reader, emitter))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(proptest_cases(256)))]

    /// Chunked transfer coding is transparent: any chunk layout yields the same
    /// events as the plain body.
    #[test]
    fn chunked_reader_is_chunk_layout_invariant(
        fixture in 0..OPENAI_FIXTURES.len(),
        offsets in prop::collection::vec(any::<usize>(), 0..32),
    ) {
        let body = OPENAI_FIXTURES[fixture].as_bytes();
        let (wire, _) = chunk_encode(body, &offsets);
        let mut reader = BufReader::new(EofSpinGuard::new(wire));
        prop_assert_eq!(chunked_events(&mut reader).unwrap(), events_for_whole_body(body));
    }

    /// The engine dying mid-response (connection closed before the zero chunk)
    /// ends the read with an error that says so — never a spin, and never a
    /// clean finish that would present a partial answer as a complete one —
    /// wherever the cut lands: between chunks, or inside a size line, a
    /// chunk's data, or its CRLF.
    #[test]
    fn chunked_reader_fails_on_a_truncated_stream(
        fixture in 0..OPENAI_FIXTURES.len(),
        offsets in prop::collection::vec(any::<usize>(), 0..32),
        cut in any::<usize>(),
    ) {
        let body = OPENAI_FIXTURES[fixture].as_bytes();
        let (wire, _) = chunk_encode(body, &offsets);
        // Cut anywhere before the `0` of the terminating chunk-size line.
        let cut = cut % (wire.len() - "0\r\n\r\n".len() + 1);
        let mut reader = BufReader::new(EofSpinGuard::new(wire[..cut].to_vec()));
        let result = chunked_events(&mut reader);
        prop_assert!(result.is_err(), "truncated at {} of {} finished cleanly", cut, wire.len());
        prop_assert_eq!(result.unwrap_err().to_string(), LOCAL_STREAM_TRUNCATED);
    }

    /// A truncation exactly on a chunk boundary is the shape a crashed engine
    /// produces (it wrote whole chunks, then the socket closed), and the error
    /// says so rather than blaming the framing.
    #[test]
    fn chunked_reader_names_a_close_on_a_chunk_boundary(
        fixture in 0..OPENAI_FIXTURES.len(),
        offsets in prop::collection::vec(any::<usize>(), 0..32),
        boundary in any::<usize>(),
    ) {
        let body = OPENAI_FIXTURES[fixture].as_bytes();
        let (wire, boundaries) = chunk_encode(body, &offsets);
        let cut = boundaries[boundary % boundaries.len()];
        let mut reader = BufReader::new(EofSpinGuard::new(wire[..cut].to_vec()));
        let error = chunked_events(&mut reader).unwrap_err();
        prop_assert_eq!(error.to_string(), LOCAL_STREAM_TRUNCATED);
    }

    /// A `Content-Length` body cut short ends with the same error as a chunked
    /// one, wherever the cut lands.
    #[test]
    fn fixed_length_reader_fails_on_a_truncated_body(
        fixture in 0..OPENAI_FIXTURES.len(),
        cut in any::<usize>(),
    ) {
        let body = OPENAI_FIXTURES[fixture].as_bytes();
        let cut = cut % body.len();
        let mut reader = BufReader::new(EofSpinGuard::new(body[..cut].to_vec()));
        let result = framed_events(&mut reader, &content_length_headers(body.len()));
        prop_assert!(result.is_err(), "truncated at {} of {} finished cleanly", cut, body.len());
        prop_assert_eq!(result.unwrap_err().to_string(), LOCAL_STREAM_TRUNCATED);
    }

    /// Only an end-of-stream is reported as the engine closing the connection.
    /// A stream that stalls until the read times out, in either framing and
    /// wherever the stall lands, fails with the timeout and without the
    /// truncation message.
    #[test]
    fn a_stalled_stream_is_not_reported_as_a_closed_one(
        fixture in 0..OPENAI_FIXTURES.len(),
        offsets in prop::collection::vec(any::<usize>(), 0..32),
        cut in any::<usize>(),
    ) {
        let body = OPENAI_FIXTURES[fixture].as_bytes();
        let (wire, _) = chunk_encode(body, &offsets);
        // Stall anywhere before the terminating chunk's trailer, whose read
        // error the chunked reader deliberately ignores.
        let chunked_cut = cut % (wire.len() - "\r\n".len());
        let fixed_cut = cut % body.len();
        for (headers, bytes) in [
            (CHUNKED_HEADERS.to_owned(), wire[..chunked_cut].to_vec()),
            (content_length_headers(body.len()), body[..fixed_cut].to_vec()),
        ] {
            let mut reader = BufReader::new(StallsAfter(Cursor::new(bytes)));
            let error = framed_events(&mut reader, &headers)
                .expect_err("a stalled stream is not a success");
            let timed_out = error.chain().any(|cause| {
                cause
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|io| io.kind() == ErrorKind::TimedOut)
            });
            prop_assert!(timed_out, "lost the timeout: {:#}", error);
            prop_assert!(
                !format!("{error:#}").contains(LOCAL_STREAM_TRUNCATED),
                "a stall was reported as a closed connection: {:#}",
                error
            );
        }
    }

    /// A transient `Interrupted` read is retried, not surfaced as a failed
    /// stream, for both body framings.
    ///
    /// The close-delimited half covers this module's own retry. The chunked
    /// half relies on the retry inside std's `read_line`/`read_exact`, so it
    /// cannot fail if this module's retry is removed; it pins that the chunked
    /// reader keeps using those rather than a bare `read`.
    #[test]
    fn stream_readers_retry_interrupted_reads(
        fixture in 0..OPENAI_FIXTURES.len(),
        every in 2usize..8,
        max_read in 1usize..64,
        offsets in prop::collection::vec(any::<usize>(), 0..16),
    ) {
        let body = OPENAI_FIXTURES[fixture].as_bytes();
        let whole = events_for_whole_body(body);

        let mut chunked =
            BufReader::new(InterruptingReader::new(chunk_encode(body, &offsets).0, every, max_read));
        prop_assert_eq!(&chunked_events(&mut chunked).unwrap(), &whole);

        let mut close_delimited = InterruptingReader::new(body.to_vec(), every, max_read);
        let result = close_delimited_events(&mut close_delimited);
        prop_assert!(result.is_ok(), "close-delimited read failed: {:#}", result.unwrap_err());
        prop_assert_eq!(result.unwrap(), whole);
    }
}

/// The refusal bodies a non-200 carries, as the unit tests already use them:
/// the context-overflow body `providers.rs` serves, the plain refusal beside
/// it, and one with 2-, 3- and 4-byte UTF-8 sequences so a cap cut or a
/// truncation can land inside a character. None contains a CRLF, so chunk
/// framing in a result is framing that leaked rather than payload.
const REFUSAL_FIXTURES: &[&str] = &[
    r#"{"error":{"code":400,"message":"request (53820 tokens) exceeds the available context size (32768 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":53820,"n_ctx":32768}}"#,
    r#"{"error":{"message":"model not loaded"}}"#,
    "{\"error\":{\"message\":\"caf\u{e9} \u{6f22}\u{5b57} \u{1f680} refus\u{e9}\"}}",
];

const CHUNKED_REFUSAL_HEADERS: &str =
    "HTTP/1.1 400 Bad Request\r\nTransfer-Encoding: chunked\r\n\r\n";
const CLOSE_DELIMITED_REFUSAL_HEADERS: &str =
    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\r\n";

proptest! {
    #![proptest_config(ProptestConfig::with_cases(proptest_cases(256)))]

    /// Chunked transfer coding is transparent to the refusal reader too: any
    /// chunk layout of a body under the cap de-frames back to exactly the
    /// body, with no size line, extension or CRLF left in the text the user
    /// reads. The unit tests pin one hand-written layout; this pins every
    /// layout the generator reaches.
    #[test]
    fn refusal_reader_is_chunk_layout_invariant(
        fixture in 0..REFUSAL_FIXTURES.len(),
        offsets in prop::collection::vec(any::<usize>(), 0..32),
    ) {
        let body = REFUSAL_FIXTURES[fixture];
        prop_assert!(
            (body.len() as u64) < LOCAL_REFUSAL_BODY_CAP,
            "a fixture at or over the cap would be cut, not de-framed"
        );
        let (wire, _) = chunk_encode(body.as_bytes(), &offsets);
        let mut reader = BufReader::new(EofSpinGuard::new(wire));
        prop_assert_eq!(read_refusal_body(&mut reader, CHUNKED_REFUSAL_HEADERS), body);
    }

    /// Whatever the framing, however the body is chunked and wherever the
    /// engine stops sending, the refusal reader returns a prefix of what the
    /// engine meant to send, never more than the cap, never a replacement
    /// character from a cut mid-sequence, and never spinning at end-of-stream.
    /// The repeat count takes the body past the cap for part of the range, so
    /// the bound and the prefix property are tested together rather than on
    /// disjoint inputs.
    #[test]
    fn refusal_reader_returns_a_bounded_prefix_whatever_the_framing(
        fixture in 0..REFUSAL_FIXTURES.len(),
        repeats in 1usize..40,
        offsets in prop::collection::vec(any::<usize>(), 0..32),
        cut in any::<usize>(),
        chunked in any::<bool>(),
    ) {
        let body = REFUSAL_FIXTURES[fixture].repeat(repeats);
        let (wire, headers) = if chunked {
            (chunk_encode(body.as_bytes(), &offsets).0, CHUNKED_REFUSAL_HEADERS)
        } else {
            (body.as_bytes().to_vec(), CLOSE_DELIMITED_REFUSAL_HEADERS)
        };
        let cut = cut % (wire.len() + 1);
        let mut reader = BufReader::new(EofSpinGuard::new(wire[..cut].to_vec()));
        let kept = read_refusal_body(&mut reader, headers);
        prop_assert!(
            kept.len() as u64 <= LOCAL_REFUSAL_BODY_CAP,
            "{} bytes past the cap",
            kept.len()
        );
        prop_assert!(
            body.starts_with(kept.as_str()),
            "the reader invented bytes the engine did not send: {:?}",
            kept
        );
        prop_assert!(
            !kept.contains('\u{fffd}'),
            "a cut mid-character reached the message: {:?}",
            kept
        );
    }
}

/// Shrunk reproducer: a chunked body that ends at a chunk boundary. Zero bytes
/// is the minimal case (the engine closed the connection right after sending
/// the response headers); one complete chunk and then EOF is the realistic one.
#[test]
fn chunked_reader_returns_an_error_at_eof_on_a_chunk_boundary() {
    for wire in [
        Vec::new(),
        b"33\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"chunk\"}}]}\n\n\r\n".to_vec(),
    ] {
        let mut reader = BufReader::new(EofSpinGuard::new(wire));
        let error = chunked_events(&mut reader).expect_err("a truncated stream is not a success");
        assert_eq!(error.to_string(), LOCAL_STREAM_TRUNCATED);
    }
}

/// Shrunk reproducer: one `Interrupted` before any data must be retried, not
/// fail the whole close-delimited stream.
#[test]
fn close_delimited_reader_retries_one_interrupted_read() {
    let body = OPENAI_FIXTURES[0].as_bytes();
    // Only the first read is interrupted.
    let mut reader = InterruptingReader::new(body.to_vec(), usize::MAX, usize::MAX);
    let events = close_delimited_events(&mut reader).expect("Interrupted must be retried");
    assert_eq!(events, events_for_whole_body(body));
}
