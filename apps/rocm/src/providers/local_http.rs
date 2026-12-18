// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The local provider's hand-rolled HTTP/1.1 transport: a blocking JSON POST
//! ([`post_json_to_local_endpoint`]) and a streamed POST that feeds an SSE
//! emitter in whichever body framing the engine answers with
//! ([`stream_json_from_local_endpoint`]: chunked, `Content-Length`, or
//! close-delimited), plus the `http://` endpoint parser both rely on.
//!
//! The streamed path decodes into the OpenAI-format emitter, so this module
//! reads `OpenAiSseEmitter`; that is the only edge back into `providers`
//! besides its shared types.
//!
//! Both posts answer a non-200 with the engine's own body alongside the status
//! line ([`local_endpoint_refusal`]), and both take that body through the same
//! [`read_refusal_body`], so chunk framing is stripped and the text is capped at
//! 4 KiB (`LOCAL_REFUSAL_BODY_CAP`) whichever funnel the caller came down, and
//! neither funnel shows wire detail the other hides. The transport does not
//! interpret it beyond that: a context overflow and any other refusal leave here
//! in the same shape, and `providers.rs` decides which of them is worth rewriting.

use super::wire::OpenAiSseEmitter;
use super::{ProviderStreamEvent, SseBytesEmitter};
use anyhow::{Context, Result, bail};
use rocm_core::{
    connect_tcp_stream, format_host_port, read_http_response_bounded_bytes, write_all_tcp_stream,
};
use std::io::{BufRead, BufReader, Read};
use std::time::Duration;

pub(super) fn post_json_to_local_endpoint(
    endpoint_url: &str,
    path: &str,
    body: &serde_json::Value,
    endpoint_api_key: Option<&str>,
    timeout: Duration,
) -> Result<serde_json::Value> {
    let body =
        post_json_to_local_endpoint_body(endpoint_url, path, body, endpoint_api_key, timeout)?;
    serde_json::from_str(body.trim()).context("failed to parse local provider chat JSON")
}

/// `Authorization: Bearer` request-header line for a protected local endpoint, or
/// an empty string for an unauthenticated (loopback) one.
fn local_bearer_header(endpoint_api_key: Option<&str>) -> String {
    match endpoint_api_key {
        Some(key) => format!("Authorization: Bearer {key}\r\n"),
        None => String::new(),
    }
}

fn post_json_to_local_endpoint_body(
    endpoint_url: &str,
    path: &str,
    body: &serde_json::Value,
    endpoint_api_key: Option<&str>,
    timeout: Duration,
) -> Result<String> {
    let (host, port) = parse_http_endpoint(endpoint_url)
        .with_context(|| format!("unsupported local endpoint URL `{endpoint_url}`"))?;
    let body = serde_json::to_string(body).context("failed to serialize chat request")?;
    let deadline = std::time::Instant::now() + timeout;
    let mut stream = connect_tcp_stream(&host, port, timeout)?;
    let host_header = format_host_port(&host, port);
    let auth_header = local_bearer_header(endpoint_api_key);
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth_header}Connection: close\r\n\r\n{}",
        body.len(),
        body
    );
    write_all_tcp_stream(&mut stream, request.as_bytes())
        .context("failed to write local provider chat request")?;

    // Raw bytes, not `read_http_response_bounded`'s string. That convenience
    // lossily decodes the *whole* wire buffer in one pass, framing included,
    // and a chunk-size line sits between a split character's lead byte and its
    // continuation bytes — so each half decodes as its own invalid sequence and
    // becomes U+FFFD before anything here can de-frame. The body is therefore
    // split out and de-framed first and converted afterwards, which keeps
    // [`read_refusal_body`] the only place refusal text is ever decoded, and
    // keeps the character-boundary guarantee it is tested for true of the
    // buffered funnel too (ROCMAI-1407).
    let response = read_http_response_bounded_bytes(&mut stream, deadline)
        .context("failed to read local provider chat response")?;
    let header_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .context("local provider response was missing HTTP body")?;
    // Headers are ASCII by the HTTP spec, so decoding just that slice is safe
    // — the same argument `http_response_is_complete` makes for parsing them.
    let headers = String::from_utf8_lossy(&response[..header_end]).into_owned();
    let body = &response[header_end + 4..];
    let status_line = headers.lines().next().unwrap_or_default();
    if !status_line.contains(" 200 ") {
        // `body` here has already been read whole, but it is still raw wire
        // bytes: `read_http_response_bounded_bytes` judges a chunked response
        // complete once it ends with the terminal chunk marker and returns
        // what it accumulated, chunk-size lines and CRLFs included — it never
        // de-frames. Handed straight to the refusal, that framing would land
        // inside the sentence the user reads, and a size line falling between
        // `"type":` and its value would stop `explain_chat_error` recognising
        // an overflow at all. [`read_refusal_body`] is the streamed path's
        // reader and works over any `BufRead`, so routing this body through it
        // de-frames and caps both funnels identically (AGENTS.md §3) rather
        // than only the streamed one.
        //
        // The cap bounds what reaches the user and the log, not what is read
        // off the socket: that read is `rocm-core`'s shared bounded reader and
        // its only bound is this call's deadline, which was equally true of
        // this path before the body was shown at all.
        let refusal_body = read_refusal_body(&mut std::io::Cursor::new(body), &headers);
        let refusal = local_endpoint_refusal(status_line, &refusal_body);
        bail!("{refusal}");
    }
    // The 200 branch is deliberately left on the lossy whole-buffer decode the
    // refusal branch above just moved off, and it is the same latent defect:
    // a chunked 200 would carry its size lines into this string. It is not
    // taken here because a success body is a completion, which
    // `read_refusal_body`'s 4 KiB cap would truncate, so de-framing it needs a
    // reader this change does not add — and the behaviour is unchanged by
    // ROCMAI-1407 rather than introduced by it. Nothing is known to reach it:
    // every engine this funnel talks to answers a 200 with `Content-Length`,
    // and a chunked one would fail the caller's JSON parse rather than
    // mis-render. `net.rs`'s `http_get_with_auth`/`http_post_json_with_auth`
    // are the same shape; the hazard is written up on
    // `read_http_response_bounded` there for whoever takes them.
    Ok(String::from_utf8_lossy(body).into_owned())
}

/// What a local endpoint's refusal says, in the shape the remote provider path
/// already uses (`providers.rs`): the status line, then the body the engine
/// sent with it. Without the body a context overflow is indistinguishable from
/// any other 400 (ROCMAI-1407).
fn local_endpoint_refusal(status_line: &str, body: &str) -> String {
    let body = body.trim();
    if body.is_empty() {
        format!("local provider returned {status_line}")
    } else {
        format!("local provider returned {status_line}: {body}")
    }
}

/// How much of a refusal body either funnel shows. A JSON error from any of
/// the engines is far smaller than this; the cap is what stops an endpoint
/// that answers a non-200 with an unbounded body from holding the streamed
/// error open, and what bounds the text the buffered one puts in front of the
/// user and in the log.
const LOCAL_REFUSAL_BODY_CAP: u64 = 4096;

/// Whatever of a refusal body is available, up to [`LOCAL_REFUSAL_BODY_CAP`]
/// bytes, cut back to a character boundary.
///
/// Both funnels read through this, over whatever `BufRead` each has: the
/// streamed path passes the socket reader, with only the headers consumed so
/// far; the buffered path passes a cursor over the body
/// `read_http_response_bounded_bytes` already returned, which is raw wire bytes
/// and no more de-framed than the socket's — and, because that reader hands
/// back bytes rather than a lossily decoded string, still carries whatever
/// multi-byte characters the engine sent intact for the boundary-safe cut
/// below.
///
/// `headers` chooses the framing the same way [`read_sse_body`] does for a
/// 200: an engine that answers a non-200 with `Transfer-Encoding: chunked` is
/// de-framed, because its chunk-size lines are wire detail and would otherwise
/// reach the user inside the error text. Any other framing — a
/// `Content-Length`, or a body the connection close ends — is read flat, which
/// is the same thing for a body that fits in one read.
///
/// Best effort on purpose. On the streamed path the request asked for
/// `Connection: close`, so the body normally arrives straight behind the
/// headers and the close ends the read. Anything else — a read timeout (the
/// socket carries one), a short read, an engine that keeps the connection
/// open, a chunk size this cannot parse — just ends the body early and the
/// status line still reports the refusal: a clean 400 must not become a hang
/// or a different error because the engine framed its body in a way this does
/// not follow. The same tolerance serves the buffered path, where a cursor
/// over an already-read body simply ends at its last byte.
fn read_refusal_body<R: BufRead>(reader: &mut R, headers: &str) -> String {
    let chunked = header_value(headers, "Transfer-Encoding")
        .is_some_and(|value| value.to_ascii_lowercase().contains("chunked"));
    let mut buffer = Vec::new();
    if chunked {
        read_chunked_refusal_bytes(reader, &mut buffer);
    } else {
        // The error is deliberately dropped: `read_to_end` keeps the bytes it
        // did read, and a partial body is more use than none.
        let _ = reader
            .by_ref()
            .take(LOCAL_REFUSAL_BODY_CAP)
            .read_to_end(&mut buffer);
    }
    // The cap counts bytes, so it can fall inside a multi-byte character — as
    // can an engine that stops sending part-way through one. Converting that
    // half character lossily would end the refusal the user reads with a
    // replacement character, so drop it instead. `error_len() == None` is
    // std's own name for input that ran out mid-sequence, which is what tells
    // a cut apart from bytes the engine sent that are malformed in their own
    // right; those stay lossy, since nothing here can recover them.
    if let Err(error) = std::str::from_utf8(&buffer)
        && error.error_len().is_none()
    {
        buffer.truncate(error.valid_up_to());
    }
    String::from_utf8_lossy(&buffer).into_owned()
}

/// How many blank lines the chunk framing may carry before the loop gives up.
///
/// A blank line is framing, not payload, so it does not grow the buffer the
/// cap counts — and the cap is a byte count, so a run of them is bounded by
/// the socket's read timeout rather than by [`LOCAL_REFUSAL_BODY_CAP`]. A
/// buggy engine that streams blank lines would therefore hold a decided
/// refusal open for the whole timeout. A handful is enough for the stray
/// terminator a lenient framing leaves behind, which is all the `continue`
/// below was ever for.
const MAX_BLANK_CHUNK_LINES: u32 = 8;

/// Append a chunked refusal body's payload bytes to `buffer`, stopping at
/// [`LOCAL_REFUSAL_BODY_CAP`].
///
/// Unlike [`read_chunked_sse_body`], which fails the turn when the framing
/// breaks, every exit here is a plain return: the refusal is already decided
/// and whatever was de-framed before the break is more use to the reader than
/// an error that replaces the status line. A chunk the cap cuts short ends the
/// loop too — the bytes behind it can no longer be told from a size line — and
/// so does a run of more than [`MAX_BLANK_CHUNK_LINES`] blank lines, which the
/// cap alone cannot bound.
fn read_chunked_refusal_bytes<R: BufRead>(reader: &mut R, buffer: &mut Vec<u8>) {
    let mut blank_lines = 0_u32;
    loop {
        let remaining = LOCAL_REFUSAL_BODY_CAP.saturating_sub(buffer.len() as u64);
        if remaining == 0 {
            return;
        }
        let mut size_line = String::new();
        if !matches!(reader.read_line(&mut size_line), Ok(read) if read > 0) {
            return;
        }
        let size_text = size_line.trim();
        if size_text.is_empty() {
            blank_lines += 1;
            if blank_lines > MAX_BLANK_CHUNK_LINES {
                return;
            }
            continue;
        }
        // A chunk extension (`1f;name=value`) is framing, not payload.
        let Some(size) = size_text
            .split(';')
            .next()
            .and_then(|text| usize::from_str_radix(text.trim(), 16).ok())
        else {
            return;
        };
        if size == 0 {
            return;
        }
        let wanted = (size as u64).min(remaining);
        let before = buffer.len() as u64;
        let _ = reader.by_ref().take(wanted).read_to_end(buffer);
        if buffer.len() as u64 - before != wanted || wanted < size as u64 {
            return;
        }
        let mut terminator = [0_u8; 2];
        if reader.read_exact(&mut terminator).is_err() {
            return;
        }
    }
}

pub(super) fn stream_json_from_local_endpoint(
    endpoint_url: &str,
    path: &str,
    body: &serde_json::Value,
    endpoint_api_key: Option<&str>,
    timeout: Duration,
    on_event: &mut dyn FnMut(ProviderStreamEvent) -> Result<()>,
) -> Result<()> {
    let (host, port) = parse_http_endpoint(endpoint_url)
        .with_context(|| format!("unsupported local endpoint URL `{endpoint_url}`"))?;
    let body = serde_json::to_string(body).context("failed to serialize chat request")?;
    let mut stream = connect_tcp_stream(&host, port, timeout)?;
    let host_header = format_host_port(&host, port);
    let auth_header = local_bearer_header(endpoint_api_key);
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth_header}Connection: close\r\n\r\n{}",
        body.len(),
        body
    );
    write_all_tcp_stream(&mut stream, request.as_bytes())
        .context("failed to write local provider chat request")?;

    let mut reader = BufReader::new(stream);
    let mut headers = String::new();
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .context("failed to read local provider response headers")?;
        if read == 0 {
            bail!("local provider response ended before headers completed");
        }
        headers.push_str(&line);
        if line == "\r\n" || line == "\n" {
            break;
        }
    }
    let status_line = headers.lines().next().unwrap_or_default();
    if !status_line.contains(" 200 ") {
        let body = read_refusal_body(&mut reader, &headers);
        let refusal = local_endpoint_refusal(status_line, &body);
        bail!("{refusal}");
    }

    let mut emitter = OpenAiSseEmitter::new(on_event);
    read_sse_body(&mut reader, &headers, &mut emitter)?;
    emitter.finish()
}

/// Read a streamed response body in whichever framing `headers` declare:
/// chunked, `Content-Length`, or delimited by the connection closing.
fn read_sse_body<R: BufRead>(
    reader: &mut R,
    headers: &str,
    emitter: &mut OpenAiSseEmitter<'_>,
) -> Result<()> {
    let chunked = header_value(headers, "Transfer-Encoding")
        .is_some_and(|value| value.to_ascii_lowercase().contains("chunked"));
    let content_length = header_value(headers, "Content-Length")
        .and_then(|value| value.trim().parse::<usize>().ok());
    if chunked {
        read_chunked_sse_body(reader, emitter)
    } else if let Some(length) = content_length {
        read_fixed_sse_body(reader, length, emitter).map_err(body_truncated_at_eof)
    } else {
        // For this framing the connection closing *is* the end of the body, so
        // end-of-stream is success here and the transport cannot tell a
        // finished answer from one cut off mid-way. That asymmetry with the
        // two framings above is deliberate: the only signal left is whether
        // `data: [DONE]` arrived, and `OpenAiSseEmitter::finish` does not
        // require it for any framing today. Making it required is a protocol
        // policy for every engine, not a transport fix.
        read_close_delimited_sse_body(reader, emitter)
    }
}

fn header_value(headers: &str, name: &str) -> Option<String> {
    headers.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case(name)
            .then(|| value.trim().to_owned())
    })
}

fn read_fixed_sse_body<R: Read>(
    reader: &mut R,
    mut remaining: usize,
    emitter: &mut OpenAiSseEmitter<'_>,
) -> Result<()> {
    let mut buffer = [0_u8; 1024];
    while remaining > 0 {
        let read_len = remaining.min(buffer.len());
        reader
            .read_exact(&mut buffer[..read_len])
            .context("failed to read local provider SSE body")?;
        emitter.push_bytes(&buffer[..read_len])?;
        remaining -= read_len;
    }
    Ok(())
}

fn read_close_delimited_sse_body<R: Read>(
    reader: &mut R,
    emitter: &mut OpenAiSseEmitter<'_>,
) -> Result<()> {
    let mut buffer = [0_u8; 1024];
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(read) => read,
            // A signal delivered to this thread aborts the socket read with
            // `EINTR`, and Linux never restarts a read that has a receive
            // timeout set (see signal(7)), which this socket has. Nothing is
            // wrong with the connection, so read again. (`read_line` and
            // `read_exact`, used by the other body framings, retry internally;
            // a bare `read` does not.)
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error).context("failed to read local provider SSE body"),
        };
        emitter.push_bytes(&buffer[..read])?;
    }
}

pub(super) const LOCAL_STREAM_TRUNCATED: &str = "local provider closed the connection before the streamed response finished; \
     the response is incomplete";

/// Report an end-of-stream before a body's declared end — inside a chunk (its
/// size line, data or CRLF) or short of its `Content-Length` — the same way as
/// one between chunks: either way the engine went away mid-answer. Any other
/// error (a read timeout, a reset connection, a malformed line) passes through
/// unchanged, so it is not mislabelled as the engine closing the connection.
fn body_truncated_at_eof(error: anyhow::Error) -> anyhow::Error {
    let at_eof = error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::UnexpectedEof)
    });
    if at_eof {
        error.context(LOCAL_STREAM_TRUNCATED)
    } else {
        error
    }
}

fn read_chunked_sse_body<R: BufRead>(
    reader: &mut R,
    emitter: &mut OpenAiSseEmitter<'_>,
) -> Result<()> {
    loop {
        let mut size_line = String::new();
        let read = reader
            .read_line(&mut size_line)
            .context("failed to read local provider chunk size")?;
        // `Ok(0)` is end-of-stream, not a blank line: the engine closed the
        // connection (it crashed, was killed, or was stopped) before sending the
        // terminating zero-length chunk. Reading again would return `Ok(0)`
        // immediately, forever.
        if read == 0 {
            bail!("{LOCAL_STREAM_TRUNCATED}");
        }
        if size_line.trim().is_empty() {
            continue;
        }
        let size_text = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or_default()
            .trim();
        let size = usize::from_str_radix(size_text, 16)
            .with_context(|| format!("invalid local provider chunk size `{size_text}`"))?;
        if size == 0 {
            // The zero chunk's own CRLF (or a trailer line). Its read result is
            // deliberately ignored: every event, `[DONE]` included, has been
            // delivered by now, so an engine that closes or stalls here has
            // still sent a complete answer, and failing would discard it.
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        read_fixed_sse_body(reader, size, emitter).map_err(body_truncated_at_eof)?;
        let mut crlf = [0_u8; 2];
        reader
            .read_exact(&mut crlf)
            .context("failed to read local provider chunk terminator")
            .map_err(body_truncated_at_eof)?;
        if crlf != *b"\r\n" {
            bail!("invalid local provider chunk terminator");
        }
    }
    Ok(())
}

fn parse_http_endpoint(endpoint_url: &str) -> Option<(String, u16)> {
    let without_scheme = endpoint_url.trim().strip_prefix("http://")?;
    let authority = without_scheme.split('/').next()?.trim();
    if authority.is_empty() {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = rest[..end].to_owned();
        let port = rest[end + 1..].strip_prefix(':')?.parse().ok()?;
        return Some((host, port));
    }
    let (host, port) = authority.rsplit_once(':')?;
    Some((host.to_owned(), port.parse().ok()?))
}

#[cfg(test)]
mod proptests;

#[cfg(test)]
mod tests {
    use super::proptests::StallsAfter;
    use super::*;
    use std::io::Cursor;

    /// The framing a local engine actually uses for a refusal: a body the
    /// `Connection: close` ends. Written out rather than built from
    /// `header_value`'s input so a test cannot agree with the parser by
    /// construction.
    const CLOSE_DELIMITED_REFUSAL_HEADERS: &str =
        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\r\n";

    /// A non-200 answered with `Transfer-Encoding: chunked` is de-framed, not
    /// read flat. Read flat, the chunk-size lines and their CRLFs land inside
    /// the error text the user reads and the log keeps — `25\r\n{"error"...`
    /// — which is exactly the wire detail ROCMAI-1407 exists to remove. The
    /// 200 path has branched on this framing since it was written
    /// (`read_sse_body`); the refusal path did not.
    #[test]
    fn a_chunked_refusal_body_is_de_framed_rather_than_read_flat() {
        let headers = "HTTP/1.1 400 Bad Request\r\nTransfer-Encoding: chunked\r\n\r\n";
        let body = r#"{"error":{"message":"model not loaded"}}"#;
        // Two chunks, the second carrying a chunk extension, then the
        // terminating zero chunk and its trailer line.
        let (first, second) = body.split_at(17);
        let wire = format!(
            "{:x}\r\n{first}\r\n{:x};name=value\r\n{second}\r\n0\r\n\r\n",
            first.len(),
            second.len()
        );

        let de_framed = read_refusal_body(&mut Cursor::new(wire.into_bytes()), headers);
        assert_eq!(de_framed, body);
        for framing in ["\r\n", "name=value", &format!("{:x}", first.len())] {
            assert!(
                !de_framed.contains(framing),
                "chunk framing `{framing}` reached the message: {de_framed}"
            );
        }
    }

    /// The 4 KiB cap bounds the de-framed path too, not only the flat one.
    /// Every other chunked test here sends a body far under the cap, so until
    /// this one existed `read_chunked_refusal_bytes`'s own `remaining` check
    /// could be disabled without a single test noticing — the cap tests that
    /// did exist all went down the `Content-Length` branch. The expected
    /// length is the constant rather than a literal because the point is that
    /// the two branches agree on wherever the cap sits; `providers.rs`'s
    /// `a_streamed_refusal_carries_the_engines_body_and_an_overflow_is_explained`
    /// pins the value itself.
    #[test]
    fn a_chunked_refusal_body_over_the_cap_is_cut_at_it() {
        let headers = "HTTP/1.1 400 Bad Request\r\nTransfer-Encoding: chunked\r\n\r\n";
        let cap = LOCAL_REFUSAL_BODY_CAP as usize;
        // Five 1,000-byte chunks: over the cap, and no single chunk reaches it,
        // so the loop has to be counting across chunks rather than per chunk.
        let chunk = "o".repeat(1000);
        assert!(
            5 * chunk.len() > cap,
            "the five chunks must together exceed the cap, or this test pins nothing"
        );
        let framed = format!("{:x}\r\n{chunk}\r\n", chunk.len());
        let wire = format!("{}0\r\n\r\n", framed.repeat(5));

        let kept = read_refusal_body(&mut Cursor::new(wire.into_bytes()), headers);
        assert_eq!(
            kept.len(),
            cap,
            "a chunked body of 5,000 bytes must stop at the cap"
        );
        assert_eq!(kept, "o".repeat(cap));
    }

    /// A blank line in the chunk framing costs a read without growing the
    /// buffer, so the byte cap cannot bound a run of them — only the socket's
    /// read timeout could, which means a buggy engine streaming blank lines
    /// holds an already-decided refusal open for the whole timeout. The loop
    /// gives up after [`MAX_BLANK_CHUNK_LINES`] instead; what arrives after
    /// that is lost, which is the same best-effort trade every other exit in
    /// this reader makes.
    #[test]
    fn a_run_of_blank_chunk_lines_ends_the_body_rather_than_reading_on() {
        let headers = "HTTP/1.1 400 Bad Request\r\nTransfer-Encoding: chunked\r\n\r\n";
        // The two counts below are literals, not `MAX_BLANK_CHUNK_LINES ± 1`:
        // a test that builds its own input out of the constant it pins holds
        // for every value of that constant, so it could not fail if the bound
        // were lifted. This guard is what keeps them honest instead, and it
        // fails loudly rather than silently if the allowance is ever retuned.
        assert_eq!(
            MAX_BLANK_CHUNK_LINES, 8,
            "the 8 and 9 below are written for an allowance of 8"
        );

        let wire = format!("{}5\r\nhello\r\n0\r\n\r\n", "\r\n".repeat(9));
        assert_eq!(
            read_refusal_body(&mut Cursor::new(wire.into_bytes()), headers),
            "",
            "the reader must give up rather than read past nine blank lines"
        );

        // The allowance itself still passes: a lenient framing that leaves a
        // stray terminator behind is tolerated, which is what the `continue`
        // is for.
        let tolerated = format!("{}5\r\nhello\r\n0\r\n\r\n", "\r\n".repeat(8));
        assert_eq!(
            read_refusal_body(&mut Cursor::new(tolerated.into_bytes()), headers),
            "hello"
        );
    }

    /// A chunked refusal the engine abandons mid-chunk still reports what was
    /// de-framed, the same as the close-delimited case above: the refusal is
    /// already decided, so a broken frame must not replace the status line
    /// with a transport error.
    #[test]
    fn a_chunked_refusal_body_cut_mid_chunk_reports_what_arrived() {
        let headers = "HTTP/1.1 400 Bad Request\r\nTransfer-Encoding: chunked\r\n\r\n";
        // A complete 9-byte chunk, then a chunk that announces 0xff bytes and
        // delivers ten before the engine stops answering.
        let wire = "9\r\n{\"error\":\r\nff\r\n{\"message\"";
        assert_eq!(
            read_refusal_body(
                &mut BufReader::new(StallsAfter(Cursor::new(wire.as_bytes().to_vec()))),
                headers
            ),
            r#"{"error":{"message""#
        );
    }

    #[test]
    fn local_provider_endpoint_parser_supports_ipv6_loopback() {
        assert_eq!(
            parse_http_endpoint("http://[::1]:11435/v1"),
            Some(("::1".to_owned(), 11435))
        );
    }

    /// A refusal body that never finishes arriving still reports the refusal,
    /// with whatever did arrive. The socket carries a read timeout, so an
    /// engine that sends half a body and then stops fails the read rather than
    /// ending it; returning that error instead would replace a clean 400 with
    /// a transport error, and waiting for the rest would turn it into a hang.
    /// Driving this over a real socket would cost the full 30-second timeout,
    /// so the reader is given what a timed-out socket gives it — the property
    /// tests' `StallsAfter`, which models that exact condition. Which error
    /// kind a platform reports for it does not matter here: this reader
    /// discards the error and keeps the bytes (ROCMAI-1407).
    #[test]
    fn a_refusal_body_that_stops_part_way_through_reports_what_arrived() {
        let partial = read_refusal_body(
            &mut BufReader::new(StallsAfter(Cursor::new(
                br#"{"error":{"message":"model not"#.to_vec(),
            ))),
            CLOSE_DELIMITED_REFUSAL_HEADERS,
        );
        assert_eq!(partial, r#"{"error":{"message":"model not"#);
        assert_eq!(
            local_endpoint_refusal("HTTP/1.1 400 Bad Request", &partial),
            r#"local provider returned HTTP/1.1 400 Bad Request: {"error":{"message":"model not"#
        );
    }

    /// The cap counts bytes, so it can fall inside a multi-byte character. The
    /// body is cut back to a character boundary rather than converted lossily,
    /// which would end the refusal the user reads with a replacement
    /// character at exactly the boundary a non-ASCII engine error reaches
    /// (ROCMAI-1407). The cap's own value is pinned by
    /// `a_streamed_refusal_carries_the_engines_body_and_an_overflow_is_explained`
    /// in `providers.rs`; this reads the constant instead, so every way a
    /// 4-byte character can straddle the cut stays covered wherever the cap
    /// sits. A body that fits is not touched, so the trim cannot fire on one
    /// the engine sent whole.
    #[test]
    fn a_refusal_body_is_cut_on_a_character_boundary() {
        let whole = "{\"error\":{\"message\":\"caf\u{e9} \u{6f22}\u{5b57} \u{1f680}\"}}";
        assert_eq!(
            read_refusal_body(
                &mut Cursor::new(whole.as_bytes().to_vec()),
                CLOSE_DELIMITED_REFUSAL_HEADERS
            ),
            whole
        );

        let cap = LOCAL_REFUSAL_BODY_CAP as usize;
        for inside in 1..=4 {
            // `\u{1f680}` is four bytes, `inside` of them before the cut.
            let filler = "o".repeat(cap - inside);
            let body = format!("{filler}\u{1f680} past the cap");
            let kept = read_refusal_body(
                &mut Cursor::new(body.into_bytes()),
                CLOSE_DELIMITED_REFUSAL_HEADERS,
            );
            assert!(
                !kept.contains('\u{fffd}'),
                "a character cut after {inside} of its four bytes reached the message as a \
                 replacement character ({} bytes kept)",
                kept.len()
            );
            let expected = if inside == 4 {
                format!("{filler}\u{1f680}")
            } else {
                filler
            };
            assert_eq!(
                kept.len(),
                expected.len(),
                "wrong cut with {inside} of four bytes inside the cap"
            );
            assert_eq!(kept, expected);
        }
    }
}
