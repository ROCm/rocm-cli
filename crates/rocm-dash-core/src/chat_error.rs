// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The plain-language rewrite of a chat backend's context-overflow refusal.
//! Pure: a decision over an error string, no I/O.
//!
//! Two front ends show that refusal — the `rocm` CLI's chat funnels in
//! `providers.rs` and the dashboard's Chat tab — and both have to say the same
//! thing. They did not: the Chat tab explained the overflow in a sentence
//! while `rocm chat --prompt` printed the engine's status line and nothing
//! else, so the same refusal was actionable in one front end and unreadable in
//! the other (ROCMAI-1407). The rule therefore lives here, in the leaf crate
//! both already depend on, as one copy with one set of tests.

/// The engine's own error type for a request larger than the context window
/// the model was loaded with, as it appears in the refusal body's `"type"`.
const CONTEXT_OVERFLOW_TYPE: &str = "exceed_context_size_error";

/// The clause [`context_overflow_message`] opens with, before the optional
/// token counts.
///
/// Public because a caller that length-caps untrusted provider text has to be
/// able to tell this rewrite apart from the engine's own body — see
/// [`is_context_overflow_message`].
pub const CONTEXT_OVERFLOW_OPENING: &str = "This request is larger than the model's context window";

/// Whether `text` is a whole message [`context_overflow_message`] produced.
///
/// For one caller only: `rocm serve`'s smoke-test summary caps the failure
/// reason it shows, because everything else that reaches it is engine-written
/// and untrusted. This rewrite is neither — the only parts of it that vary are
/// two thousands-grouped token counts — and at 247 characters with real counts
/// it was over that 200-character cap, so the cut landed mid-word and took the
/// whole remedy clause with it. Recognising it is what lets the cap keep
/// applying to the text it was written for.
///
/// Anchored on both ends of the sentence rather than on the opening alone: an
/// engine body reaches that caller prefixed by `local provider returned …`, so
/// it cannot open with this clause, but a message that opens with it and was
/// then truncated or appended to by something between here and there is not
/// this rewrite either, and must still be capped.
#[must_use]
pub fn is_context_overflow_message(text: &str) -> bool {
    text.starts_with(CONTEXT_OVERFLOW_OPENING) && text.ends_with(CONTEXT_OVERFLOW_CLOSING)
}

/// The clause [`context_overflow_message`] ends with. Fixed: nothing after the
/// token counts varies.
const CONTEXT_OVERFLOW_CLOSING: &str =
    "Try a more specific question, or use a model served with a larger context.";

/// The plain-language form of a provider context-overflow error, or `None`
/// when `raw` is some other failure.
///
/// Matches on the provider's own error type rather than on the HTTP status:
/// a 400 covers many unrelated mistakes, and only this one has a cause the
/// user can act on. The match is anchored on the `"type"` key that carries
/// that type — see [`json_string_field_is`] — not on the type's name
/// appearing anywhere in the text. The token counts come out of the same
/// body; a body that omits them still gets the sentence, without the numbers.
///
/// The sentence does not blame a tool result: the body does not say whether
/// one was involved, and a small window (4,096 tokens, what Lemonade
/// auto-tuned on a Vega iGPU) is already full from the assistant's own
/// instructions and tool definitions before any tool runs. It names both
/// causes, so it is true for either.
pub fn context_overflow_message(raw: &str) -> Option<String> {
    if !json_string_field_is(raw, "type", CONTEXT_OVERFLOW_TYPE) {
        return None;
    }
    let counts = json_number_field(raw, "n_prompt_tokens")
        .zip(json_number_field(raw, "n_ctx"))
        .map(|(used, available)| {
            format!(
                " ({} of {} tokens)",
                group_thousands(used),
                group_thousands(available)
            )
        })
        .unwrap_or_default();
    Some(format!(
        "{CONTEXT_OVERFLOW_OPENING}{counts}. \
         The assistant's built-in instructions and any long ROCm check result \
         both count toward it. {CONTEXT_OVERFLOW_CLOSING}"
    ))
}

/// Whether `raw` carries `"<field>": "<value>"` — `field` as a JSON key and
/// `value` as that key's whole JSON string.
///
/// The anchoring is the point. A bare `raw.contains(value)` also fires on the
/// type's *name* echoed back inside unrelated prose — a 422 naming an
/// unrecognised request field, an engine quoting the field list it expected —
/// and the caller would then replace a possibly-informative error with a
/// confident explanation of an overflow that never happened, which is worse
/// for a reader than the raw text. Occurrences of the key are walked in order
/// until one matches, rather than only the first being looked at, because an
/// engine is free to wrap its error in an envelope carrying a `"type"` of its
/// own. The walk short-circuits on the first that does match — one is the
/// whole answer — so "tried" means tried until then, not all of them always.
///
/// Deliberately not a full parse, for the reason [`json_number_field`] gives:
/// the body arrives wrapped in the backend's own error prose, so there is no
/// single value to deserialize. The cost of that is a false negative on a
/// body shaped some other way, which only means the raw error is shown — the
/// same thing that happened before this rewrite existed.
fn json_string_field_is(raw: &str, field: &str, value: &str) -> bool {
    let key = format!("\"{field}\"");
    // `value`'s own closing quote is part of the needle, so a longer type
    // whose name starts with it (`exceed_context_size_error_v2`) is not a
    // match.
    let quoted = format!("\"{value}\"");
    raw.match_indices(&key).any(|(at, _)| {
        raw[at + key.len()..]
            .trim_start()
            .strip_prefix(':')
            .is_some_and(|after| after.trim_start().starts_with(&quoted))
    })
}

/// Read `"<field>": <integer>` out of a JSON fragment embedded in a longer
/// message. Deliberately not a full parse: the body arrives wrapped in the
/// backend's own error prose, so there is no single value to deserialize.
fn json_number_field(raw: &str, field: &str) -> Option<u64> {
    let needle = format!("\"{field}\"");
    let after = raw.split_once(&needle)?.1;
    let after = after.trim_start().strip_prefix(':')?.trim_start();
    let digits = after
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|digits| !digits.is_empty())?;
    digits.parse().ok()
}

/// `53820` → `53,820`. The counts are the point of the message, and an
/// ungrouped five-digit number next to another one is hard to compare at a
/// glance.
fn group_thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{context_overflow_message, is_context_overflow_message};

    /// The body a local llama.cpp-style server answers a too-large request
    /// with, wrapped in the backend prose the Chat tab used to show verbatim.
    /// The same body is served by `start_refusing_as_context_overflow` in
    /// `tests/e2e-cucumber/src/mock_server.rs` and asserted against in
    /// `providers.rs`'s
    /// `a_local_context_overflow_is_explained_in_plain_language_not_as_a_status_line`;
    /// change the three together.
    const CONTEXT_OVERFLOW_ERROR: &str = "chat request failed: CompletionError: HttpError: \
         Invalid status code 400 Bad Request with message: \
         {\"error\":{\"code\":400,\"message\":\"request (53820 tokens) exceeds the available \
         context size (32768 tokens), try increasing it\",\
         \"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":53820,\"n_ctx\":32768}}";

    #[test]
    fn a_context_overflow_reads_as_plain_language_with_grouped_token_counts() {
        let message = context_overflow_message(CONTEXT_OVERFLOW_ERROR)
            .expect("an exceed_context_size_error body is rewritten");

        // What the user reads says what happened and what to do about it…
        assert_eq!(
            message,
            "This request is larger than the model's context window \
             (53,820 of 32,768 tokens). The assistant's built-in instructions and \
             any long ROCm check result both count toward it. Try a more specific \
             question, or use a model served with a larger context."
        );
        // …and none of the provider's wire detail.
        for noise in ["HttpError", "400", "exceed_context_size_error", "n_ctx"] {
            assert!(
                !message.contains(noise),
                "`{noise}` leaked into the rewritten message: {message}"
            );
        }
    }

    #[test]
    fn a_context_overflow_without_token_counts_still_reads_as_plain_language() {
        let message = context_overflow_message(
            "chat request failed: HttpError: 400 {\"error\":{\"type\":\"exceed_context_size_error\"}}",
        )
        .expect("a body with no counts is rewritten too");
        assert!(
            message.starts_with("This request is larger than the model's context window"),
            "{message}"
        );
        assert!(
            !message.contains('('),
            "with no counts in the body the sentence carries no numbers: {message}"
        );
    }

    /// Both forms of the sentence are recognised, and nothing that merely
    /// borrows one end of it is. The negatives are written out rather than
    /// derived, so a predicate loosened to a bare `starts_with` fails here.
    #[test]
    fn only_a_whole_rewritten_sentence_is_recognised_as_one() {
        for raw in [
            CONTEXT_OVERFLOW_ERROR,
            "{\"error\":{\"type\":\"exceed_context_size_error\"}}",
        ] {
            let message = context_overflow_message(raw).expect("rewritten");
            assert!(
                is_context_overflow_message(&message),
                "the rewrite must recognise its own output: {message}"
            );
        }
        for impostor in [
            // What the 200-character cap used to make of it.
            "This request is larger than the model's context window (53,820 of \
             32,768 tokens). The assistant's built-in instructions and any long \
             ROCm check result both count toward it. Try a more specific questio...",
            // The opening alone, with an engine's own text after it.
            "This request is larger than the model's context window: \
             {\"error\":{\"type\":\"exceed_context_size_error\"}}",
            // The closing alone, with a transport refusal in front of it.
            "local provider returned HTTP/1.1 400 Bad Request. Try a more \
             specific question, or use a model served with a larger context.",
            "local provider returned HTTP/1.1 400 Bad Request",
        ] {
            assert!(
                !is_context_overflow_message(impostor),
                "only a whole rewritten sentence is one: {impostor}"
            );
        }
    }

    #[test]
    fn every_other_backend_error_is_left_alone() {
        // Only the one error with an actionable cause is rewritten; rewriting
        // the rest would hide detail the user needs to report a real fault.
        for raw in [
            "chat request failed: connection refused",
            "request timed out after 120s",
            "failed to build chat client: no endpoint configured",
            // A 400 that is not a context overflow keeps its own text.
            "chat request failed: HttpError: Invalid status code 400 Bad Request",
            // The local transport's own refusal shape, with a body that is
            // not an overflow.
            "local provider returned HTTP/1.1 400 Bad Request: {\"error\":{\"message\":\"model not loaded\"}}",
        ] {
            assert_eq!(context_overflow_message(raw), None, "{raw}");
        }
    }

    #[test]
    fn an_error_that_only_names_the_overflow_type_in_passing_is_left_alone() {
        // The type's name can reach the error text without being the error's
        // type. Rewriting either of these would replace an error that says
        // what went wrong with a confident explanation of something that did
        // not happen — the one outcome worse than showing the raw body.
        for raw in [
            // A validation refusal echoing an unrecognised request field back.
            "chat request failed: HttpError: Invalid status code 422 Unprocessable Entity with \
             message: {\"error\":{\"message\":\"unknown field `exceed_context_size_error` in \
             request, expected one of `model`, `messages`, `stream`\",\
             \"type\":\"invalid_request_error\"}}",
            // The name as a key of its own rather than as `"type"`'s value.
            "chat request failed: {\"error\":{\"exceed_context_size_error\":false,\
             \"type\":\"server_error\"}}",
            // A longer type whose name merely starts with the one we match.
            "chat request failed: {\"error\":{\"type\":\"exceed_context_size_error_v2\"}}",
        ] {
            assert_eq!(context_overflow_message(raw), None, "{raw}");
        }
    }

    #[test]
    fn an_envelopes_own_type_does_not_hide_the_engines_further_in() {
        // Anthropic-style envelopes put a `"type"` on the outside too, so the
        // first one in the text is not necessarily the error's own.
        let message = context_overflow_message(
            "chat request failed: {\"type\":\"error\",\"error\":{\
             \"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":9000,\"n_ctx\":4096}}",
        )
        .expect("the engine's own type is found past the envelope's");
        assert!(
            message.contains("(9,000 of 4,096 tokens)"),
            "the counts beside the matched type are read: {message}"
        );
    }
}
