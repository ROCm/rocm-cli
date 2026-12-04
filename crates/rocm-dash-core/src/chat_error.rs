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

/// The plain-language form of a provider context-overflow error, or `None`
/// when `raw` is some other failure.
///
/// Matches on the provider's own error type rather than on the HTTP status:
/// a 400 covers many unrelated mistakes, and only this one has a cause the
/// user can act on. The token counts come out of the same body; a body that
/// omits them still gets the sentence, without the numbers.
///
/// The sentence does not blame a tool result: the body does not say whether
/// one was involved, and a small window (4,096 tokens, what Lemonade
/// auto-tuned on a Vega iGPU) is already full from the assistant's own
/// instructions and tool definitions before any tool runs. It names both
/// causes, so it is true for either.
pub fn context_overflow_message(raw: &str) -> Option<String> {
    if !raw.contains("exceed_context_size_error") {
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
        "This request is larger than the model's context window{counts}. \
         The assistant's built-in instructions and any long ROCm check result \
         both count toward it. Try a more specific question, or use a model \
         served with a larger context."
    ))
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
    use super::context_overflow_message;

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
}
