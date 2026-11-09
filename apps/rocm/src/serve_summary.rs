// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Engine-agnostic deployment summary for `rocm serve`.
//!
//! By default `rocm serve <model>` no longer streams raw engine logs. Instead it
//! shows a status line that follows the engine (a download, a load, or the
//! latest log line) while the server starts, runs a small
//! inference smoke test, and then prints a compact summary table: deployment
//! status, the full inference endpoint (with port), the API-qualified model name,
//! and the measured time-to-first-token / throughput.
//!
//! Everything here operates at the CLI/HTTP layer *above* the per-engine
//! adapters, so the summary shape is identical for every serving engine
//! (lemonade, vLLM). Only two things vary by engine, and both are already
//! normalized elsewhere: the health path used for readiness, and whether the
//! server reports token usage (which only affects whether throughput is
//! exact, approximated, or `n/a`).

use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use rocm_core::AppPaths;

use crate::providers::{self, ChatMessage, ChatRequest, ProviderStreamEvent};

/// Tiny prompt used for the startup smoke test. Kept short so the probe adds only
/// a second or two to an otherwise-ready deployment.
const SMOKE_PROMPT: &str = "Reply with a short one-sentence greeting.";
/// Cap the smoke-test generation so a slow or verbose model cannot stall startup.
const SMOKE_MAX_TOKENS: u32 = 32;

/// Best-effort metrics measured against a freshly-started server. Every field is
/// optional: `None` renders as `n/a`. They are empty when the smoke test was
/// skipped, failed (see [`SmokeOutcome::Failed`]), or completed without a content
/// token (a reasoning model can spend its whole token budget before emitting any).
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct SmokeMetrics {
    /// Time from request send to the first streamed content token.
    pub ttft: Option<Duration>,
    /// Generation throughput in tokens/sec (inter-token rate after the first token).
    pub gen_tps: Option<f64>,
}

/// Everything the summary table renders. Built by `serve()` from the
/// engine-neutral launch result, so the shape is identical for every engine.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DeploymentSummary {
    pub engine: String,
    /// The model reference the user requested on the command line.
    pub requested_model: String,
    /// Canonical / API-qualified model id clients pass as `"model"`. May differ
    /// from `requested_model` when a recipe alias resolves to a canonical id.
    pub api_model: String,
    /// Full chat-completions endpoint, e.g. `http://127.0.0.1:1337/v1/chat/completions`.
    pub chat_endpoint: String,
    /// Base URL of the Anthropic-compatible endpoint (clients append
    /// `/v1/messages`), when the service has published one.
    pub anthropic_endpoint: Option<String>,
    pub service_id: String,
    /// `"ready"`, `"starting"`, or an existing service's status.
    pub status: String,
    /// The backend/device the engine actually selected (e.g. `"vulkan gpu 0"`,
    /// `"rocm gpu 0 (AMD Instinct MI300X)"`), read from the engine's own
    /// `Healthcheck` response.
    ///
    /// **`None` is a supported outcome, and renders no `device:` row at all.**
    /// A launch is `ready` once its server answers, but an engine can still be
    /// unable to say which device it is on: `engines/lemonade` reports
    /// `"unknown"` until its own inference probe returns, which for a model
    /// still loading its weights can be minutes away. `rocm serve` retries
    /// within `engine_ipc::SERVE_DEVICE_PROBE_BUDGET` and then prints the
    /// summary without the row rather than making the user wait for it;
    /// `rocm services list` shows it as soon as the engine can answer. So
    /// neither a caller nor a test may read a missing row as a failure to
    /// select a device.
    pub device: Option<String>,
    /// The ROCm version Lemonade pinned for the engine's GPU backend, from the service's
    /// record, which holds what the engine published when it reported the server
    /// ready. Rendered as the `backend ROCm` row so the runtime inference runs on is
    /// stated, and a backend that fell back to another version than the active ROCm
    /// runtime's is not mistaken for it (ROCMAI-790). `None` renders no row: the
    /// engine has not published one, which is every engine without a
    /// ROCm-version-pinned backend and a server that is not ready yet.
    pub backend_rocm_version: Option<String>,
    /// True when an equivalent server was already running and nothing was spawned.
    pub already_running: bool,
    pub metrics: SmokeMetrics,
    /// Why the post-launch smoke test failed, as one sanitised line. `None` when
    /// the test passed or was not run. When `Some` (and `already_running` is
    /// false, which the renderer checks) the summary is not presented as ready;
    /// an already-running service never ran a smoke test and ignores it.
    pub smoke_failure: Option<String>,
    /// The endpoint API key for a freshly launched *public* server, shown once as
    /// secure client configuration. `None` for loopback binds (no auth) and for an
    /// already-running service (whose key was delivered at its own launch).
    pub api_key: Option<String>,
    /// GPU/device warnings folded in from the serve plan.
    pub notes: Vec<String>,
    /// What a launch that never became ready died of, when its engine log says
    /// ([`launch_ended_cause`]). Rendered as the last note and, because a launch
    /// that is known to have ended is not "still loading", in place of the
    /// generic did-not-report-ready explanation, and the heading and `status`
    /// row read [`EndedLaunchCause::status_label`] instead of "not ready yet"
    /// and the recorded `starting`: all of it comes from this one value.
    pub ended_launch: Option<EndedLaunchCause>,
    /// The `docs` row naming `rocm services docs`, and an `engine docs` row
    /// for an engine that serves docs itself, from
    /// [`crate::services_docs::launch_docs_rows`]; shown under the endpoints.
    pub docs_rows: Vec<(&'static str, String)>,
}

/// Result of the post-launch smoke test.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SmokeOutcome {
    /// The request completed with no transport error, no HTTP error status and
    /// no truncated stream; the metrics are what was measured. They are empty
    /// when no content token arrived, which is not a failure: a reasoning model
    /// can spend its small token budget before emitting any, as
    /// `openai_chat_completion_probe` also allows for readiness. The status check
    /// is deliberately stricter than that probe's (any non-200 fails here, where
    /// the probe accepts anything below 500). Not detected here, and so
    /// `Measured`: a 200 answer with no `data:` line at all (HTML, plain JSON, an
    /// empty body), and a close-delimited stream cut after a token. An error
    /// reported inside a 200 stream as a `data:` payload is detected and is
    /// [`SmokeOutcome::Failed`] (`parse_openai_sse_line` in `providers/wire.rs`).
    Measured(SmokeMetrics),
    /// The smoke test could not complete: a transport error, an HTTP error
    /// status, a parse error, an error reported in-band as a `data:` payload in a
    /// 200 stream, a chunked or `Content-Length` stream cut short, or
    /// a failure in the provider plumbing around the request (the ones
    /// [`run_smoke_test`] lists). Carries a one-line
    /// reason. It does not by itself prove the engine failed. The README's
    /// "Model serving" section restates these causes for users: change both
    /// together.
    Failed(String),
}

impl SmokeOutcome {
    /// Splits the outcome into the summary's `metrics` and `smoke_failure` fields.
    pub(crate) fn into_parts(self) -> (SmokeMetrics, Option<String>) {
        match self {
            Self::Measured(metrics) => (metrics, None),
            Self::Failed(reason) => (SmokeMetrics::default(), Some(reason)),
        }
    }
}

/// Longest failure reason kept for display.
const SMOKE_FAILURE_MAX_CHARS: usize = 200;

/// Reduces an error message to one printable line. On the smoke-test path the
/// engine-controlled text in it is the HTTP status line, reason phrase included,
/// the refusal body the local provider now reports after it (`local provider
/// returned {status_line}: {body}`, ROCMAI-1407), and the chunk-size line it
/// quotes when a chunked body is malformed (`invalid local provider chunk
/// size`), so it is untrusted. Terminal escape sequences and any control or
/// Unicode format character (a bidi override, a zero-width mark) are dropped,
/// line breaks and runs of whitespace become a single space, backticks become
/// apostrophes (the note quotes its own command in backticks, and the reason
/// must not add a second one), and the result is length-capped — which is what
/// makes a refusal body read straight off the socket safe to show here.
///
/// The one thing reaching here that is *not* engine-controlled is the
/// plain-language context-overflow rewrite `explain_chat_error` puts in place
/// of the refusal before this path ever sees the error (ROCMAI-1407). With
/// real token counts that sentence is 247 characters, so the cap cut it
/// mid-word and took the whole remedy clause with it — the half a reader acts
/// on. It is our own text and bounded by construction, so it is kept whole;
/// everything else is still capped.
fn one_line_reason(raw: &str) -> String {
    // The escape scanner, not this function, decides where a line break falls:
    // turning breaks into spaces first would let a cut-off escape sequence take
    // the next real character as an intermediate byte and swallow it.
    let collapsed = rocm_core::terminal::rendered_lines(raw)
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('`', "'");
    if rocm_dash_core::chat_error::is_context_overflow_message(&collapsed) {
        return collapsed;
    }
    if collapsed.chars().count() > SMOKE_FAILURE_MAX_CHARS {
        let mut cut: String = collapsed.chars().take(SMOKE_FAILURE_MAX_CHARS).collect();
        cut.push_str("...");
        cut
    } else {
        collapsed
    }
}

/// Render `Some(ttft)` as a human duration, or `n/a` when the probe did not
/// produce a first token.
pub(crate) fn format_ttft(ttft: Option<Duration>) -> String {
    match ttft {
        Some(duration) => {
            let millis = duration.as_secs_f64() * 1000.0;
            if millis < 1000.0 {
                format!("{} ms", millis.round() as u64)
            } else {
                format!("{:.2} s", duration.as_secs_f64())
            }
        }
        None => "n/a".to_owned(),
    }
}

/// Render `Some(tps)` as `NN.N tok/s`, or `n/a` when throughput was not measured.
pub(crate) fn format_tps(tps: Option<f64>) -> String {
    match tps {
        Some(value) if value.is_finite() && value > 0.0 => format!("{value:.1} tok/s"),
        _ => "n/a".to_owned(),
    }
}

/// Render the deployment summary table as plain text (returned rather than
/// printed so it is unit-testable and identical across engines).
pub(crate) fn render_summary(summary: &DeploymentSummary) -> String {
    // A ready server answered an inference request. Any other status on a fresh
    // launch gets a distinct heading so it cannot be read as success.
    // Interactive `rocm serve` does not render this heading for a startup that
    // is still loading: that wait ends in `ServeStartupStop::user_message`
    // (`listing_at_the_deadline_stops_without_a_not_ready_summary`).
    let ready = summary.status == "ready";
    let smoke_failed = summary.smoke_failure.is_some() && !summary.already_running;
    let heading = if summary.already_running {
        "Deployment summary (already running)".to_owned()
    } else if smoke_failed {
        "Deployment summary (smoke test failed)".to_owned()
    } else if let Some(cause) = &summary.ended_launch {
        // A launch whose log says what it died of is not "not ready yet": that
        // heading is for one that may still be loading. Derived from the cause
        // that also drives the note below, so the two cannot disagree.
        format!("Deployment summary ({})", cause.status_label())
    } else if ready {
        "Deployment summary".to_owned()
    } else {
        "Deployment summary (not ready yet)".to_owned()
    };

    // (label, value) rows, in the order the ticket calls out. Throughput is
    // labelled "approx" because it is derived from streamed SSE chunk counts
    // (~1 token per chunk), not the engine's own token accounting.
    // When the requested reference resolved to a different canonical id, show
    // both so a silent substitution can never masquerade as the requested model;
    // when they match, a single `model` row keeps the common case uncluttered.
    let model_rows: Vec<(&str, String)> = if summary.requested_model == summary.api_model {
        vec![("model", summary.api_model.clone())]
    } else {
        vec![
            ("requested model", summary.requested_model.clone()),
            ("resolved model", summary.api_model.clone()),
        ]
    };

    let device_row = summary
        .device
        .as_deref()
        .map(|device| ("device", device.to_owned()));
    let backend_rocm_row = summary
        .backend_rocm_version
        .as_deref()
        .map(|version| ("backend ROCm", version.to_owned()));

    let anthropic_rows: Vec<(&str, String)> = summary
        .anthropic_endpoint
        .iter()
        .map(|url| ("anthropic endpoint", url.clone()))
        .collect();
    let rows: Vec<(&str, String)> = [
        vec![
            (
                "status",
                if smoke_failed {
                    "started, smoke test failed".to_owned()
                } else if let Some(cause) = &summary.ended_launch {
                    cause.status_label().to_owned()
                } else {
                    summary.status.clone()
                },
            ),
            ("engine", summary.engine.clone()),
        ],
        device_row.into_iter().collect(),
        backend_rocm_row.into_iter().collect(),
        model_rows,
        vec![("endpoint", summary.chat_endpoint.clone())],
        anthropic_rows,
        summary.docs_rows.clone(),
        vec![
            ("time to first token", format_ttft(summary.metrics.ttft)),
            ("throughput (approx)", format_tps(summary.metrics.gen_tps)),
            ("service", summary.service_id.clone()),
            (
                "stop",
                crate::service_hints::service_stop_hint(&summary.service_id),
            ),
            (
                "logs",
                crate::service_hints::service_logs_hint(&summary.service_id),
            ),
        ],
    ]
    .concat();

    let label_width = rows.iter().map(|(label, _)| label.len()).max().unwrap_or(0);

    let mut out = String::new();
    out.push_str(&heading);
    out.push('\n');
    for (label, value) in rows {
        let _ = writeln!(out, "  {label:<label_width$}  {value}");
    }
    if let Some(api_key) = summary.api_key.as_deref() {
        // Secure client configuration: the intended one-time channel for handing
        // the key to the user. It is printed here to the terminal only — never to
        // logs, `rocm services`, or `rocm logs`.
        let _ = writeln!(out, "  api key: {api_key}");
        let _ = writeln!(
            out,
            "  note: this key is shown only now - clients must send `Authorization: Bearer <key>`"
        );
    }
    // A launch whose log names what it died of is not "still loading": the cause
    // note below says what happened, so the generic explanation, which tells the
    // user the server may recover, is not printed next to it.
    if !ready && !summary.already_running && summary.ended_launch.is_none() {
        // Two different ways to miss "ready", and conflating them misleads: a
        // `running` service answered and advertised the model but could not serve
        // a request yet, which is also why the metrics rows are empty — the smoke
        // test only runs against a service that can actually serve.
        let explanation = if summary.status == "running" {
            "the server is up and lists the model, but it could not serve a request yet, \
             so no smoke test was run; it is most likely still loading"
        } else {
            "the server did not report ready before the startup timeout; it may still be loading"
        };
        let _ = writeln!(
            out,
            "  note: {explanation} - follow `{}` or check `rocm services list`",
            crate::service_hints::service_logs_follow_hint(&summary.service_id)
        );
    }
    if let (true, Some(reason)) = (smoke_failed, summary.smoke_failure.as_deref()) {
        // The server answered its health check, but the smoke test could not
        // complete, so it is not known to serve. Say why the metrics rows are
        // empty, hedged: the reason may be rocm's own plumbing, not the engine.
        let _ = writeln!(
            out,
            "  note: the smoke test could not complete, so no metrics were measured ({reason}); the server may not be able to serve requests - check `{logs}`",
            logs = crate::service_hints::service_logs_hint(&summary.service_id)
        );
    }
    for note in &summary.notes {
        let _ = writeln!(out, "  note: {note}");
    }
    if let Some(cause) = &summary.ended_launch {
        let _ = writeln!(out, "  note: {}", cause.note());
    }
    out
}

/// Whether a managed service's recorded status means it *failed to become
/// ready* — the only state the post-failure OOM note should fire on.
///
/// The status vocabulary from `status_for_readiness` is `ready` (serving),
/// `running` (endpoint up, model still loading — healthy, deliberately kept
/// distinct from `starting` so `rocmd` does not restart a slow-loading model),
/// and `starting` (endpoint never came up). Only `starting` is a failure; a
/// bare `!= "ready"` check would wrongly treat a healthy still-loading `running`
/// service as a failed launch.
pub(crate) fn serve_failed_to_become_ready(status: &str) -> bool {
    status == "starting"
}

/// Builds the actionable memory-knob note for a serve that failed to become
/// ready with an out-of-memory signature in its engine log. Returns `None` when
/// the serve became ready or the log carries no OOM signature, so healthy
/// deployments and unrelated failures are never cluttered with memory advice.
///
/// The note names `--gpu-memory-utilization` and `--gpu` and is worded for the
/// shared-node case rather than as unconditional advice — vLLM reserves a
/// fraction of *total* VRAM, so a value good for a shared card would degrade a
/// dedicated one. When the model simply does not fit, it says so and points at a
/// smaller/quantized model instead of the knob (which would only trade an
/// earlier OOM for a later one), matching the `rocm diagnose` vLLM-OOM entry it
/// then routes the user to. It shares
/// [`rocm_core::VLLM_GPU_MEMORY_UTILIZATION_HINT`] verbatim with the pre-launch
/// low-VRAM note so both surfaces point at the same fix, for a launch that ran
/// with vLLM's own reservation. For one that carried a reservation
/// (`reservation`), the advice is [`rocm_core::VllmMemoryReservation::oom_hint`]'s:
/// it names that fraction and points below it, instead of describing a ~90%
/// default the launch did not run with.
///
/// `hint_already_present` says that shared hint is already in the summary's
/// notes (the pre-launch low-VRAM warning added it), and de-duplicates *that
/// fragment only*: the rest of the note is new information the pre-launch guess
/// does not carry — that this attempt really did run out of GPU memory rather
/// than might, the "if the model doesn't fit, lowering the reservation won't
/// help" branch, and the `rocm diagnose --symptom` command with the user's own
/// failing line. Low VRAM leading to an OOM is the causal chain this note exists
/// for, so suppressing the whole note there would silence it on its most likely
/// trigger.
pub(crate) fn oom_memory_note(
    status: &str,
    log_tail: &str,
    hint_already_present: bool,
    reservation: rocm_core::VllmMemoryReservation,
) -> Option<String> {
    if !serve_failed_to_become_ready(status) {
        return None;
    }
    // The symptom is vLLM's own subprocess output and it lands inside a
    // single-quoted shell word in a sentence that invites the user to paste the
    // command, so it is only routed through verbatim when it can be rendered as
    // one intact quoted argument; otherwise the canonical symptom stands in. See
    // [`rocm_core::quotable_in_single_quotes`] for why this rejects rather than
    // escapes. The engine's startup-failure hint guards the same text the same
    // way.
    //
    // `None` is also the "this tail shows no OOM" answer, so it doubles as the
    // OOM gate; there is no separate classifier predicate to ask first. It also
    // skips the lines rocm-cli wrote into that log itself, so the note quotes
    // the user's error rather than the engine hint sitting above it.
    let symptom = rocm_core::vllm_oom_diagnose_symptom(log_tail)?;
    let symptom = if rocm_core::quotable_in_single_quotes(&symptom) {
        symptom
    } else {
        rocm_core::VLLM_OOM_CANONICAL_SYMPTOM.to_owned()
    };
    // Printed as its own sentence, or omitted when the pre-launch warning
    // already printed the identical text.
    let hint = if hint_already_present {
        String::new()
    } else {
        format!("{} ", reservation.oom_hint())
    };
    // The invocation comes from the shared constant rather than being spelled
    // out: `is_rocm_authored_log_line` keys on that exact text to tell a line
    // rocm-cli wrote into the engine log from a line the engine printed, and the
    // CLI writes this note's surroundings back into that same log. A local copy
    // that drifted would quietly stop being recognised there.
    Some(format!(
        "the serve attempt ran out of GPU memory. {hint}If the model simply does not fit in this \
         GPU's VRAM, lowering the reservation will not help; serve a smaller or quantized model \
         instead (rocm-cli serves one model on a single GPU). To have the tool pick the \
         case-appropriate fix, run `{} '{symptom}'`.",
        rocm_core::VLLM_OOM_DIAGNOSE_COMMAND,
    ))
}

/// Run a single small chat completion against the just-started local server and
/// measure time-to-first-token and generation throughput. Best-effort: a request
/// that errors (refused, an HTTP error status other than 200, timed out) or
/// whose stream is a chunked or `Content-Length` body cut short yields
/// [`SmokeOutcome::Failed`] with the reason, rather than failing the launch. So
/// does any other error from the provider call, including ones whose reason is
/// rocm's own wording rather than the engine's: no ready service found when it
/// re-lists `/v1/models` (`select_local_chat_service` in providers.rs), a
/// services-directory entry that cannot be read, and the audit-log write after
/// the stream. A
/// request that completes without a content token is `Measured` with empty
/// metrics, not a failure. An error reported in-band, as a `data:` payload
/// inside a 200 stream, is detected and is `Failed` with the server's message,
/// even after content tokens arrived. Also `Measured`, and so not detected: a
/// 200 answer with no `data:` line at all, and a close-delimited stream cut
/// after a token (it has no framing to cut short). The request is routed by
/// `api_model`, not to the service just launched: if that service fails the
/// `/v1/models` probe (`LOCAL_SERVICE_READY_TIMEOUT` in providers.rs), an older
/// ready service with the same model answers, and the summary reads `ready`
/// with its metrics, a false pass on a dead launch.
pub(crate) fn run_smoke_test(paths: &AppPaths, api_model: &str) -> SmokeOutcome {
    let request = ChatRequest {
        model: Some(api_model.to_owned()),
        messages: vec![ChatMessage {
            role: "user".to_owned(),
            content: SMOKE_PROMPT.to_owned(),
        }],
        max_tokens: Some(SMOKE_MAX_TOKENS),
        temperature: None,
        top_p: None,
        rocm_tools: false,
    };

    let start = Instant::now();
    let mut first_token: Option<Instant> = None;
    let mut last_token: Option<Instant> = None;
    let mut token_chunks: u64 = 0;

    let result = providers::provider_stream_chat_with_callback(
        paths,
        "local",
        &request,
        &mut |event: ProviderStreamEvent| {
            if !event.content.is_empty() {
                let now = Instant::now();
                first_token.get_or_insert(now);
                last_token = Some(now);
                token_chunks += 1;
            }
            Ok(())
        },
    );

    if let Err(err) = result {
        return SmokeOutcome::Failed(one_line_reason(&format!("{err:#}")));
    }

    SmokeOutcome::Measured(compute_metrics(
        start,
        first_token,
        last_token,
        token_chunks,
    ))
}

/// Pure metric math, split out so it can be unit-tested without a live server.
/// Throughput is the inter-token rate: tokens generated after the first, divided
/// by the elapsed time between the first and last token.
fn compute_metrics(
    start: Instant,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    token_chunks: u64,
) -> SmokeMetrics {
    let ttft = first_token.map(|first| first.saturating_duration_since(start));
    let gen_tps = match (first_token, last_token) {
        (Some(first), Some(last)) if token_chunks > 1 => {
            let window = last.saturating_duration_since(first).as_secs_f64();
            if window > 0.0 {
                Some((token_chunks as f64 - 1.0) / window)
            } else {
                None
            }
        }
        _ => None,
    };
    SmokeMetrics { ttft, gen_tps }
}

/// What a managed serve that failed to become ready died of, read from its
/// engine log: an out-of-memory signature (the actionable memory-knob note), or,
/// when the log carries no such signature but does carry another fatal engine
/// error (a GPU fault, an engine core that gave up), the [`fatal_startup_note`]
/// naming it. `None` when neither applies.
///
/// This is the post-failure companion to the pre-launch low-VRAM warning in
/// [`crate::collect_serve_notes`]. The reported low-VRAM environment ships no
/// rocm-smi/amd-smi, so that telemetry-driven warning never fires there; reading
/// the failed serve's own log tail is the reliable signal that the launch died on
/// VRAM. Gated on vLLM (the only engine exposing `--gpu-memory-utilization`), on
/// the launch having actually *failed to become ready*
/// ([`serve_failed_to_become_ready`] — a healthy still-loading
/// `running` service is not a failure), and on this invocation actually having
/// launched the process (`already_running` is excluded) so healthy deployments,
/// unrelated failures, and an unrelated invocation that merely reused an
/// already-live service are never misattributed. The OOM-signature check in
/// [`oom_memory_note`] narrows it further.
///
/// The `already_running` exclusion is deliberately kept even though the producer
/// of `already_running: true` that reaches the summary,
/// `spawn_managed_engine_child`'s reuse short-circuit, also reports
/// `log_path: None`, so the `log_path` guard below would already catch that one
/// case. The two say different things: `log_path` is a local "there is no log
/// to read", while `already_running` is the attribution rule this function
/// exists to enforce, and it must survive a reuse path that does carry the
/// reused service's log. `--wait` on a server an earlier invocation launched is
/// one: `launch_ended_cause_on_disk` in `service_launch/readiness.rs` hands this
/// function the manifest's log path together with `reused` as `already_running`.
/// Three unit tests discriminate the clause, each by passing a log that *does*
/// carry a cause together with `already_running: true`, so dropping the clause
/// turns all three red:
/// `launch_ended_cause_ignores_an_already_running_services_log` (an OOM
/// signature), `the_fatal_note_applies_only_to_a_vllm_launch_that_failed_to_become_ready`
/// (its "a reused service" case, a fatal engine error) and
/// `a_wait_on_an_existing_server_that_dies_attributes_nothing_from_its_log` in
/// `service_launch/readiness.rs` (the `--wait` path). No E2E assertion on the
/// reuse *summary* can discriminate it: that path reports `log_path: None`, so
/// the note is already withheld on that ground alone and the assertion would be
/// vacuous. The `--wait` path is the one an E2E scenario can reach, because its
/// reused server's log is read: `@id:serve-wait-on-reused-server-names-no-cause`
/// (serve-75) plants a log with a fatal line and fails when this clause is
/// dropped.
///
/// The caller reads the cause once and prints from that value alone. The
/// interactive summary ([`DeploymentSummary::ended_launch`]) takes its note, its
/// heading and `status` row, and whether to add the "may still be loading"
/// explanation from it; a `--wait`
/// failure (`died_during_wait` in `service_launch/readiness.rs`) takes its note
/// and whether to offer the readiness-timeout advice from it; the interactive
/// wait's failure (`settle_ended_launch` there) takes its note. None of them
/// reads the log a second time, so a log that changes in between cannot give a
/// message one reading and its note another.
///
/// When the pre-launch low-VRAM warning already put the shared
/// `--gpu-memory-utilization` hint in `notes`, the *fragment* is dropped from
/// the new note rather than the note being suppressed: low VRAM leading to an
/// OOM is exactly the case this note exists for, and everything else it carries
/// — the confirmation that this attempt really did run out of GPU memory, the
/// "if the model doesn't fit, lowering the reservation won't help" branch, and
/// the `rocm diagnose --symptom` command with the user's real failing line — is
/// absent from the pre-launch guess.
///
/// `reservation` is what the launch ran with, and chooses the remediation the
/// out-of-memory note gives; see [`oom_memory_note`].
pub(crate) fn launch_ended_cause(
    notes: &[String],
    engine: &str,
    already_running: bool,
    status: &str,
    log_path: Option<&Path>,
    reservation: rocm_core::VllmMemoryReservation,
) -> Option<EndedLaunchCause> {
    // Takes the engine *name*, not a pre-computed "is vLLM" boolean, and that is
    // deliberate: the caller holds `selected_engine` either way, and a bool
    // argument is a seam no test here can hold. Forcing it to `true` at the call
    // site left the whole suite green while handing a failed *Lemonade* launch
    // vLLM's `--gpu-memory-utilization` advice, because the only engine whose
    // managed launch any lane can fail is vLLM (Lemonade manages its own runtime,
    // so a fault-injected Lemonade launch would have to install one first).
    // Deriving the gate from the value it is about — AGENTS.md section 3's "a
    // message computed from the decision cannot disagree with it" — moves the
    // branch inside, where `launch_ended_cause_is_withheld_when_it_does_not_apply`
    // kills it.
    if !engine.eq_ignore_ascii_case("vllm")
        || already_running
        || !serve_failed_to_become_ready(status)
    {
        return None;
    }
    // Whether a note already printed the advice this launch's hint would give: the
    // pre-launch low-VRAM warning for vLLM's own default, or the note naming the
    // reservation `rocm serve` applied. This de-duplicates that one fragment at
    // composition time; it is not a reason to skip the note, which carries the OOM
    // confirmation and the diagnose command the pre-launch note has no way to know
    // about.
    let already_hinted = notes
        .iter()
        .any(|note| note_covers_reservation_hint(note, reservation));
    let log_path = log_path?;
    // The same tail *budget* the engine's own OOM surfaces use
    // (`rocm_engine_protocol::DEFAULT_LOG_TAIL_LINES`), so the two surfaces do
    // not drift apart on independent magic literals.
    //
    // Equal budgets are NOT equal windows, and the difference is a measured gap
    // rather than a theoretical one. The engine scans the last N *raw* lines and
    // then bails; the supervisor appends that whole bail — a header, the tail
    // echoed as rendered rows, and the hint — to the same shared log. This read
    // happens afterwards, so the same N lines reach strictly further back in the
    // engine's view than in this one, and when the bail is itself longer than N
    // rows the window here holds nothing the engine wrote directly. An OOM line
    // sitting near the *start* of the engine's window is therefore diagnosed by
    // the engine and missed here: measured, an OOM followed by 77 further lines
    // gives `engine_hinted = true` and no note at all. Pinned as a known gap by
    // `the_cli_window_can_miss_an_oom_the_engine_saw` in `engines/vllm`; the
    // README's "absence is not evidence" list names this condition.
    let log_tail = crate::services_text::read_optional_tail_lines(
        log_path,
        rocm_engine_protocol::DEFAULT_LOG_TAIL_LINES,
        "service log",
    )
    .join("\n");
    ended_launch_cause(status, &log_tail, already_hinted, reservation)
}

/// Whether `note` already gives the advice `reservation.oom_hint()` would.
///
/// Verbatim for the hint itself. A default `rocm serve` applied is also covered
/// by the note that announced it before the launch
/// ([`crate::serve_recipe::shared_memory_default_note`]): it names the same
/// reservation and the flag that changes it, in different words, so matching the
/// hint's text alone printed both for a launch that got the default and then ran
/// out of memory.
fn note_covers_reservation_hint(note: &str, reservation: rocm_core::VllmMemoryReservation) -> bool {
    note.contains(reservation.oom_hint().as_ref())
        || matches!(
            reservation,
            rocm_core::VllmMemoryReservation::SharedMemoryDefault(value)
                if note.contains(&crate::serve_recipe::shared_memory_default_note(value))
        )
}

/// What a managed vLLM serve that never became ready died of, as far as its log
/// tail says. The one value the summary's note and framing
/// ([`DeploymentSummary::ended_launch`]) and `died_during_wait`'s choice of
/// message (in `service_launch/readiness.rs`) are each derived from, once per
/// launch: [`launch_ended_cause`] reads the log, and its callers pass the result
/// on rather than re-reading it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EndedLaunchCause {
    /// The log carries an out-of-memory signature; the payload is
    /// [`oom_memory_note`]'s note.
    OutOfMemory(String),
    /// The log carries another fatal engine error and no out-of-memory
    /// signature; the payload is [`fatal_startup_note`]'s note.
    FatalEngineError(String),
}

impl EndedLaunchCause {
    /// The note the launch's summary or failure message prints for this cause.
    pub(crate) fn note(&self) -> &str {
        match self {
            Self::OutOfMemory(note) | Self::FatalEngineError(note) => note,
        }
    }

    /// What the summary's heading and `status` row call a launch that ended
    /// for this cause, in place of the recorded `starting` and the "not ready
    /// yet" of a launch that may still be loading. The same for both causes:
    /// each says the server will not become ready as it is, which is not the
    /// same as the process having exited (the summary is printed for a server
    /// that can still be up, with its engine core dead).
    pub(crate) const fn status_label(&self) -> &'static str {
        match self {
            Self::OutOfMemory(_) | Self::FatalEngineError(_) => "failed to start",
        }
    }
}

/// Classify a vLLM launch that failed to become ready from its log tail.
///
/// An out-of-memory failure also ends in the engine core giving up (its log
/// carries the `EngineCore failed to start` wrapper too), and the memory note
/// already says what happened, so the fatal-startup note is the alternative to
/// it rather than a second sentence about the same death: the out-of-memory
/// signature wins. `None` when the tail shows neither, or when `status` is not
/// a launch that failed to become ready. `hint_already_present` only shapes the
/// out-of-memory note's text ([`oom_memory_note`]); it never changes which
/// variant is returned.
pub(crate) fn ended_launch_cause(
    status: &str,
    log_tail: &str,
    hint_already_present: bool,
    reservation: rocm_core::VllmMemoryReservation,
) -> Option<EndedLaunchCause> {
    oom_memory_note(status, log_tail, hint_already_present, reservation)
        .map(EndedLaunchCause::OutOfMemory)
        .or_else(|| fatal_startup_note(status, log_tail).map(EndedLaunchCause::FatalEngineError))
}

/// The note for a managed serve that never became ready because the engine
/// reported a fatal error in its log (an engine core that gave up, a GPU fault;
/// see [`rocm_core::vllm_fatal_startup_line`]), naming the line that says so.
///
/// `None` when the tail has no such line, or when `status` is not a launch that
/// failed to become ready ([`serve_failed_to_become_ready`]). The engine's wait
/// stops on a line of this kind within a poll or two of its being written (see
/// `FatalLogWatch` in `rocm-engine-vllm`), so "waiting longer will not help" is
/// true of the launch this note describes, not only advice.
pub(crate) fn fatal_startup_note(status: &str, log_tail: &str) -> Option<String> {
    if !serve_failed_to_become_ready(status) {
        return None;
    }
    let line = rocm_core::vllm_fatal_startup_line(log_tail)?.replace('`', "'");
    Some(format!(
        "the engine reported a fatal error during startup: `{line}`. The server cannot recover \
         from it, so waiting longer or raising the readiness timeout will not help. \
         `rocm examine` reports the GPU and driver state, and the service log has the full trace."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A rendered summary with the api key masked, for panic messages.
    ///
    /// `render_summary` prints the key by design, and a failing assertion that
    /// interpolated the whole summary would copy it into CI logs, which are
    /// retained and widely readable. Assert on the real text; print this.
    fn redacted(rendered: &str) -> String {
        rendered
            .lines()
            .map(|line| match line.split_once("api key: ") {
                Some((prefix, _)) => format!("{prefix}api key: <redacted>"),
                None => line.to_owned(),
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// `notes` plus the note of the cause [`launch_ended_cause`] reads for the
    /// launch, as the notes list the summary prints.
    fn notes_with_cause(
        mut notes: Vec<String>,
        engine: &str,
        already_running: bool,
        status: &str,
        log_path: Option<&Path>,
    ) -> Vec<String> {
        if let Some(cause) = launch_ended_cause(
            &notes,
            engine,
            already_running,
            status,
            log_path,
            rocm_core::VllmMemoryReservation::VllmDefault,
        ) {
            notes.push(cause.note().to_owned());
        }
        notes
    }

    fn base_summary() -> DeploymentSummary {
        DeploymentSummary {
            engine: "vllm".to_owned(),
            requested_model: "Qwen/Qwen2.5-7B-Instruct".to_owned(),
            api_model: "Qwen/Qwen2.5-7B-Instruct".to_owned(),
            chat_endpoint: "http://127.0.0.1:1337/v1/chat/completions".to_owned(),
            anthropic_endpoint: None,
            service_id: "vllm-qwen-1720000000".to_owned(),
            status: "ready".to_owned(),
            device: None,
            backend_rocm_version: None,
            already_running: false,
            metrics: SmokeMetrics {
                ttft: Some(Duration::from_millis(180)),
                gen_tps: Some(42.15),
            },
            smoke_failure: None,
            api_key: None,
            notes: Vec::new(),
            ended_launch: None,
            docs_rows: Vec::new(),
        }
    }

    // Pins where the rows go. Which rows a launched server gets is
    // `services_docs::launch_docs_rows`; that the `docs` command serves the
    // docs is scenario service-docs-01, and that the line `rocm serve` prints
    // does is the GPU serve canaries' last step (serve-05, serve-07).
    #[test]
    fn summary_lists_the_docs_rows_right_after_the_endpoint() {
        let summary = DeploymentSummary {
            docs_rows: vec![
                ("docs", "rocm services docs vllm-qwen-1720000000".to_owned()),
                ("engine docs", "http://127.0.0.1:1337/docs".to_owned()),
            ],
            ..base_summary()
        };
        let rendered = render_summary(&summary);
        let lines: Vec<&str> = rendered.lines().map(str::trim).collect();
        let endpoint_row = lines
            .iter()
            .position(|line| line.starts_with("endpoint "))
            .expect("endpoint row");
        assert_eq!(
            &lines[endpoint_row + 1..endpoint_row + 3],
            [
                "docs                 rocm services docs vllm-qwen-1720000000",
                "engine docs          http://127.0.0.1:1337/docs",
            ],
            "{rendered}"
        );
        assert!(
            !render_summary(&base_summary())
                .lines()
                .any(|line| line.trim_start().starts_with("docs ")),
            "no docs rows, no docs line"
        );
    }

    #[test]
    fn format_ttft_uses_ms_under_a_second_and_seconds_above() {
        assert_eq!(format_ttft(Some(Duration::from_millis(180))), "180 ms");
        assert_eq!(format_ttft(Some(Duration::from_millis(1500))), "1.50 s");
        assert_eq!(format_ttft(None), "n/a");
    }

    #[test]
    fn format_tps_renders_rate_or_na() {
        assert_eq!(format_tps(Some(42.15)), "42.1 tok/s");
        assert_eq!(format_tps(None), "n/a");
        assert_eq!(format_tps(Some(0.0)), "n/a");
        assert_eq!(format_tps(Some(f64::INFINITY)), "n/a");
    }

    #[test]
    fn summary_lists_the_anthropic_endpoint_beside_the_openai_one_when_published() {
        let mut summary = base_summary();
        summary.anthropic_endpoint = Some("http://127.0.0.1:41000".to_owned());
        let rendered = render_summary(&summary);
        let endpoint = rendered
            .find("http://127.0.0.1:1337/v1/chat/completions")
            .unwrap();
        let anthropic = rendered.lines().any(|line| {
            line.trim_start().starts_with("anthropic endpoint")
                && line.ends_with("http://127.0.0.1:41000")
        });
        assert!(
            anthropic,
            "no `anthropic endpoint` row ending in the published URL"
        );
        let anthropic = rendered.find("anthropic endpoint").unwrap();
        assert!(
            endpoint < anthropic,
            "the anthropic row must follow the endpoint row"
        );
        // Nothing published (the service is not ready, or the wait ran out):
        // no row rather than a made-up one.
        assert!(!render_summary(&base_summary()).contains("anthropic"));
    }

    #[test]
    fn summary_shows_endpoint_model_and_metrics() {
        let rendered = render_summary(&base_summary());
        assert!(rendered.contains("Deployment summary"));
        assert!(rendered.contains("http://127.0.0.1:1337/v1/chat/completions"));
        assert!(rendered.contains("Qwen/Qwen2.5-7B-Instruct"));
        assert!(rendered.contains("180 ms"));
        assert!(rendered.contains("42.1 tok/s"));
        // The printed hint must be the exact, directly-runnable command: `main.rs`'s
        // `service_actions_require_yes_and_render_sandbox_result` proves this exact
        // form (`rocm services stop <id> --yes`) is the one the approval gate itself
        // recommends. That running this form actually stops the service is proven
        // by `@id:service-stop-yes-stops-a-running-service`
        // (`tests/e2e-cucumber/features/service_stop.feature`), which plants a
        // running record and asserts it is left `stopped` — not by
        // `stop_managed_services` in `tests/e2e-cucumber/tests/e2e.rs`, which runs
        // this same invocation as best-effort teardown and never asserts success.
        assert!(rendered.contains("rocm services stop vllm-qwen-1720000000 --yes"));
    }

    #[test]
    fn summary_structure_is_identical_across_engines() {
        // The same fields render in the same order regardless of engine; only the
        // engine/model/endpoint values differ. Compare the row *labels*.
        fn labels(text: &str) -> Vec<String> {
            text.lines()
                .filter(|line| line.starts_with("  ") && !line.starts_with("  note:"))
                .map(|line| {
                    line.trim_start()
                        .split("  ")
                        .next()
                        .unwrap_or("")
                        .to_owned()
                })
                .collect()
        }

        let mut vllm = base_summary();
        vllm.engine = "vllm".to_owned();
        let mut lemonade = base_summary();
        lemonade.engine = "lemonade".to_owned();
        lemonade.requested_model = "Qwen3-0.6B-GGUF".to_owned();
        lemonade.api_model = "Qwen3-0.6B-GGUF".to_owned();
        lemonade.chat_endpoint = "http://127.0.0.1:8000/v1/chat/completions".to_owned();
        lemonade.metrics = SmokeMetrics::default(); // engine reported no usage

        assert_eq!(
            labels(&render_summary(&vllm)),
            labels(&render_summary(&lemonade))
        );
        // Even when metrics are missing, the rows still exist and read n/a.
        let rendered = render_summary(&lemonade);
        assert!(rendered.contains("time to first token"));
        assert!(rendered.contains("n/a"));
    }

    #[test]
    fn matching_request_and_resolved_show_a_single_model_row() {
        let rendered = render_summary(&base_summary());
        assert!(rendered.contains("  model  "));
        assert!(!rendered.contains("requested model"));
        assert!(!rendered.contains("resolved model"));
    }

    #[test]
    fn divergent_request_and_resolved_are_both_reported() {
        // A recipe alias that resolves to a different canonical id must surface
        // both identities so a substitution is never silent (EAI-7370).
        let mut summary = base_summary();
        summary.requested_model = "qwen".to_owned();
        summary.api_model = "Qwen3-4B-Instruct-2507-GGUF".to_owned();
        let rendered = render_summary(&summary);
        let row = |label: &str, value: &str| {
            rendered.lines().any(|line| {
                line.trim_start().starts_with(label) && line.trim_end().ends_with(value)
            })
        };
        assert!(row("requested model", "qwen"), "{}", redacted(&rendered));
        assert!(
            row("resolved model", "Qwen3-4B-Instruct-2507-GGUF"),
            "{}",
            redacted(&rendered)
        );
        // The bare `model` row is not used when the two differ.
        assert!(
            !rendered
                .lines()
                .any(|line| line.trim_start().starts_with("model ")),
            "{}",
            redacted(&rendered)
        );
    }

    #[test]
    fn already_running_is_flagged_in_the_heading() {
        let mut summary = base_summary();
        summary.already_running = true;
        assert!(render_summary(&summary).contains("already running"));
    }

    #[test]
    fn readiness_timeout_does_not_read_as_success() {
        // A launch that never became ready lands here with status "starting". The
        // heading must flag it and a note must point the user at the logs, so the
        // summary is not mistaken for a healthy deployment.
        let mut summary = base_summary();
        summary.status = "starting".to_owned();
        let rendered = render_summary(&summary);
        assert!(
            rendered.contains("not ready yet"),
            "heading: {}",
            redacted(&rendered)
        );
        assert!(rendered.contains("did not report ready"));
        assert!(rendered.contains("rocm logs --service"));
    }

    /// The not-ready summary of a vLLM launch whose log holds `log`, built the way
    /// `serve_cmd` builds it: the cause is read once with [`launch_ended_cause`]
    /// and handed to the renderer.
    fn not_ready_summary_for_log(name: &str, log: &str) -> String {
        let log_path =
            std::env::temp_dir().join(format!("rocm-summary-{}-{name}.log", std::process::id()));
        fs::write(&log_path, log).expect("write log");
        let mut summary = base_summary();
        summary.status = "starting".to_owned();
        summary.metrics = SmokeMetrics::default();
        summary.ended_launch = launch_ended_cause(
            &summary.notes,
            &summary.engine,
            false,
            &summary.status,
            Some(&log_path),
            rocm_core::VllmMemoryReservation::VllmDefault,
        );
        let _ = fs::remove_file(&log_path);
        render_summary(&summary)
    }

    #[test]
    fn a_launch_that_died_of_a_fatal_error_is_not_called_still_loading() {
        // The note says the server cannot recover, so the generic explanation,
        // which says it may still be loading, must not sit next to it: the two
        // sentences contradict each other, and the second sends the user to wait
        // for something that will not happen.
        let rendered = not_ready_summary_for_log(
            "fatal",
            "INFO loading weights\n\
             (EngineCore pid=7) ERROR HSA_STATUS_ERROR_EXCEPTION: hardware exception\n\
             (EngineCore pid=7) ERROR EngineCore failed to start.\n",
        );
        assert!(
            rendered.contains("the engine reported a fatal error during startup")
                && rendered.contains("The server cannot recover from it"),
            "the cause is named: {}",
            redacted(&rendered)
        );
        assert!(
            !rendered.contains("may still be loading")
                && !rendered.contains("did not report ready"),
            "a launch known to have ended is not still loading: {}",
            redacted(&rendered)
        );
        // The heading and the status row say the launch failed, together with
        // the note, and the logs row is still there.
        assert_failed_to_start(&rendered);
        assert!(rendered.contains("rocm logs --service"));
    }

    /// The three places a failed launch's summary says what state it is in
    /// agree: the heading, the `status` row and (by the caller) the note, and
    /// none of them is the "not ready yet" / `starting` of a launch that may
    /// still be loading.
    fn assert_failed_to_start(rendered: &str) {
        assert!(
            rendered.starts_with("Deployment summary (failed to start)\n"),
            "heading: {}",
            redacted(rendered)
        );
        let status = rendered
            .lines()
            .find(|line| line.trim_start().starts_with("status"))
            .unwrap_or_else(|| panic!("no status row: {}", redacted(rendered)));
        assert!(
            status.trim_end().ends_with("failed to start"),
            "status row: {status}"
        );
        assert!(
            !rendered.contains("not ready yet") && !status.contains("starting"),
            "a launch known to have failed is not pending: {}",
            redacted(rendered)
        );
    }

    #[test]
    fn a_launch_that_ran_out_of_memory_is_not_called_still_loading() {
        let rendered = not_ready_summary_for_log(
            "oom",
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.\n",
        );
        assert!(
            rendered.contains("ran out of GPU memory"),
            "{}",
            redacted(&rendered)
        );
        assert!(
            !rendered.contains("may still be loading"),
            "{}",
            redacted(&rendered)
        );
        // The memory note says the attempt ended, so the summary is framed the
        // way the fatal-error one is: the two causes are one class.
        assert_failed_to_start(&rendered);
    }

    #[test]
    fn a_launch_whose_log_names_no_cause_keeps_the_still_loading_explanation() {
        // The other side of the two above: with no cause the generic explanation
        // is the only thing the summary can say, and it stays.
        let rendered =
            not_ready_summary_for_log("healthy", "INFO loading weights\nINFO Loading: 40%\n");
        assert!(
            rendered.contains("may still be loading"),
            "{}",
            redacted(&rendered)
        );
        assert!(
            !rendered.contains("fatal error during startup")
                && !rendered.contains("ran out of GPU memory"),
            "{}",
            redacted(&rendered)
        );
        // Nothing says it ended, so it keeps the pending framing.
        assert!(
            rendered.starts_with("Deployment summary (not ready yet)\n")
                && !rendered.contains("failed to start"),
            "{}",
            redacted(&rendered)
        );
    }

    #[test]
    fn a_still_loading_launch_explains_the_missing_smoke_test() {
        // A launch whose model lists but cannot serve yet lands at "running". The
        // smoke test is skipped by design (there is nothing to measure), so the
        // empty metrics rows must be explained rather than left to read as a
        // failed measurement against a healthy server.
        let mut summary = base_summary();
        summary.status = "running".to_owned();
        summary.metrics = SmokeMetrics::default();
        let rendered = render_summary(&summary);
        assert!(
            rendered.contains("not ready yet"),
            "heading: {}",
            redacted(&rendered)
        );
        assert!(
            rendered.contains("no smoke test was run"),
            "the skipped smoke test must be explained: {}",
            redacted(&rendered)
        );
        assert!(
            rendered.contains("still loading"),
            "the user needs to know this resolves on its own: {}",
            redacted(&rendered)
        );
        assert!(rendered.contains("rocm services list"));
    }

    #[test]
    fn throughput_row_is_labelled_approximate() {
        assert!(render_summary(&base_summary()).contains("throughput (approx)"));
    }

    #[test]
    fn notes_are_rendered_when_present() {
        let mut summary = base_summary();
        summary.notes = vec!["selected GPU 0 has low free VRAM".to_owned()];
        assert!(render_summary(&summary).contains("note: selected GPU 0 has low free VRAM"));
    }

    #[test]
    fn oom_signatures_are_detected_case_insensitively() {
        // Asserted through this module's own `oom_memory_note`, not against the
        // shared `rocm-core` predicate directly: a test that only re-checked the
        // core function would stay green with every line of this file reverted,
        // which is what the previous spelling of these two tests did.
        for log_tail in [
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.",
            "HIP OUT OF MEMORY",
            "RuntimeError: CUDA out of memory",
        ] {
            assert!(
                oom_memory_note(
                    "starting",
                    log_tail,
                    false,
                    rocm_core::VllmMemoryReservation::VllmDefault
                )
                .is_some(),
                "a failed serve whose log shows {log_tail:?} must carry the memory note"
            );
        }
    }

    #[test]
    fn unrelated_failures_are_not_flagged_as_oom() {
        for log_tail in [
            "OSError: model weights not found; check the model id",
            "",
            // vLLM's generic EngineCore wrapper is the terminal line for *any*
            // startup crash, not just OOM; treating it as an OOM signature would
            // misreport unrelated failures as memory exhaustion.
            "ERROR Engine core initialization failed",
        ] {
            assert!(
                oom_memory_note(
                    "starting",
                    log_tail,
                    false,
                    rocm_core::VllmMemoryReservation::VllmDefault
                )
                .is_none(),
                "a failure whose log shows {log_tail:?} must not be called an OOM"
            );
        }
    }

    #[test]
    fn oom_note_for_a_launch_that_carried_a_reservation_states_it_and_points_below_it() {
        // The `Chosen` branch: a launch that ran with a fraction (the user's
        // `--gpu-memory-utilization`, or one the caller cannot tell from it) is
        // told that fact and to go below it, not vLLM's ~90% default, and not
        // that `rocm-cli` chose it, which only `SharedMemoryDefault` says.
        let note = oom_memory_note(
            "starting",
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.",
            false,
            rocm_core::VllmMemoryReservation::Chosen(0.6),
        )
        .expect("an OOM failure must produce a note");
        assert!(
            note.contains("ran vLLM with a 0.6 reservation (`--gpu-memory-utilization 0.6`)"),
            "{note}"
        );
        assert!(note.contains("below 0.6"), "{note}");
        assert!(!note.contains("reserves ~90%"), "{note}");
        assert!(!note.contains("rocm-cli already limited"), "{note}");
        assert!(note.contains("ran out of GPU memory"), "{note}");
    }

    #[test]
    fn a_default_that_was_announced_before_the_launch_is_not_advised_again_after_it_runs_out() {
        // The serve-83 shape: `rocm serve` applied the shared-memory default, said so
        // before the launch, and the launch then ran out of memory. The note that
        // announced the default already names the reservation and the flag that
        // changes it, so the out-of-memory note must not repeat it as its own hint.
        let log_path = std::env::temp_dir().join(format!(
            "rocm-oom-note-{}-announced-default.log",
            std::process::id()
        ));
        fs::write(&log_path, "torch.OutOfMemoryError: HIP out of memory\n").expect("write log");
        let reservation = rocm_core::VllmMemoryReservation::SharedMemoryDefault(0.3);
        let announced = crate::serve_recipe::shared_memory_default_note(0.3);
        let cause = |notes: &[String]| {
            launch_ended_cause(
                notes,
                "vllm",
                false,
                "starting",
                Some(&log_path),
                reservation,
            )
            .expect("an OOM failure must produce a cause")
        };

        let with_announcement = cause(std::slice::from_ref(&announced));
        assert!(
            with_announcement.note().contains("ran out of GPU memory"),
            "the note keeps what the announcement could not know: {}",
            with_announcement.note()
        );
        assert!(
            !with_announcement
                .note()
                .contains(reservation.oom_hint().as_ref()),
            "the hint is not repeated after the note that announced the default: {}",
            with_announcement.note()
        );

        // Control: with no announcement in the notes the hint is the note's own, so
        // the assertion above is the de-duplication and not a hint that never came.
        let without_announcement = cause(&[]);
        assert!(
            without_announcement
                .note()
                .contains(reservation.oom_hint().as_ref()),
            "{}",
            without_announcement.note()
        );
        // An announcement of another fraction does not cover this launch's hint.
        let other = cause(&[crate::serve_recipe::shared_memory_default_note(0.2)]);
        assert!(
            other.note().contains(reservation.oom_hint().as_ref()),
            "{}",
            other.note()
        );
    }

    #[test]
    fn oom_note_names_both_memory_knobs_on_a_failed_serve() {
        let note = oom_memory_note(
            "starting",
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.",
            false,
            rocm_core::VllmMemoryReservation::VllmDefault,
        )
        .expect("an OOM failure must produce a note");
        assert!(note.contains("--gpu-memory-utilization"), "{note}");
        assert!(note.contains("--gpu <index>"), "{note}");
        assert!(note.contains("ran out of GPU memory"), "{note}");
        // The knob is not unconditional: when the model simply does not fit, the
        // note must say lowering the reservation will not help and point at a
        // smaller/quantized model, matching the `rocm diagnose` vLLM-OOM entry.
        assert!(
            note.contains("smaller or quantized model"),
            "the note must carry the model-too-large caveat: {note}"
        );
        assert!(
            note.contains("rocm diagnose --symptom"),
            "the note must route the user to the conditional diagnose entry: {note}"
        );
    }

    #[test]
    fn device_row_shown_only_when_known() {
        let without_device = render_summary(&base_summary());
        assert!(
            !without_device.contains("device"),
            "{}",
            redacted(&without_device)
        );

        let mut summary = base_summary();
        summary.device = Some("vulkan gpu 0".to_owned());
        let rendered = render_summary(&summary);
        assert!(
            rendered
                .lines()
                .any(|line| line.trim_start().starts_with("device")
                    && line.trim_end().ends_with("vulkan gpu 0")),
            "{}",
            redacted(&rendered)
        );
    }

    #[test]
    fn backend_rocm_row_names_the_version_after_the_device_and_only_when_reported() {
        let without = render_summary(&base_summary());
        assert!(
            !without.contains("backend ROCm"),
            "an engine with nothing to report adds no row: {}",
            redacted(&without)
        );

        let mut summary = base_summary();
        summary.device = Some("rocm gpu 0".to_owned());
        summary.backend_rocm_version = Some("7.13.0".to_owned());
        let rendered = render_summary(&summary);
        let rows: Vec<&str> = rendered.lines().map(str::trim_start).collect();
        let device = rows
            .iter()
            .position(|line| line.starts_with("device"))
            .expect("the device row");
        assert!(
            rows[device + 1].starts_with("backend ROCm") && rows[device + 1].ends_with("7.13.0"),
            "the backend ROCm row follows the device row: {}",
            redacted(&rendered)
        );
    }

    #[test]
    fn oom_note_is_withheld_for_a_ready_serve_or_a_clean_log() {
        // A serve that became ready is healthy even if the log mentions memory.
        assert_eq!(
            oom_memory_note(
                "ready",
                "torch.OutOfMemoryError: HIP out of memory",
                false,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            None
        );
        // A failure with no OOM signature must not be given memory advice.
        assert_eq!(
            oom_memory_note(
                "starting",
                "OSError: model weights not found",
                false,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            None
        );
        // ...and neither case becomes advisable just because the pre-launch
        // low-VRAM warning already fired.
        assert_eq!(
            oom_memory_note(
                "ready",
                "torch.OutOfMemoryError: HIP out of memory",
                true,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            None
        );
        assert_eq!(
            oom_memory_note(
                "starting",
                "OSError: model weights not found",
                true,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            None
        );
    }

    #[test]
    fn the_shared_hint_is_de_duplicated_without_losing_the_rest_of_the_oom_note() {
        // The pre-launch low-VRAM warning already printed the shared hint
        // verbatim, and low VRAM leading to an OOM is the causal chain this note
        // exists for -- so what must be dropped is that one fragment, not the
        // note. Everything else it carries is information the pre-launch guess
        // does not have: that this attempt actually ran out of GPU memory, the
        // "if the model doesn't fit, lowering the reservation won't help"
        // branch, and the diagnose command with the user's real failing line.
        let log_tail = "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.";
        let note = oom_memory_note(
            "starting",
            log_tail,
            true,
            rocm_core::VllmMemoryReservation::VllmDefault,
        )
        .expect("an OOM failure must still carry a note when the hint was already printed");

        // The hint the pre-launch warning printed appears zero further times...
        assert!(
            !note.contains(rocm_core::VLLM_GPU_MEMORY_UTILIZATION_HINT),
            "the shared hint must not be printed a second time: {note}"
        );
        // ...and the content only this note has must all survive.
        assert!(
            note.contains("ran out of GPU memory"),
            "the note must confirm this attempt really did OOM: {note}"
        );
        assert!(
            note.contains("smaller or quantized model"),
            "the model-too-large branch is absent from the pre-launch hint: {note}"
        );
        assert_eq!(
            quoted_symptom_argument(&note),
            "vllm: torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.",
            "the diagnose command must carry the user's own failing line: {note}"
        );

        // Counted across the whole summary, the hint is printed exactly once:
        // the pre-launch note keeps it, the OOM note does not repeat it.
        let pre_launch = rocm_core::VLLM_GPU_MEMORY_UTILIZATION_HINT.to_owned();
        let printed = [pre_launch, note]
            .iter()
            .filter(|line| line.contains(rocm_core::VLLM_GPU_MEMORY_UTILIZATION_HINT))
            .count();
        assert_eq!(printed, 1, "the shared hint must appear exactly once");
    }

    /// The `--symptom` value the note actually hands the user, read back out of
    /// the rendered text exactly the way a shell would: the note's prose carries
    /// its own apostrophes (`GPU's VRAM`), so the command is extracted from
    /// between its backticks first, then the first `'...'` word inside it.
    fn quoted_symptom_argument(note: &str) -> &str {
        note.split("run `")
            .nth(1)
            .and_then(|rest| rest.split('`').next())
            .expect("the note must print a runnable command")
            .split("--symptom '")
            .nth(1)
            .and_then(|rest| rest.split('\'').next())
            .expect("the command must carry a --symptom value")
    }

    #[test]
    fn an_apostrophe_in_the_failing_line_cannot_break_out_of_the_printed_command() {
        // A realistic vLLM traceback tail: apostrophes are routine in Python
        // error text, and this line scores well above MIN_SCORE_FOR_MATCH
        // (torch.OutOfMemoryError + HIP out of memory), so the "route the user's
        // real line" branch selects it.
        let log_tail = concat!(
            "  File \"/opt/vllm/worker.py\", line 212, in load_model\n",
            "ERROR 09-14 12:00:01 engine.py:389] torch.OutOfMemoryError: HIP out of memory. ",
            "Tried to allocate 7.21 GiB. GPU 0 can't allocate the model's weights.\n"
        );
        let note = oom_memory_note(
            "starting",
            log_tail,
            false,
            rocm_core::VllmMemoryReservation::VllmDefault,
        )
        .expect("an OOM failure must carry a note");

        // The rendered command must be one intact single-quoted argument: no
        // byte the vLLM subprocess printed may close the quote and land outside
        // it in a command the note invites the user to paste.
        let command = note
            .split("run `")
            .nth(1)
            .and_then(|rest| rest.split('`').next())
            .expect("the note must print a runnable command");
        assert_eq!(
            command.matches('\'').count(),
            2,
            "the --symptom argument must stay a single balanced quoted word: {command}"
        );
        // Pin which branch ran, not just that no apostrophe survived: "contains
        // no `'`" also holds if the apostrophes were silently deleted from the
        // user's line, which is the escaping-style behaviour the fallback exists
        // to avoid. Rejection means the canonical symptom, exactly.
        let symptom = quoted_symptom_argument(&note);
        assert_eq!(
            symptom,
            rocm_core::VLLM_OOM_CANONICAL_SYMPTOM,
            "a quote-bearing line must be rejected in favour of the canonical symptom, \
             not silently rewritten: {symptom:?}"
        );
        // ...and the command it does print must still report a cause.
        assert!(
            rocm_core::vllm_oom_symptom_is_diagnosable(symptom),
            "the fallback symptom must still be diagnosable: {symptom:?}"
        );
    }

    #[test]
    fn control_bytes_from_the_log_never_reach_the_printed_command() {
        // vLLM's logger colourises; an ANSI-coloured OOM line must not repaint
        // the user's terminal from inside rocm-cli's own serve summary.
        let log_tail = "\u{1b}[31mRuntimeError: HIP out of memory\u{1b}[0m\u{7}";
        let note = oom_memory_note(
            "starting",
            log_tail,
            false,
            rocm_core::VllmMemoryReservation::VllmDefault,
        )
        .expect("an OOM failure must carry a note");
        assert!(
            !note.chars().any(|c| c.is_control() && c != '\n'),
            "no control byte may survive into the printed note: {note:?}"
        );
        // Pin the exact value rather than the absence of a few fragments: an
        // absence check cannot fail for the defect it names, since a stripper
        // that drops only the escape byte and the `[` leaves `31m`/`0m` behind,
        // which contains neither `[31m` nor `[0m` and carries no control byte.
        let symptom = quoted_symptom_argument(&note);
        assert_eq!(
            symptom,
            rocm_core::VLLM_OOM_CANONICAL_SYMPTOM,
            "a control-byte-bearing line must be rejected in favour of the canonical \
             symptom, not stripped into a lookalike: {symptom:?}"
        );
    }

    #[test]
    fn oom_note_quotes_a_clean_failing_line_verbatim() {
        // The guard must not cost the common case its own error text: a line
        // with no quote and no control byte is still routed into the command.
        let note = oom_memory_note(
            "starting",
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.",
            false,
            rocm_core::VllmMemoryReservation::VllmDefault,
        )
        .expect("an OOM failure must carry a note");
        assert_eq!(
            quoted_symptom_argument(&note),
            "vllm: torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB."
        );
    }

    #[test]
    fn oom_note_renders_in_the_summary_notes() {
        let mut summary = base_summary();
        summary.status = "starting".to_owned();
        if let Some(note) = oom_memory_note(
            &summary.status,
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.",
            false,
            rocm_core::VllmMemoryReservation::VllmDefault,
        ) {
            summary.notes.push(note);
        }
        let rendered = render_summary(&summary);
        assert!(rendered.contains("note: the serve attempt ran out of GPU memory"));
        assert!(rendered.contains("--gpu-memory-utilization"));
    }

    #[test]
    fn api_key_client_config_shown_only_when_present() {
        // Loopback / no key: the summary must not mention an api key at all.
        let plain = render_summary(&base_summary());
        assert!(!plain.contains("api key"), "{}", redacted(&plain));

        // Public bind: the key is shown once as secure client config.
        let mut summary = base_summary();
        summary.api_key = Some("endpoint-secret".to_owned());
        let rendered = render_summary(&summary);
        assert!(
            rendered.contains("api key: endpoint-secret"),
            "{}",
            redacted(&rendered)
        );
        assert!(
            rendered.contains("shown only now"),
            "{}",
            redacted(&rendered)
        );
    }

    #[test]
    fn compute_metrics_derives_ttft_and_throughput() {
        let start = Instant::now();
        let first = start + Duration::from_millis(200);
        let last = first + Duration::from_millis(500);
        let metrics = compute_metrics(start, Some(first), Some(last), 11);
        assert_eq!(metrics.ttft, Some(Duration::from_millis(200)));
        // 10 tokens after the first over 0.5s => 20 tok/s.
        let tps = metrics.gen_tps.expect("throughput present");
        assert!((tps - 20.0).abs() < 0.001, "unexpected tps {tps}");
    }

    #[test]
    fn compute_metrics_without_tokens_is_empty() {
        let start = Instant::now();
        assert_eq!(
            compute_metrics(start, None, None, 0),
            SmokeMetrics::default()
        );
    }

    #[test]
    fn compute_metrics_single_token_has_ttft_but_no_throughput() {
        let start = Instant::now();
        let first = start + Duration::from_millis(120);
        let metrics = compute_metrics(start, Some(first), Some(first), 1);
        assert_eq!(metrics.ttft, Some(Duration::from_millis(120)));
        assert_eq!(metrics.gen_tps, None);
    }

    #[test]
    fn launch_ended_cause_reads_the_failed_serve_log_and_names_the_knobs() {
        // A managed vLLM serve that died on VRAM lands not-ready with the OOM
        // traceback only in its log; the note must be recovered from that log.
        let log_path =
            std::env::temp_dir().join(format!("rocm-oom-note-{}-hit.log", std::process::id()));
        fs::write(
            &log_path,
            "loading weights\ntorch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.\n",
        )
        .expect("write log");
        let notes = notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path));
        let _ = fs::remove_file(&log_path);
        assert!(
            notes
                .iter()
                .any(|entry| entry.contains("--gpu-memory-utilization")
                    && entry.contains("--gpu <index>")),
            "the OOM note must name both memory knobs: {notes:?}"
        );
    }

    const GPU_FAULT_LOG: &str = "INFO loading weights\n\
        (EngineCore pid=7) ERROR HSA_STATUS_ERROR_EXCEPTION: hardware exception\n\
        (EngineCore pid=7) ERROR EngineCore failed to start.\n";

    #[test]
    fn the_note_names_the_cause_under_the_wrapper_not_the_wrapper() {
        // vLLM logs the wrapper first and the traceback with the cause after it;
        // the note quotes the cause. With no cause beside it, the wrapper is what
        // there is to quote.
        let with_cause = "(EngineCore pid=7) ERROR EngineCore failed to start.\n\
                          Traceback (most recent call last):\n\
                          RuntimeError: HIP error: hipErrorIllegalAddress\n";
        let note = fatal_startup_note("starting", with_cause).expect("a fatal note");
        assert!(
            note.contains("`RuntimeError: HIP error: hipErrorIllegalAddress`"),
            "{note}"
        );
        assert!(!note.contains("EngineCore failed to start"), "{note}");

        let alone = "(EngineCore pid=7) ERROR EngineCore failed to start.\n";
        let note = fatal_startup_note("starting", alone).expect("a fatal note");
        assert!(note.contains("EngineCore failed to start"), "{note}");
    }

    #[test]
    fn a_fatal_engine_error_is_named_in_the_failed_launch_note() {
        let dir = tempfile::tempdir().expect("scratch dir");
        let log_path = dir.path().join("vllm.log");
        fs::write(&log_path, GPU_FAULT_LOG).expect("log");

        let notes = notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path));

        let [note] = notes.as_slice() else {
            panic!("one note expected, got {notes:?}");
        };
        assert!(
            note.contains("HSA_STATUS_ERROR_EXCEPTION: hardware exception"),
            "the first fatal line is the cause: {note}"
        );
        assert!(
            !note.contains("GPU memory"),
            "a GPU fault is not an out-of-memory failure: {note}"
        );
    }

    #[test]
    fn the_fatal_note_applies_only_to_a_vllm_launch_that_failed_to_become_ready() {
        let dir = tempfile::tempdir().expect("scratch dir");
        let log_path = dir.path().join("vllm.log");
        fs::write(&log_path, GPU_FAULT_LOG).expect("log");

        for (case, engine, already_running, status) in [
            ("a ready launch", "vllm", false, "ready"),
            ("another engine", "lemonade", false, "starting"),
            ("a reused service", "vllm", true, "starting"),
        ] {
            assert!(
                notes_with_cause(Vec::new(), engine, already_running, status, Some(&log_path))
                    .is_empty(),
                "{case}"
            );
        }
        fs::write(&log_path, "INFO Application startup complete.\n").expect("log");
        assert!(
            notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path)).is_empty(),
            "a log with no fatal line"
        );
    }

    #[test]
    fn an_out_of_memory_death_gets_the_memory_note_and_not_a_second_fatal_one() {
        let dir = tempfile::tempdir().expect("scratch dir");
        let log_path = dir.path().join("vllm.log");
        fs::write(
            &log_path,
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.\n\
             (EngineCore pid=7) ERROR EngineCore failed to start.\n",
        )
        .expect("log");

        let notes = notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path));

        let [note] = notes.as_slice() else {
            panic!("one note expected, got {notes:?}");
        };
        assert!(note.contains("ran out of GPU memory"), "{note}");
    }

    #[test]
    fn ended_launch_cause_lets_the_memory_signature_win_over_the_engine_core_wrapper() {
        let wrapper = "(EngineCore pid=7) ERROR EngineCore failed to start.\n";
        let oom = format!("torch.OutOfMemoryError: HIP out of memory.\n{wrapper}");
        let gpu_fault =
            format!("(EngineCore pid=7) ERROR HSA_STATUS_ERROR_EXCEPTION: x\n{wrapper}");

        let cause = ended_launch_cause(
            "starting",
            &oom,
            false,
            rocm_core::VllmMemoryReservation::VllmDefault,
        )
        .expect("a cause");
        assert!(
            matches!(&cause, EndedLaunchCause::OutOfMemory(note) if note.contains("ran out of GPU memory")),
            "{cause:?}"
        );
        let cause = ended_launch_cause(
            "starting",
            &gpu_fault,
            false,
            rocm_core::VllmMemoryReservation::VllmDefault,
        )
        .expect("a cause");
        assert!(
            matches!(&cause, EndedLaunchCause::FatalEngineError(note) if note.contains("HSA_STATUS_ERROR_EXCEPTION")),
            "{cause:?}"
        );
        // The wrapper alone is still a fatal engine error.
        assert!(matches!(
            ended_launch_cause(
                "starting",
                wrapper,
                false,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            Some(EndedLaunchCause::FatalEngineError(_))
        ));
        // Not a launch that failed to become ready, or a healthy log.
        assert_eq!(
            ended_launch_cause(
                "ready",
                &oom,
                false,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            None
        );
        assert_eq!(
            ended_launch_cause(
                "starting",
                "INFO Application startup complete.\n",
                false,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            None
        );
        // The pre-launch hint only reshapes the memory note's text, never the verdict.
        assert!(matches!(
            ended_launch_cause(
                "starting",
                &oom,
                true,
                rocm_core::VllmMemoryReservation::VllmDefault
            ),
            Some(EndedLaunchCause::OutOfMemory(_))
        ));
    }

    #[test]
    fn the_fatal_note_never_breaks_out_of_its_backticks() {
        let note = fatal_startup_note("starting", "ERROR HSA_STATUS_ERROR_X: `rm -rf` ran\n")
            .expect("a fatal line");
        assert!(
            note.contains("`ERROR HSA_STATUS_ERROR_X: 'rm -rf' ran`"),
            "{note}"
        );
    }

    #[test]
    fn launch_ended_cause_is_withheld_when_it_does_not_apply() {
        let log_path =
            std::env::temp_dir().join(format!("rocm-oom-note-{}-miss.log", std::process::id()));
        fs::write(&log_path, "torch.OutOfMemoryError: HIP out of memory\n").expect("write log");

        // A ready serve is healthy even if the log mentions memory.
        assert!(notes_with_cause(Vec::new(), "vllm", false, "ready", Some(&log_path)).is_empty());
        // A non-vLLM engine has no `--gpu-memory-utilization` to reach for, so a
        // failed Lemonade launch whose log happens to carry an allocator OOM
        // signature — a kernel OOM killer, a sibling process, ROCm's own
        // allocator under a different engine — must be given no note at all.
        // This is the regression that stayed green while the gate was a boolean
        // the caller computed: showing a Lemonade failure a flag Lemonade does
        // not accept. The engine name is the only input distinguishing the two
        // calls below, so this pair kills the gate.
        assert!(
            notes_with_cause(Vec::new(), "lemonade", false, "starting", Some(&log_path)).is_empty(),
            "a failed non-vLLM launch must never be shown vLLM's memory knobs"
        );
        assert!(
            !notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path)).is_empty(),
            "the same log under vLLM must produce the note, or the line above proves nothing"
        );
        // A missing log gives no signal to branch on.
        assert!(notes_with_cause(Vec::new(), "vllm", false, "starting", None).is_empty());

        // A failure whose log carries no OOM signature is left alone.
        fs::write(&log_path, "OSError: model weights not found\n").expect("rewrite log");
        assert!(
            notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path)).is_empty()
        );
        let _ = fs::remove_file(&log_path);
    }

    #[test]
    fn launch_ended_cause_is_withheld_for_a_healthy_still_loading_service() {
        // `running` means the endpoint is up and the model is still loading
        // normally — a healthy state deliberately kept distinct from `starting`
        // so `rocmd` does not restart a slow-loading model. An OOM string left in
        // its log tail (e.g. from an earlier probe) must NOT be reported as this
        // serve having "run out of GPU memory".
        let log_path =
            std::env::temp_dir().join(format!("rocm-oom-note-{}-running.log", std::process::id()));
        fs::write(
            &log_path,
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.\n",
        )
        .expect("write log");
        let notes = notes_with_cause(Vec::new(), "vllm", false, "running", Some(&log_path));
        let _ = fs::remove_file(&log_path);
        assert!(
            notes.is_empty(),
            "a healthy still-loading `running` service must not get the OOM note: {notes:?}"
        );
    }

    #[test]
    fn launch_ended_cause_ignores_an_already_running_services_log() {
        // Re-issuing `serve` against a service another invocation already
        // launched must never blame *this* invocation for that other process's
        // failure — even when its log carries a real OOM signature and the
        // reused record's status is not yet "ready".
        let log_path = std::env::temp_dir().join(format!(
            "rocm-oom-note-{}-already-running.log",
            std::process::id()
        ));
        fs::write(
            &log_path,
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.\n",
        )
        .expect("write log");
        let notes = notes_with_cause(Vec::new(), "vllm", true, "starting", Some(&log_path));
        let _ = fs::remove_file(&log_path);
        assert!(
            notes.is_empty(),
            "an already-running service's log must not be attributed to this invocation: {notes:?}"
        );
    }

    #[test]
    fn launch_ended_cause_prints_the_shared_hint_exactly_once() {
        // The pre-launch low-VRAM warning fired, the user proceeded, and the
        // launch then OOMed -- the exact causal chain this note exists for. The
        // shared hint must not be printed twice, but the note itself must still
        // appear: it is the only place that confirms the attempt *did* run out
        // of GPU memory, carries the model-too-large branch, and hands over the
        // diagnose command with the user's own failing line.
        let log_path =
            std::env::temp_dir().join(format!("rocm-oom-note-{}-dedup.log", std::process::id()));
        fs::write(
            &log_path,
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.\n",
        )
        .expect("write log");
        let pre_launch_notes = vec![
            "selected GPU 0 has low free VRAM".to_owned(),
            rocm_core::VLLM_GPU_MEMORY_UTILIZATION_HINT.to_owned(),
        ];
        let notes = notes_with_cause(
            pre_launch_notes.clone(),
            "vllm",
            false,
            "starting",
            Some(&log_path),
        );
        let _ = fs::remove_file(&log_path);

        // The hint text appears exactly once across the whole summary.
        let hinting = notes
            .iter()
            .filter(|note| note.contains(rocm_core::VLLM_GPU_MEMORY_UTILIZATION_HINT))
            .count();
        assert_eq!(
            hinting, 1,
            "the shared hint must be printed exactly once: {notes:?}"
        );

        // ...and the OOM note is still added, with the content the pre-launch
        // warning cannot carry.
        assert_eq!(
            notes.len(),
            pre_launch_notes.len() + 1,
            "the OOM note must still be appended, not suppressed: {notes:?}"
        );
        let oom_note = notes.last().expect("the OOM note is the appended note");
        assert!(
            oom_note.contains("ran out of GPU memory"),
            "the note must confirm this attempt really did OOM: {oom_note}"
        );
        assert!(
            oom_note.contains("smaller or quantized model"),
            "the model-too-large branch must survive de-duplication: {oom_note}"
        );
        assert!(
            oom_note.contains(
                "rocm diagnose --symptom 'vllm: torch.OutOfMemoryError: HIP out of memory."
            ),
            "the note must route the user's real failing line to diagnose: {oom_note}"
        );
    }

    #[test]
    fn launch_ended_cause_reads_the_shared_engine_tail_budget() {
        // The serve summary must read the same tail budget the engine's own OOM
        // surfaces use (`rocm_engine_protocol::DEFAULT_LOG_TAIL_LINES`) so the two
        // surfaces never disagree on what counts as "the tail" of a failed
        // launch. Plant the OOM signature on the oldest line still inside that
        // window (it must fire), then push it one line past the window (it must
        // fall silent) — pinning the read to the shared constant rather than a
        // drifting literal.
        let budget = rocm_engine_protocol::DEFAULT_LOG_TAIL_LINES;
        let oom_line = "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.";

        // OOM on the oldest line that still fits in the last `budget` lines.
        let in_window = std::iter::once(oom_line)
            .chain(std::iter::repeat_n("shutting down worker", budget - 1))
            .collect::<Vec<_>>()
            .join("\n");
        let log_path = std::env::temp_dir().join(format!(
            "rocm-oom-note-{}-in-window.log",
            std::process::id()
        ));
        fs::write(&log_path, format!("{in_window}\n")).expect("write log");
        let notes = notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path));
        let _ = fs::remove_file(&log_path);
        assert!(
            notes
                .iter()
                .any(|entry| entry.contains("--gpu-memory-utilization")),
            "an OOM line inside the shared tail budget must still surface the note: {notes:?}"
        );

        // Push the OOM line one row past the window: it must scroll out of view.
        let out_of_window = std::iter::once(oom_line)
            .chain(std::iter::repeat_n("shutting down worker", budget))
            .collect::<Vec<_>>()
            .join("\n");
        let log_path = std::env::temp_dir().join(format!(
            "rocm-oom-note-{}-out-window.log",
            std::process::id()
        ));
        fs::write(&log_path, format!("{out_of_window}\n")).expect("write log");
        let notes = notes_with_cause(Vec::new(), "vllm", false, "starting", Some(&log_path));
        let _ = fs::remove_file(&log_path);
        assert!(
            notes.is_empty(),
            "an OOM line beyond the shared tail budget must not surface the note: {notes:?}"
        );
    }

    fn failed_summary(reason: &str) -> DeploymentSummary {
        let mut summary = base_summary();
        summary.metrics = SmokeMetrics::default();
        summary.smoke_failure = Some(reason.to_owned());
        summary
    }

    #[test]
    fn a_failed_smoke_test_is_not_presented_as_ready_and_says_why() {
        let rendered = render_summary(&failed_summary("connection closed mid-response"));
        assert!(rendered.starts_with("Deployment summary (smoke test failed)\n"));
        assert!(rendered.contains("status               started, smoke test failed"));
        assert!(!rendered.contains("status               ready"));
        assert!(rendered.contains("time to first token  n/a"));
        assert!(rendered.contains("throughput (approx)  n/a"));
        assert!(rendered.contains("connection closed mid-response"));
        // That the named commands exist and parse is
        // `the_commands_the_failure_note_names_exist_and_parse`.
        assert!(rendered.contains("check `rocm logs --service vllm-qwen-1720000000`"));
        // The hedge: the note must not claim the server is broken, only that it
        // may be unable to serve.
        assert!(rendered.contains("; the server may not be able to serve requests"));
        // The id goes through the shared hint, so one that needs quoting is
        // quoted here as in the summary's other notes.
        let mut hostile = failed_summary("connection closed mid-response");
        hostile.service_id = "svc $(id)".to_owned();
        let rendered = render_summary(&hostile);
        // No `{rendered}` in the failure message: the rendered summary can
        // carry an endpoint key, so it is not printed, like the asserts above.
        assert!(rendered.contains("check `rocm logs --service 'svc $(id)'`"));
    }

    #[test]
    fn a_passing_or_skipped_smoke_test_adds_no_failure_note() {
        let passed = render_summary(&base_summary());
        assert!(passed.starts_with("Deployment summary\n"));
        assert!(!passed.contains("smoke test"));
        // `--no-smoke-test`: default metrics, no failure recorded.
        let mut skipped = base_summary();
        skipped.metrics = SmokeMetrics::default();
        let skipped = render_summary(&skipped);
        assert!(skipped.starts_with("Deployment summary\n"));
        assert!(!skipped.contains("smoke test"));
        assert!(skipped.contains("status               ready"));
    }

    #[test]
    fn an_already_running_summary_ignores_a_smoke_failure() {
        let mut summary = failed_summary("boom");
        summary.already_running = true;
        let rendered = render_summary(&summary);
        assert!(rendered.starts_with("Deployment summary (already running)\n"));
        assert!(!rendered.contains("smoke test"));
    }

    #[test]
    fn smoke_outcome_splits_into_summary_fields() {
        let metrics = SmokeMetrics {
            ttft: Some(Duration::from_millis(5)),
            gen_tps: None,
        };
        assert_eq!(
            SmokeOutcome::Measured(metrics.clone()).into_parts(),
            (metrics, None)
        );
        assert_eq!(
            SmokeOutcome::Failed("x".to_owned()).into_parts(),
            (SmokeMetrics::default(), Some("x".to_owned()))
        );
    }

    #[test]
    fn failure_reason_is_one_line_without_control_characters_and_capped() {
        let reason = one_line_reason("HTTP 500\r\n{\"error\":\t\"boom\"}\u{1b}[31m red\u{7}\n\n");
        assert!(
            !reason.chars().any(char::is_control),
            "a control character survived"
        );
        assert_eq!(reason, "HTTP 500 {\"error\": \"boom\"} red");
        let long = one_line_reason(&"x".repeat(5000));
        assert_eq!(long.chars().count(), SMOKE_FAILURE_MAX_CHARS + 3);
        assert!(long.ends_with("..."));
        assert_eq!(one_line_reason("short"), "short");
    }

    #[test]
    fn failure_reason_cap_holds_at_its_boundary() {
        // Exactly the cap is kept whole; one more is cut and marked.
        let at_cap = "y".repeat(SMOKE_FAILURE_MAX_CHARS);
        assert!(
            one_line_reason(&at_cap) == at_cap,
            "a reason of exactly the cap must be kept unchanged"
        );
        let over = "y".repeat(SMOKE_FAILURE_MAX_CHARS + 1);
        assert!(
            one_line_reason(&over) == format!("{at_cap}..."),
            "a reason one character over the cap must be cut to the cap plus an ellipsis"
        );
    }

    /// The plain-language overflow rewrite is longer than the cap, and the cap
    /// used to cut it mid-word: `…Try a more specific questio...`, with the
    /// remedy gone. Driven from `context_overflow_message`'s real output on a
    /// real refusal body, so a change to either the sentence or the cap is
    /// caught, and asserted against literal text rather than against the
    /// sentence recomputed here, which would agree with itself however it was
    /// cut.
    #[test]
    fn a_context_overflow_rewrite_reaches_the_summary_whole() {
        let rewritten = rocm_dash_core::chat_error::context_overflow_message(
            "local provider returned HTTP/1.1 400 Bad Request: \
             {\"error\":{\"type\":\"exceed_context_size_error\",\
             \"n_prompt_tokens\":53820,\"n_ctx\":32768}}",
        )
        .expect("the body names the overflow type");
        assert!(
            rewritten.chars().count() > SMOKE_FAILURE_MAX_CHARS,
            "the premise of this test is that the sentence is over the cap, \
             and it is {} characters",
            rewritten.chars().count()
        );
        let reason = one_line_reason(&rewritten);
        assert!(
            reason.ends_with("use a model served with a larger context."),
            "the remedy is the half a reader acts on and must survive:\n{reason}"
        );
        assert!(
            !reason.contains("..."),
            "the rewrite is our own bounded text and must not be marked cut:\n{reason}"
        );
        assert!(
            reason.contains("(53,820 of 32,768 tokens)"),
            "the counts the engine refused with must still be there:\n{reason}"
        );
    }

    /// The exemption is for that sentence, not for length: an engine body that
    /// merely opens the same way is still untrusted and still capped.
    #[test]
    fn a_body_that_only_opens_like_the_rewrite_is_still_capped() {
        let imposter = format!(
            "This request is larger than the model's context window{}",
            "!".repeat(500)
        );
        let reason = one_line_reason(&imposter);
        assert_eq!(reason.chars().count(), SMOKE_FAILURE_MAX_CHARS + 3);
        assert!(reason.ends_with("..."));
    }

    #[test]
    fn failure_reason_cannot_add_a_backtick_quoted_command_to_the_note() {
        // A chunk-size line the engine sent is quoted in the provider's error.
        let reason = one_line_reason("invalid local provider chunk size `run `rocm stop` now`");
        assert!(!reason.contains('`'));
        assert_eq!(
            reason,
            "invalid local provider chunk size 'run 'rocm stop' now'"
        );
        let rendered = render_summary(&failed_summary(&reason));
        let note = rendered
            .lines()
            .find(|line| line.contains("the smoke test could not complete"))
            .expect("failure note present");
        // Constant message: `note` derives from a type that carries an API key.
        assert!(
            note.split('`').skip(1).step_by(2).count() == 1,
            "the note must hold exactly one backtick-quoted command"
        );
    }

    #[test]
    fn failure_reason_keeps_the_text_after_a_cut_off_escape_sequence() {
        // A capture cut mid-sequence must not eat the first real character after
        // it: the line break has to reach the escape scanner as a break, not as
        // a space it would read as part of the sequence.
        for (raw, expected) in [
            ("\u{1b}[31\nHTTP 500", "HTTP 500"),
            ("\u{1b}\nHTTP 500", "HTTP 500"),
            ("\u{1b}[31mHTTP 500", "HTTP 500"),
            ("\u{1b}[31m\nHTTP 500", "HTTP 500"),
            ("HTTP\r\n500", "HTTP 500"),
        ] {
            assert!(
                one_line_reason(raw) == expected,
                "an escape sequence in the engine's message ate or kept the wrong text"
            );
        }
    }

    #[test]
    fn failure_reason_drops_unicode_format_characters() {
        // U+202E (right-to-left override) reorders how the rest of the line
        // renders; U+200B and U+FEFF are invisible; U+2028 breaks the row. None
        // is matched by `char::is_control`.
        let reason = one_line_reason("evil\u{202e}txt\u{200b}.\u{feff}exe\u{2028}next");
        assert_eq!(reason, "eviltxt.exe next");
        assert!(
            !reason
                .chars()
                .any(rocm_core::terminal::is_control_or_format)
        );
    }

    #[test]
    fn the_commands_the_failure_note_names_exist_and_parse() {
        use clap::Parser as _;
        let rendered = render_summary(&failed_summary("boom"));
        let note = rendered
            .lines()
            .find(|line| line.contains("the smoke test could not complete"))
            .expect("failure note present");
        let commands: Vec<&str> = note.split('`').skip(1).step_by(2).collect();
        // Constant messages only: `commands` is derived from `render_summary`,
        // whose input type carries an API key field, and echoing that output
        // trips CodeQL's `rust/cleartext-logging`.
        assert!(
            commands == ["rocm logs --service vllm-qwen-1720000000"],
            "the failure note must name exactly the log command"
        );
        for command in commands {
            assert!(
                crate::Cli::try_parse_from(command.split_whitespace()).is_ok(),
                "a command named in the failure note is not one rocm accepts"
            );
        }
    }
}
