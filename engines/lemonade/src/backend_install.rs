// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Installing a llama.cpp backend through `lemond`'s `POST /api/v1/install`
//! event stream, so rocm-cli renders the progress itself.
//!
//! The install used to run `lemonade backends install` and inherit its output.
//! That command is only a client of this same endpoint, and it draws a bar only
//! for a file whose first event carries a size, and the 3.3 GB backend in
//! ROCMAI-788 printed `Total:` and then nothing for half an hour.
//! Calling the endpoint here puts the stream's per-file bytes in front of
//! [`StepProgress`], which writes them with a heartbeat for the quiet stretches
//! (see `rocm_core::step_progress`).
//!
//! The request and the events are those of Lemonade 2026.44.1 and 2026.47.1, the
//! version `rocm_deps::LEMONADE_VERSION` pins: `{"recipe", "backend", "stream": true,
//! "force": false}` in, `progress`, `complete` and `error` server-sent events
//! out, an HTTP error status for a request it refuses before streaming. They
//! are read from Lemonade's source at both tags. At 2026.44.1:
//! `Server::handle_install` and `Server::stream_download_operation` in
//! `src/cpp/server/server.cpp` for the request and the events. At 2026.47.1 the
//! same server logic sits behind a route-class refactor instead, unchanged in
//! substance: `InstallRoute::handle` in
//! `src/cpp/server/routes/lemonade/backends/install.cpp` for the request, and
//! `DownloadManager::stream` and `progress_to_json` in
//! `src/cpp/server/services/download_manager.cpp` for the events. Both tags agree
//! in `LemonadeClient::install_backend` and `parse_sse_progress` in
//! `src/cpp/cli/lemonade_client.cpp`, for what the CLI itself sent and drew. The
//! request fields and the event names and field names this module reads
//! (`file`, `file_index`, `total_files`, `bytes_downloaded`, `bytes_total`,
//! `error`) are unchanged between the two tags. A newer pin still means reading
//! that contract again: `the_install_request_body_is_pinned` holds the request
//! side only against the literal written here, so it cannot notice a change in
//! Lemonade.

use std::io::{self, BufRead, BufReader};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use rocm_core::format_http_base_url;
use rocm_core::step_progress::{ProgressConfig, Sample, StepProgress};
use serde_json::{Value, json};

use crate::LLAMACPP_RECIPE;
use crate::process::LEMONADE_API_KEY_ENV;

const INSTALL_PATH: &str = "/api/v1/install";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// The longest the stream may send nothing before the install is given up on.
///
/// Lemonade sends an event as its downloader reports progress and nothing while it
/// unpacks a finished file. On the ROCm wheel path the downloader is `pip`, which
/// gives one event as it starts each wheel (`parse_pip_download_line` in
/// `src/cpp/server/backends/backend_utils.cpp`) and none while a large wheel
/// downloads. Nothing in this repository bounds how long either takes, so the limit
/// is a chosen margin and not a derived figure. It is what ends an install whose server accepted the request and then
/// stopped answering (a hung downloader, a stalled host): the connection stays open,
/// so nothing else would end it, and `rocm serve` would wait for good. A `lemond`
/// that exits closes the socket, which ends the stream without this limit.
const INSTALL_STALL_TIMEOUT: Duration = Duration::from_mins(15);

// Declared in every build so a test can tie them to the end-to-end steps; only the
// hook build reads them.
#[cfg_attr(not(feature = "e2e-test-hooks"), allow(dead_code))]
const STALL_TIMEOUT_TEST_ENV: &str = "ROCM_E2E_LEMONADE_INSTALL_STALL_MS";
#[cfg_attr(not(feature = "e2e-test-hooks"), allow(dead_code))]
const PROGRESS_PERIOD_TEST_ENV: &str = "ROCM_E2E_LEMONADE_PROGRESS_PERIOD_MS";

/// Install the `backend` of the llama.cpp recipe through the `lemond` listening
/// on `host:port`, reporting on stderr.
pub(crate) fn run_lemonade_backend_install(
    host: &str,
    port: u16,
    backend: &str,
    api_key: Option<&str>,
) -> Result<()> {
    install_over_endpoint(&format_http_base_url(host, port), backend, api_key)
}

/// The key the install request presents ([`install_api_key`]), read from the
/// environment once. A caller that retries the install resolves it before the first
/// attempt: a key that cannot be sent fails the same way every time, and a retry
/// would only repeat it.
pub(crate) fn resolve_install_api_key() -> Result<Option<String>> {
    let managed = rocm_engine_protocol::resolve_endpoint_api_key();
    // The managed key governs, so the environment is not even read when there is one.
    let inherited = if managed.is_some() {
        None
    } else {
        match std::env::var(LEMONADE_API_KEY_ENV) {
            Ok(key) => Some(key),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => bail!(
                "{LEMONADE_API_KEY_ENV} is not valid Unicode, so it cannot be sent in an HTTP \
                 header; {KEY_ADVICE}"
            ),
        }
    };
    install_api_key(managed, inherited)
}

const KEY_ADVICE: &str = "use a key made only of visible ASCII characters";

/// The key the install request presents: the one `rocm serve` manages for its
/// endpoint, else the `LEMONADE_API_KEY` this process inherited.
///
/// The `lemond` this talks to was started from this process's environment, with
/// `LEMONADE_API_KEY` replaced by the managed key where there is one
/// (`lemonade_process_environment_vars` in `process.rs`), so it requires whichever
/// of the two this picks. `lemonade backends install`, which this request replaces,
/// binds its `--api-key` option to that variable (`src/cpp/cli/main.cpp`).
///
/// A key the HTTP client cannot send is an error that names where the key came
/// from, never the key, and not "no key": a `lemond` started with that key requires
/// it, so a request without it is a 401 that names nothing, and sending it makes the
/// client fail with the header line, secret included, in its message. What the
/// client accepts is visible ASCII, space and tab ([`key_fits_a_header`]).
fn install_api_key(managed: Option<String>, inherited: Option<String>) -> Result<Option<String>> {
    let (key, source) = match (managed, inherited) {
        (Some(key), _) => (key, "the endpoint API key"),
        (None, Some(key)) if !key.is_empty() => (key, LEMONADE_API_KEY_ENV),
        _ => return Ok(None),
    };
    if !key_fits_a_header(&key) {
        bail!("{source} holds a character that cannot be sent in an HTTP header; {KEY_ADVICE}");
    }
    Ok(Some(key))
}

/// Whether `key` can follow `Bearer ` in a header value as `ureq` 2.12 writes it,
/// which takes only space, tab and the visible ASCII range
/// (`ureq::Error::BadHeader` is what it raises otherwise).
fn key_fits_a_header(key: &str) -> bool {
    key.bytes()
        .all(|byte| byte == b' ' || byte == b'\t' || (0x21..=0x7e).contains(&byte))
}

/// The label of the install's progress lines. The end-to-end steps spell it again
/// (`BACKEND_INSTALL_LABEL` in `lemonade_install_steps.rs`), which cannot import it.
fn progress_label(backend: &str) -> String {
    format!("Installing Lemonade {LLAMACPP_RECIPE}:{backend} backend")
}

/// [`run_lemonade_backend_install`] against a whole endpoint URL.
fn install_over_endpoint(endpoint: &str, backend: &str, api_key: Option<&str>) -> Result<()> {
    let (stall, config) = install_timing();
    let progress = StepProgress::start_with(
        &progress_label(backend),
        config,
        Box::new(std::io::stderr()),
    );
    install_backend_at(endpoint, backend, api_key, stall, &progress)
}

#[cfg(feature = "e2e-test-hooks")]
fn install_timing() -> (Duration, ProgressConfig) {
    let millis = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .map(Duration::from_millis)
    };
    let mut config = ProgressConfig::default();
    if let Some(period) = millis(PROGRESS_PERIOD_TEST_ENV) {
        config.heartbeat_period = period;
        config.min_progress_interval = period / 2;
    }
    (
        millis(STALL_TIMEOUT_TEST_ENV).unwrap_or(INSTALL_STALL_TIMEOUT),
        config,
    )
}

/// How long a scripted install waits after it has finished before the process
/// ends: two heartbeat periods, so a progress thread that was not stopped has
/// time to write a line a scenario can see.
#[cfg(feature = "e2e-test-hooks")]
pub(crate) fn scripted_wait_after_install() -> Duration {
    2 * install_timing().1.heartbeat_period
}

#[cfg(not(feature = "e2e-test-hooks"))]
fn install_timing() -> (Duration, ProgressConfig) {
    (INSTALL_STALL_TIMEOUT, ProgressConfig::default())
}

fn install_request_body(backend: &str) -> Value {
    json!({
        "recipe": LLAMACPP_RECIPE,
        "backend": backend,
        "stream": true,
        "force": false,
    })
}

/// Send the install request to `endpoint` and follow its event stream to the
/// end, which is where the install is finished ([`follow_install_stream`]).
fn install_backend_at(
    endpoint: &str,
    backend: &str,
    api_key: Option<&str>,
    stall: Duration,
    progress: &StepProgress,
) -> Result<()> {
    let url = format!("{endpoint}{INSTALL_PATH}");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(CONNECT_TIMEOUT)
        .timeout_read(stall)
        .build();
    let mut request = agent.post(&url).set("Accept", "text/event-stream");
    if let Some(key) = api_key {
        request = request.set("Authorization", &format!("Bearer {key}"));
    }
    let response = match request.send_json(install_request_body(backend)) {
        Ok(response) => response,
        Err(ureq::Error::Status(code, response)) => bail!(
            "Lemonade refused to install the {LLAMACPP_RECIPE}:{backend} backend (HTTP {code}): {}",
            refusal_reason(response)
        ),
        Err(error) => {
            // A failure that can come after the request was sent leaves the install
            // possibly running, as a stream lost later does (`NotRetried`). These
            // kinds can also arise before a byte is written (`ureq` raises `BadHeader`
            // for a header it cannot write, which `key_fits_a_header` rules out first),
            // and then the install is not running; not retrying is the safe side. The
            // read timeout also covers waiting for the response head, so a server that
            // took the request and never answered is a stall too.
            let sent = matches!(
                &error,
                ureq::Error::Transport(transport)
                    if matches!(
                        transport.kind(),
                        ureq::ErrorKind::Io | ureq::ErrorKind::BadStatus | ureq::ErrorKind::BadHeader
                    )
            );
            let error = anyhow::Error::new(error);
            if sent {
                let stalled = error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<io::Error>())
                    .filter(|io_error| is_stall(io_error));
                let reason = match stalled {
                    Some(io_error) => stream_error(io_error, stall).context(format!(
                        "Lemonade at {url} never answered the install request"
                    )),
                    None => error.context(format!(
                        "Lemonade at {url} ended the install request without a usable answer"
                    )),
                };
                return Err(lost_stream(reason, false));
            }
            return Err(error.context(format!("could not reach Lemonade at {url}")));
        }
    };
    follow_install_stream(BufReader::new(response.into_reader()), progress, stall)
        .with_context(|| format!("Lemonade backend install of {LLAMACPP_RECIPE}:{backend} failed"))
}

fn refusal_reason(response: ureq::Response) -> String {
    let body = response.into_string().unwrap_or_default();
    serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|json| json.get("error").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| body.trim().to_owned())
}

/// Why the request was not repeated when the install failed after Lemonade said it
/// was complete, whether an `error` event or a lost stream reported it.
pub(crate) const NOT_RETRIED_AFTER_COMPLETE: &str =
    "the install failed after Lemonade said it was complete, so the request was not repeated";
/// Why the request was not repeated when the request or its stream failed before
/// `complete` without an `error` event.
pub(crate) const NOT_RETRIED_STREAM_LOST: &str = "Lemonade's install request failed before it finished, and a second request could overlap an install Lemonade is still running, so the request was not repeated";

/// A failure of an install request that must not be followed by a second one, which
/// [`install_llamacpp_backend_with_retry`] honours. `context` says why. The pin
/// restore in `backend_alignment.rs`, which starts its own `lemond`, honours only the
/// after-`complete` case ([`NotRetried::after_complete`]): the other one is about a
/// `lemond` that is stopped before that restore runs.
///
/// - **After `complete`** (an `error` event, or the stream breaking or going
///   silent). At the pinned Lemonade, `complete` comes from the last runtime step
///   (`install_therock_wheels` and `install_therock` in
///   `src/cpp/server/backends/backend_utils.cpp`), and what `install_rocm_runtime`
///   does after it (`ensure_rocm_tensile_reachable`, the tarball fallback) can still
///   fail. Lemonade writes the runtime's `version.txt` before it sends `complete`, and
///   `BackendManager::install_backend` (`src/cpp/server/backend_manager.cpp`) adds a
///   runtime step only while `is_therock_installed_for_current_arch` is false or the
///   backend awaits an update. So a second request for the same backend finds the
///   runtime in place and answers `complete`: a failed install reported as done.
/// - **The request or its stream failing before `complete`** (it broke, or went
///   silent for the stall limit, once the request had been sent). `lemond` runs the
///   install inside the request and notices a client that left only when its next
///   write fails (`Server::stream_download_operation` in
///   `src/cpp/server/server.cpp`). At the pinned Lemonade the streamed request this
///   client sends (`"stream": true` in `install_request_body`) is not deduplicated,
///   and `install_backend` takes no lock of its own; that source is not in this
///   repository, and `docs/engine-plugins.md` says to read it again on a bump. So
///   the install can still be running when a second request starts beside it.
///
/// An `error` event before `complete` is not this: the install has ended, and a
/// second request is the retry it was written for.
///
/// [`install_llamacpp_backend_with_retry`]: crate::llamacpp_backend::install_llamacpp_backend_with_retry
#[derive(Debug)]
pub(crate) struct NotRetried {
    reason: String,
    context: &'static str,
}

impl NotRetried {
    pub(crate) fn new(reason: impl Into<String>, context: &'static str) -> Self {
        Self {
            reason: reason.into(),
            context,
        }
    }

    pub(crate) const fn context(&self) -> &'static str {
        self.context
    }

    /// Whether this is the after-`complete` case, where a later request is answered
    /// from disk state that outlives the process serving the failed one.
    pub(crate) fn after_complete(&self) -> bool {
        self.context == NOT_RETRIED_AFTER_COMPLETE
    }
}

impl std::fmt::Display for NotRetried {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for NotRetried {}

/// A failure of the request or its stream (it broke or went silent), as a
/// [`NotRetried`].
fn lost_stream(error: anyhow::Error, completed: bool) -> anyhow::Error {
    let context = if completed {
        NOT_RETRIED_AFTER_COMPLETE
    } else {
        NOT_RETRIED_STREAM_LOST
    };
    anyhow::Error::new(NotRetried::new(format!("{error:#}"), context))
}

/// An `error` event, as a [`NotRetried`] where `complete` came first.
fn error_event(error: anyhow::Error, completed: bool) -> anyhow::Error {
    if completed {
        lost_stream(error, true)
    } else {
        error
    }
}

/// Read server-sent events from `reader` until the server ends the stream,
/// failing on `error` at any point and on a stream that ends without `complete`,
/// which is a server that died.
///
/// `complete` does not end the read. Lemonade sends it as soon as the last
/// runtime step reports it is done, and that step goes on to check the install
/// (`install_rocm_runtime` in `backends/backend_utils.cpp`, and the tarball
/// fallback it may take), either of which can still send `error`. The server
/// closes the stream when the whole install is over (`stream_download_operation`
/// in `server.cpp`), so the install is finished only once `complete` was seen
/// and the stream ended cleanly. [`INSTALL_STALL_TIMEOUT`] still bounds each wait.
fn follow_install_stream(
    reader: impl BufRead,
    progress: &StepProgress,
    stall: Duration,
) -> Result<()> {
    let mut event = String::new();
    let mut data = String::new();
    let mut completed = false;
    for line in reader.lines() {
        let line = line.map_err(|error| lost_stream(stream_error(&error, stall), completed))?;
        if line.is_empty() {
            completed |= handle_event(&event, &data, progress)
                .map_err(|error| error_event(error, completed))?;
            event.clear();
            data.clear();
        } else if let Some(name) = line.strip_prefix("event:") {
            name.trim().clone_into(&mut event);
        } else if let Some(text) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(text.trim_start());
        }
        // Anything else is a comment (`: keep-alive`) or a field this protocol
        // does not use, and carries nothing to act on.
    }
    // A last event the server closed the connection on without the blank line.
    completed |=
        handle_event(&event, &data, progress).map_err(|error| error_event(error, completed))?;
    if completed {
        return Ok(());
    }
    bail!("Lemonade closed the install stream without saying the install finished")
}

fn is_stall(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    )
}

fn stream_error(error: &io::Error, stall: Duration) -> anyhow::Error {
    if is_stall(error) {
        anyhow::anyhow!(
            "Lemonade sent nothing for {} while installing, so the install was given up on",
            rocm_core::step_progress::format_elapsed(stall)
        )
    } else {
        anyhow::anyhow!("the Lemonade install stream broke: {error}")
    }
}

/// Act on one event. `Ok(true)` means the server said the install is complete.
fn handle_event(event: &str, data: &str, progress: &StepProgress) -> Result<bool> {
    match event {
        "progress" => {
            if let Ok(json) = serde_json::from_str::<Value>(data) {
                report_progress(&json, progress);
            }
            Ok(false)
        }
        "complete" => Ok(true),
        "error" => {
            let reason = serde_json::from_str::<Value>(data)
                .ok()
                .and_then(|json| json.get("error").and_then(Value::as_str).map(str::to_owned))
                .unwrap_or_else(|| data.to_owned());
            bail!("{reason}")
        }
        _ => Ok(false),
    }
}

fn report_progress(json: &Value, progress: &StepProgress) {
    let number = |key: &str| json.get(key).and_then(Value::as_u64);
    let Some(bytes) = number("bytes_downloaded") else {
        return;
    };
    let count = number("total_files")
        .and_then(|count| u32::try_from(count).ok())
        .filter(|count| *count > 0);
    let index = number("file_index").and_then(|index| u32::try_from(index).ok());
    // A size of zero is Lemonade saying it does not know the file's size yet,
    // which `step_progress` reads as unknown.
    progress.report(&Sample {
        file: index.zip(count),
        name: json
            .get("file")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty()),
        bytes,
        total: number("bytes_total"),
    });
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread::{self, JoinHandle};
    use std::time::Instant;

    use super::*;
    use crate::test_support::SharedBuf;

    fn quick(period_ms: u64) -> ProgressConfig {
        ProgressConfig {
            heartbeat_period: Duration::from_millis(period_ms),
            min_progress_interval: Duration::from_millis(period_ms / 2),
        }
    }

    fn progress_event(file: &str, index: u32, bytes: u64, total: u64) -> String {
        format!(
            "event: progress\ndata: {{\"file\":\"{file}\",\"file_index\":{index},\"total_files\":2,\"bytes_downloaded\":{bytes},\"bytes_total\":{total},\"total_download_size\":0,\"bytes_previously_downloaded\":0,\"percent\":0}}\n\n"
        )
    }

    const COMPLETE: &str = "event: complete\ndata: {\"status\":\"ok\"}\n\n";

    fn reporting(buf: &SharedBuf) -> StepProgress {
        StepProgress::start_with("Installing", quick(5_000), Box::new(buf.clone()))
    }

    fn follow(stream: &str, buf: &SharedBuf) -> Result<()> {
        follow_install_stream(
            Cursor::new(stream.to_owned()),
            &reporting(buf),
            Duration::from_secs(1),
        )
    }

    /// One accepted connection: reads the request, hands the socket to `reply`,
    /// and returns the request it read.
    fn serve(reply: impl FnOnce(&mut TcpStream) + Send + 'static) -> (String, JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut chunk = [0_u8; 1024];
            let (head_end, length) = loop {
                let count = stream.read(&mut chunk).unwrap();
                request.extend_from_slice(&chunk[..count]);
                if let Some(end) = request.windows(4).position(|part| part == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                    let length = head
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length:"))
                        .and_then(|value| value.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    break (end + 4, length);
                }
            };
            while request.len() < head_end + length {
                let count = stream.read(&mut chunk).unwrap();
                request.extend_from_slice(&chunk[..count]);
            }
            reply(&mut stream);
            String::from_utf8_lossy(&request).into_owned()
        });
        (endpoint, handle)
    }

    fn start_stream(stream: &mut TcpStream) {
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
            .unwrap();
    }

    fn send(stream: &mut TcpStream, text: &str) {
        write!(stream, "{:x}\r\n{text}\r\n", text.len()).unwrap();
        stream.flush().unwrap();
    }

    fn finish(stream: &mut TcpStream) {
        stream.write_all(b"0\r\n\r\n").unwrap();
    }

    fn refuse(stream: &mut TcpStream, status: &str, body: &str) {
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    }

    #[test]
    fn the_install_request_body_is_pinned() {
        let (endpoint, server) = serve(|stream| {
            start_stream(stream);
            send(stream, COMPLETE);
            finish(stream);
        });
        let buf = SharedBuf::default();
        install_backend_at(
            &endpoint,
            "rocm",
            Some("secret"),
            Duration::from_secs(5),
            &reporting(&buf),
        )
        .unwrap();

        let request = server.join().unwrap();
        let (head, body) = request.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("POST /api/v1/install HTTP/1.1"), "{head}");
        assert!(
            head.to_ascii_lowercase()
                .contains("authorization: bearer secret"),
            "{head}"
        );
        assert_eq!(
            serde_json::from_str::<Value>(body).unwrap(),
            json!({"recipe": "llamacpp", "backend": "rocm", "stream": true, "force": false})
        );
    }

    #[test]
    fn the_managed_key_wins_over_the_inherited_one_and_the_inherited_one_is_the_fallback() {
        let key = |text: &str| Some(text.to_owned());
        assert_eq!(
            install_api_key(key("managed"), key("inherited")).unwrap(),
            key("managed")
        );
        assert_eq!(
            install_api_key(None, key("inherited")).unwrap(),
            key("inherited")
        );
        assert_eq!(install_api_key(None, None).unwrap(), None);
        assert_eq!(install_api_key(None, key("")).unwrap(), None);
    }

    #[test]
    fn an_inherited_key_that_cannot_go_in_a_header_is_refused_by_name() {
        for bad in ["key\r\ninject", "pässword", "nul\0byte"] {
            let error = install_api_key(None, Some(bad.to_owned())).unwrap_err();
            let message = format!("{error}");
            assert!(
                message.starts_with("LEMONADE_API_KEY holds a character that cannot be sent"),
                "{bad:?}: {message}"
            );
            assert!(
                !message.contains(bad),
                "the message must not carry the key: {message}"
            );
        }
        // What the client sends is what is accepted: a tab and a space are. The
        // managed key is held to the same rule.
        assert_eq!(
            install_api_key(None, Some("a\tb c".to_owned())).unwrap(),
            Some("a\tb c".to_owned())
        );
        let error = install_api_key(Some("pässword".to_owned()), None).unwrap_err();
        assert!(
            format!("{error}").starts_with("the endpoint API key holds a character"),
            "{error}"
        );
        // A managed key is the only one looked at.
        assert!(install_api_key(Some("managed".to_owned()), Some("pässword".to_owned())).is_ok());
    }

    /// The key a request carries is what `ureq` accepts: the refusal's rule is
    /// the client's, so a key it lets through is one the client sends.
    #[test]
    fn a_key_the_check_accepts_is_one_the_client_sends() {
        for key in ["plain", "with space", "tab\tbed", "~!#$%&'*+-.^_`|"] {
            assert!(key_fits_a_header(key), "{key:?}");
            let (endpoint, server) = serve(|stream| {
                start_stream(stream);
                send(stream, COMPLETE);
                finish(stream);
            });
            install_backend_at(
                &endpoint,
                "rocm",
                Some(key),
                Duration::from_secs(5),
                &reporting(&SharedBuf::default()),
            )
            .unwrap_or_else(|error| panic!("{key:?}: {error:#}"));
            server.join().unwrap();
        }
    }

    /// The names the scripted install seam uses are spelled again in the end-to-end
    /// steps and in `serve_cmd.rs`, which cannot import them: a drift would make a
    /// scenario wait out the real stall limit, or pass without the install having
    /// finished.
    #[test]
    fn the_scripted_install_names_match_the_ones_the_e2e_steps_and_serve_spell() {
        let steps = include_str!("../../../tests/e2e-cucumber/tests/e2e/lemonade_install_steps.rs");
        let serve = include_str!("../../../apps/rocm/src/serve_cmd.rs");
        for name in [
            STALL_TIMEOUT_TEST_ENV,
            PROGRESS_PERIOD_TEST_ENV,
            crate::BACKEND_INSTALL_ENDPOINT_TEST_ENV,
            crate::SCRIPTED_BACKEND_INSTALL_FINISHED,
        ] {
            assert!(
                steps.contains(&format!("\"{name}\"")),
                "lemonade_install_steps.rs no longer spells `{name}`"
            );
        }
        assert!(
            serve.contains(&format!("\"{}\"", crate::BACKEND_INSTALL_ENDPOINT_TEST_ENV)),
            "serve_cmd.rs no longer spells `{}`",
            crate::BACKEND_INSTALL_ENDPOINT_TEST_ENV
        );
        // The steps pick the install's progress lines out of serving's stderr by
        // this label, and the scripted install runs for `rocm`.
        let label = progress_label("rocm");
        assert!(
            steps.contains(&format!("\"{label}\"")),
            "lemonade_install_steps.rs no longer spells the progress label `{label}`"
        );
    }

    /// What the end-to-end steps look for in what serving prints.
    #[test]
    fn the_not_retried_contexts_match_the_ones_the_e2e_steps_look_for() {
        let steps = include_str!("../../../tests/e2e-cucumber/tests/e2e/lemonade_install_steps.rs");
        for context in [NOT_RETRIED_AFTER_COMPLETE, NOT_RETRIED_STREAM_LOST] {
            assert!(
                steps.contains(context),
                "lemonade_install_steps.rs no longer checks for `{context}`"
            );
        }
    }

    /// `LEMONADE_API_KEY_ENV` is what the engine's own end-to-end steps set to
    /// give the install an inherited key.
    #[test]
    fn the_key_variable_matches_the_one_the_e2e_steps_set() {
        let steps = include_str!("../../../tests/e2e-cucumber/tests/e2e/lemonade_install_steps.rs");
        assert!(
            steps.contains(&format!("(\"{LEMONADE_API_KEY_ENV}\", ")),
            "lemonade_install_steps.rs no longer sets `{LEMONADE_API_KEY_ENV}`"
        );
    }

    #[test]
    fn a_request_without_a_key_sends_no_authorization() {
        let (endpoint, server) = serve(|stream| {
            start_stream(stream);
            send(stream, COMPLETE);
            finish(stream);
        });
        install_backend_at(
            &endpoint,
            "vulkan",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap();
        let request = server.join().unwrap().to_ascii_lowercase();
        assert!(!request.contains("authorization"), "{request}");
    }

    #[test]
    fn a_file_with_a_known_size_shows_how_much_has_arrived_and_a_percentage() {
        let buf = SharedBuf::default();
        let stream = format!(
            "{}{COMPLETE}",
            progress_event("llama-b1.zip", 1, 1024, 4096)
        );
        follow(&stream, &buf).unwrap();
        assert_eq!(
            buf.text(),
            "Installing: [1/2] llama-b1.zip 1.0 KiB / 4.0 KiB (25%), 0s elapsed\n"
        );
    }

    #[test]
    fn a_file_whose_size_is_unknown_shows_bytes_and_no_percentage() {
        let buf = SharedBuf::default();
        let stream = format!("{}{COMPLETE}", progress_event("rocm.zip", 2, 2048, 0));
        follow(&stream, &buf).unwrap();
        assert_eq!(
            buf.text(),
            "Installing: [2/2] rocm.zip 2.0 KiB, 0s elapsed\n"
        );
    }

    #[test]
    fn comments_and_crlf_line_endings_in_the_stream_are_ignored() {
        let buf = SharedBuf::default();
        let stream = format!(
            ": keep-alive\r\n{}\r\n{COMPLETE}",
            progress_event("a.zip", 1, 10, 0).replace('\n', "\r\n")
        );
        follow(&stream, &buf).unwrap();
        assert!(buf.text().contains("[1/2] a.zip 10 B"), "{}", buf.text());
    }

    #[test]
    fn an_error_event_fails_the_install_with_the_servers_reason() {
        let stream = "event: error\ndata: {\"error\":\"disk full\"}\n\n";
        let error = follow(stream, &SharedBuf::default()).unwrap_err();
        assert_eq!(format!("{error}"), "disk full");
    }

    #[test]
    fn a_stream_that_ends_without_completing_is_a_failure() {
        let buf = SharedBuf::default();
        let stream = progress_event("a.zip", 1, 10, 100);
        let error = follow(&stream, &buf).unwrap_err();
        assert!(
            format!("{error}").contains("without saying the install finished"),
            "{error}"
        );
    }

    #[test]
    fn a_complete_event_the_server_closes_on_still_finishes() {
        follow(
            "event: complete\ndata: {\"status\":\"ok\"}",
            &SharedBuf::default(),
        )
        .unwrap();
    }

    /// Lemonade sends `complete` when the last runtime step is done and then
    /// checks the install, which can still fail (see [`follow_install_stream`]).
    #[test]
    fn an_error_after_complete_still_fails_the_install() {
        let stream = format!(
            "{}{COMPLETE}event: error\ndata: {{\"error\":\"ROCm cannot run from this cache directory\"}}\n\n",
            progress_event("a.zip", 1, 10, 100)
        );
        let error = follow(&stream, &SharedBuf::default()).unwrap_err();
        assert_eq!(
            format!("{error}"),
            "ROCm cannot run from this cache directory"
        );
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_AFTER_COMPLETE),
            "an error after `complete` must be told apart from one before it: {error:#}"
        );
    }

    #[test]
    fn an_error_before_complete_is_not_a_failure_after_it() {
        let stream = "event: error\ndata: {\"error\":\"disk full\"}\n\n";
        let error = follow(stream, &SharedBuf::default()).unwrap_err();
        assert!(error.downcast_ref::<NotRetried>().is_none());
    }

    #[test]
    fn a_second_complete_after_a_fallback_still_finishes() {
        let buf = SharedBuf::default();
        let stream = format!(
            "{COMPLETE}{}{COMPLETE}",
            progress_event("tarball.zip", 2, 10, 100)
        );
        follow(&stream, &buf).unwrap();
        assert!(
            buf.text().contains("[2/2] tarball.zip"),
            "what Lemonade sent after the first `complete` must be followed: {}",
            buf.text()
        );
    }

    #[test]
    fn a_connection_cut_after_complete_is_a_failure() {
        let (endpoint, server) = serve(|stream| {
            start_stream(stream);
            send(stream, COMPLETE);
            // Dropped without the terminating chunk: the install was cut short.
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        assert!(
            format!("{error:#}").contains("the Lemonade install stream broke"),
            "{error:#}"
        );
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_AFTER_COMPLETE),
            "a stream cut after `complete` must not be retried: {error:#}"
        );
    }

    #[test]
    fn a_stall_after_complete_is_a_failure_that_is_not_retried() {
        let (endpoint, server) = serve(|stream| {
            start_stream(stream);
            send(stream, COMPLETE);
            // Says nothing more: the stall limit below ends the install.
            thread::sleep(Duration::from_millis(900));
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_millis(300),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        assert!(
            format!("{error:#}").contains("Lemonade sent nothing for"),
            "{error:#}"
        );
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_AFTER_COMPLETE),
            "a stall after `complete` must not be retried: {error:#}"
        );
    }

    #[test]
    fn a_refused_request_names_the_status_and_the_reason() {
        let (endpoint, server) = serve(|stream| {
            refuse(
                stream,
                "400 Bad Request",
                "{\"error\":\"Cannot install llamacpp:rocm: unsupported\"}",
            );
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        assert_eq!(
            format!("{error}"),
            "Lemonade refused to install the llamacpp:rocm backend (HTTP 400): Cannot install llamacpp:rocm: unsupported"
        );
        assert!(
            error.downcast_ref::<NotRetried>().is_none(),
            "a refusal ended the install, so the one retry may follow it: {error:#}"
        );
    }

    #[test]
    fn a_wrong_key_is_reported_as_one() {
        let (endpoint, server) = serve(|stream| {
            refuse(
                stream,
                "401 Unauthorized",
                "{\"error\":\"Invalid or missing API key\"}",
            );
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            Some("wrong"),
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        assert!(
            format!("{error}").contains("(HTTP 401): Invalid or missing API key"),
            "{error}"
        );
    }

    #[test]
    fn an_unreachable_lemonade_is_named_with_its_address() {
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let error = install_backend_at(
            &format!("http://127.0.0.1:{port}"),
            "rocm",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        assert!(
            format!("{error:#}").contains(&format!(
                "could not reach Lemonade at http://127.0.0.1:{port}/api/v1/install"
            )),
            "{error:#}"
        );
        assert!(
            error.downcast_ref::<NotRetried>().is_none(),
            "nothing was sent to a Lemonade that could not be reached, so the retry may follow: {error:#}"
        );
    }

    #[test]
    fn a_server_that_goes_quiet_gets_heartbeats_then_is_given_up_on() {
        let (endpoint, server) = serve(|stream| {
            start_stream(stream);
            send(stream, &progress_event("llama-b1.zip", 1, 1024, 0));
            // Never finishes: the stall limit below ends the install.
            thread::sleep(Duration::from_millis(900));
        });
        let buf = SharedBuf::default();
        let started = Instant::now();
        let progress = StepProgress::start_with("Installing", quick(60), Box::new(buf.clone()));
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_millis(400),
            &progress,
        )
        .unwrap_err();
        drop(progress);
        server.join().unwrap();

        assert!(
            started.elapsed() < Duration::from_secs(5),
            "a silent server must not hold the install"
        );
        assert!(
            format!("{error:#}").contains("Lemonade sent nothing for"),
            "{error:#}"
        );
        let text = buf.text();
        assert!(
            text.lines()
                .any(|line| line.starts_with("Installing: [1/2] llama-b1.zip 1.0 KiB")),
            "{text}"
        );
        assert!(
            text.lines()
                .any(|line| line.starts_with("Installing still running, 1.0 KiB so far (")),
            "the quiet stretch must be covered by heartbeats: {text}"
        );
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_STREAM_LOST),
            "a stall may leave the install running, so it is not retried: {error:#}"
        );
    }

    #[test]
    fn a_server_that_never_answers_the_request_is_given_up_on_as_a_stall() {
        let (endpoint, server) = serve(|_stream| {
            // Takes the request and says nothing: the response head never comes.
            thread::sleep(Duration::from_millis(900));
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_millis(300),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("never answered the install request"),
            "{rendered}"
        );
        assert!(rendered.contains("Lemonade sent nothing for"), "{rendered}");
        assert!(
            !rendered.contains("could not reach"),
            "a server that answered the connection is reachable: {rendered}"
        );
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_STREAM_LOST),
            "a server that took the request may be installing, so it is not retried: {rendered}"
        );
    }

    #[test]
    fn a_connection_closed_after_the_request_without_an_answer_is_not_retried() {
        let (endpoint, server) = serve(|_stream| {
            // Takes the request and closes the connection without a response head.
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        let rendered = format!("{error:#}");
        assert!(
            !rendered.contains("could not reach"),
            "a server that answered the connection is reachable: {rendered}"
        );
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_STREAM_LOST),
            "a server that took the request may be installing, so it is not retried: {rendered}"
        );
    }

    #[test]
    fn a_response_head_with_too_many_header_fields_is_not_retried() {
        let (endpoint, server) = serve(|stream| {
            // More fields than `ureq` reads (100): its `BadHeader` comes after the
            // request was sent, unlike the one it raises for a request header.
            // The client resets the connection as soon as it counts the 101st
            // field, so the head goes out in one write whose result is ignored:
            // what is under test is how the client classifies the head, not
            // whether every byte of it arrived.
            let mut head = b"HTTP/1.1 200 OK\r\n".to_vec();
            for index in 0..150 {
                write!(head, "X-Field-{index}: x\r\n").unwrap();
            }
            head.extend_from_slice(b"\r\n");
            let _ = stream.write_all(&head);
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_STREAM_LOST),
            "a server that took the request may be installing, so it is not retried: {error:#}"
        );
    }

    #[test]
    fn a_response_head_that_cannot_be_read_is_not_retried() {
        let (endpoint, server) = serve(|stream| {
            stream.write_all(b"this is not http\r\n\r\n").unwrap();
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        let rendered = format!("{error:#}");
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_STREAM_LOST),
            "a server that took the request may be installing, so it is not retried: {rendered}"
        );
    }

    #[test]
    fn a_dropped_connection_mid_install_is_a_failure() {
        let (endpoint, server) = serve(|stream| {
            start_stream(stream);
            send(stream, &progress_event("llama-b1.zip", 1, 10, 100));
            // Dropped without the terminating chunk.
        });
        let error = install_backend_at(
            &endpoint,
            "rocm",
            None,
            Duration::from_secs(5),
            &reporting(&SharedBuf::default()),
        )
        .unwrap_err();
        server.join().unwrap();
        assert!(
            format!("{error:#}").contains("the Lemonade install stream broke"),
            "a connection cut mid-stream is a broken stream, not a clean end: {error:#}"
        );
        assert_eq!(
            error.downcast_ref::<NotRetried>().map(NotRetried::context),
            Some(NOT_RETRIED_STREAM_LOST),
            "Lemonade may still be running the install, so it is not retried: {error:#}"
        );
    }
}
