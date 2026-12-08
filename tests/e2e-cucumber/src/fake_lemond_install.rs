// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A stand-in `lemond` that answers `POST /api/v1/install` with a scripted
//! event stream, for the scenarios about what `rocm serve` shows while a
//! Lemonade backend installs (ROCMAI-788).
//!
//! Not a Lemonade runtime: it serves one route, with the event names and fields
//! of the Lemonade release the engine pins (`progress`, `complete` and `error`
//! server-sent events). Each request takes the next scripted attempt in order
//! and the last attempt answers every later one, so a script can fail once and
//! then succeed, or hold a connection open for good. It records the body and the
//! `Authorization` header of every request but enforces no key. The engine reaches
//! it through `ROCM_E2E_LEMONADE_BACKEND_INSTALL_ENDPOINT`.
//!
//! It runs on its own thread, so a blocking `rocm` subprocess cannot stall it.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use futures::stream;
use serde_json::{Value, json};

use crate::http_server::{self, ServerHandle};

/// One thing a scripted attempt does, in order.
#[derive(Debug, Clone)]
pub enum Step {
    /// Send one server-sent event.
    Event { name: &'static str, data: Value },
    /// Send nothing for a while.
    Wait(Duration),
    /// Send nothing for good: the connection stays open until the client leaves.
    Hold,
}

/// A `progress` event for `file`, the `index`th of `files`. A `total` of zero is
/// Lemonade not knowing the file's size, as it does for a split archive.
pub fn progress(file: &str, index: u32, files: u32, bytes: u64, total: u64) -> Step {
    Step::Event {
        name: "progress",
        data: json!({
            "file": file,
            "file_index": index,
            "total_files": files,
            "bytes_downloaded": bytes,
            "bytes_total": total,
            "total_download_size": 0,
            "bytes_previously_downloaded": 0,
            "percent": 0,
        }),
    }
}

/// The `complete` event. Lemonade sends it when the last runtime step is done and the
/// install is finished only when the stream then ends without an `error` after it.
pub fn complete() -> Step {
    Step::Event {
        name: "complete",
        data: json!({"status": "ok"}),
    }
}

/// The `error` event: the install failed, whether it comes before a `complete` or after it.
pub fn failure(message: &str) -> Step {
    Step::Event {
        name: "error",
        data: json!({"error": message}),
    }
}

#[derive(Debug)]
struct Shared {
    attempts: Vec<Vec<Step>>,
    requests: Mutex<Vec<Value>>,
    authorizations: Mutex<Vec<Option<String>>>,
}

/// A running stand-in; stops serving when dropped.
#[derive(Debug)]
pub struct FakeLemond {
    server: ServerHandle,
    shared: Arc<Shared>,
}

impl FakeLemond {
    /// Serve `attempts`, one per install request, the last repeating.
    pub fn start(attempts: Vec<Vec<Step>>) -> Self {
        let shared = Arc::new(Shared {
            attempts,
            requests: Mutex::new(Vec::new()),
            authorizations: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .route("/api/v1/install", post(install))
            .with_state(Arc::clone(&shared));
        Self {
            server: http_server::spawn_on_own_thread(app),
            shared,
        }
    }

    /// The root URL with no trailing slash, as the engine appends its own path.
    pub fn base_url(&self) -> String {
        self.server.base_url()
    }

    /// The `Authorization` header each install request carried (`None` for a
    /// request without one), in the order the requests came.
    pub fn authorizations(&self) -> Vec<Option<String>> {
        self.shared
            .authorizations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The JSON bodies of the install requests received, oldest first.
    pub fn requests(&self) -> Vec<Value> {
        self.shared
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

async fn install(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    shared
        .authorizations
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(
            headers
                .get(header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned),
        );
    let attempt = {
        let mut requests = shared
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        requests.push(request);
        requests.len() - 1
    };
    let steps = shared
        .attempts
        .get(attempt)
        .or_else(|| shared.attempts.last())
        .cloned()
        .unwrap_or_default();
    let body = Body::from_stream(stream::unfold(steps.into_iter(), |mut steps| async move {
        loop {
            match steps.next()? {
                Step::Wait(delay) => tokio::time::sleep(delay).await,
                Step::Hold => std::future::pending::<()>().await,
                Step::Event { name, data } => {
                    let text = format!("event: {name}\ndata: {data}\n\n");
                    return Some((Ok::<_, std::io::Error>(Bytes::from(text)), steps));
                }
            }
        }
    }));
    ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    use super::*;

    /// POST an install request and read the whole response.
    fn post_install(server: &FakeLemond) -> String {
        post_install_with(server, "")
    }

    /// [`post_install`] with `extra_headers` (each line ending in `\r\n`) added.
    fn post_install_with(server: &FakeLemond, extra_headers: &str) -> String {
        let port = server.server.port();
        let body = r#"{"recipe":"llamacpp","backend":"rocm"}"#;
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(
            stream,
            "POST /api/v1/install HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn the_authorization_header_of_each_request_is_recorded() {
        let server = FakeLemond::start(vec![vec![complete()]]);
        post_install(&server);
        post_install_with(&server, "Authorization: Bearer secret\r\n");
        assert_eq!(
            server.authorizations(),
            vec![None, Some("Bearer secret".to_owned())]
        );
    }

    #[test]
    fn each_request_gets_the_next_attempt_and_the_last_repeats() {
        let server = FakeLemond::start(vec![
            vec![failure("disk full")],
            vec![progress("a.zip", 1, 1, 10, 100), complete()],
        ]);

        let first = post_install(&server);
        assert!(first.contains("event: error"), "{first}");
        assert!(first.contains("disk full"), "{first}");
        for _ in 0..2 {
            let later = post_install(&server);
            assert!(later.contains("event: progress"), "{later}");
            assert!(later.contains("\"bytes_downloaded\":10"), "{later}");
            assert!(later.contains("event: complete"), "{later}");
        }
        assert_eq!(server.requests().len(), 3);
        assert_eq!(server.requests()[0]["backend"], "rocm");
    }
}
