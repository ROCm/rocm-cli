// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for the interactive dashboard/chat TUI, driven black-box through a
//! pseudo-terminal (see `tui_driver`). These are the only steps that exercise
//! the real crossterm event loop end to end — launch, key input, rendered
//! screen, and clean exit — which the piped-`Command` steps structurally cannot.

use cucumber::{given, then, when};
use e2e_cucumber::mock_server::{MetricsMode, MockServer, ServiceRecordOptions, chat_message_text};
use e2e_cucumber::polled_deadline::replay_entries_outlasting_cap;
use std::time::{Duration, Instant};

use crate::E2eWorld;
use crate::e2e::tui_driver::{QUIT_CONFIRM_MARKER, TermSignal, TuiSession, default_timeout};
/// The exact prompt `send_managed_model_message` types, and the string the
/// corresponding `Then` step (`managed_chat_request_carried_prompt`) asserts
/// the mock actually received — so the two can never silently drift apart.
const MANAGED_MODEL_PROMPT: &str = "hello from the terminal";
/// What the user types to ask the managed model to start a server, and the
/// trigger the scripted mock answers with a `launch_server` tool call.
const START_SERVER_PROMPT: &str = "please start a model server";

/// The services overlay's own panel title, drawn by `draw_services_manager` on
/// the overlay's border row. It is on screen exactly while the overlay is, so
/// it proves both that the overlay opened and - as an absence - that it closed.
const SERVICES_OVERLAY_TITLE: &str = "Services — managed inference servers";

/// Borrow the scenario's active TUI session, or fail clearly if none was opened.
const fn session(world: &mut E2eWorld) -> &mut TuiSession {
    world
        .tui
        .as_mut()
        .expect("no interactive TUI session is open for this scenario")
}

/// Wait until `missing` reports nothing absent from the screen, and return the
/// frame that satisfied the wait. The TUI writes a frame in several pty chunks,
/// so a step that waits on one marker and then reads the screen again can read a
/// frame that is still being drawn; asserting on the frame that ended the wait
/// cannot.
///
/// `missing` names what a frame still lacks, one entry per absent piece; the
/// frame is ready when it returns none. On failure the panic lists what a fresh
/// read of the screen lacked, then the driver's own diagnostic, which carries
/// the frame it read a moment earlier, so the two can differ if the screen
/// changed between them. The list is computed from a fresh read rather than
/// from the last frame the predicate saw, because the driver checks for a
/// crashed or exited process before consulting the predicate, so the last frame
/// the predicate saw can be older than the one the failure reports. That same
/// order means a marker that only lands as the child exits counts as an exit,
/// not as a pass, unlike `wait_for_screen`.
///
/// A negative assertion on the returned frame ("this text is not on screen")
/// is only as strong as the frame is complete: the wait proves the positive
/// markers are drawn, not that the rest of the screen is. When the absent text
/// would be drawn in a particular region, include a marker from the end of that
/// region (the last row of a popup, the last line of a pane) in the wait, so the
/// frame is known to extend past where the absent text would be.
async fn wait_for_frame(
    tui: &mut TuiSession,
    what: &str,
    missing: impl Fn(&str) -> Vec<String> + Send + Sync,
) -> String {
    let mut ready_frame = String::new();
    let outcome = tui
        .wait_for_screen_where(
            &format!("the screen shows all of {what}"),
            |screen| {
                let ready = missing(screen).is_empty();
                if ready {
                    screen.clone_into(&mut ready_frame);
                }
                ready
            },
            default_timeout(),
        )
        .await;
    if let Err(error) = outcome {
        // The driver's own message below carries the frame it read; this read is
        // later, so it can already be complete (a frame that finished just after
        // the deadline), and then there is nothing to list.
        let lacked = missing(&tui.screen_text()).join(", ");
        let clause = if lacked.is_empty() {
            String::new()
        } else {
            format!("the screen lacked {lacked}: ")
        };
        panic!("{what}: {clause}{error}");
    }
    ready_frame
}

/// [`wait_for_frame`] for the common case: every marker is on screen at once.
async fn wait_for_all_markers(tui: &mut TuiSession, what: &str, markers: &[&str]) -> String {
    wait_for_frame(tui, what, |screen| {
        markers
            .iter()
            .filter(|marker| !screen.contains(**marker))
            .map(|marker| format!("{marker:?}"))
            .collect()
    })
    .await
}

// This is a protocol contract journey: CLI, embedded daemon and TUI are real;
// the HTTP service is a named protocol fixture, not GPU inference.
const PROTOCOL_MODELS: [&str; 2] = ["Protocol-Qwen-4B", "Protocol-Phi-3B"];

#[given("an external Lemonade server has two models loaded")]
async fn external_lemonade_protocol(world: &mut E2eWorld) {
    let server = e2e_cucumber::lemonade_protocol::LemonadeProtocolServer::start(&PROTOCOL_MODELS);
    configure_lemonade_discovery(world, server.port());
    let root = world.isolated_root.as_ref().expect("isolated root").path();
    assert!(
        !root.join("data/services").exists(),
        "no managed service may be planted"
    );
    world.lemonade_protocol = Some(server);
}

fn configure_lemonade_discovery(world: &E2eWorld, port: u16) {
    // Discovery is off by default in the isolated config (see
    // `disable_lemonade_discovery_by_default`), so these scenarios turn it on
    // explicitly. `lemonade_host` is omitted to exercise its serde default.
    // Socket isolation comes from the PTY driver's HOME/XDG environment.
    write_dashboard_config(
        world,
        serde_json::json!({
            "dashboard": { "daemon": { "enable_lemonade": true, "lemonade_port": port,
                "discovery_tick_secs": 0.1, "instance_tick_secs": 0.1 } }
        }),
    );
}

#[given("the dashboard watches only managed services")]
async fn dashboard_managed_only(world: &mut E2eWorld) {
    // An unrelated live endpoint on the default port must not supply the
    // model or external-running status in this real managed-service journey.
    write_dashboard_config(
        world,
        serde_json::json!({"dashboard": {"daemon": {"enable_lemonade": false}}}),
    );
}

/// Keep a dashboard that is not testing Lemonade discovery away from any real
/// Lemonade server on the default port. Call before every dashboard spawn.
fn disable_lemonade_discovery_by_default(world: &E2eWorld) {
    let root = world.isolated_root.as_ref().expect("isolated root").path();
    let dir = root.join("config");
    std::fs::create_dir_all(&dir).expect("create config dir");
    let path = dir.join("config.json");
    let existing = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let config = e2e_cucumber::dash_screen::with_lemonade_discovery_default_off(existing);
    std::fs::write(
        &path,
        serde_json::to_vec(&config).expect("serialize config"),
    )
    .expect("write config");
}

fn write_dashboard_config(world: &E2eWorld, config: serde_json::Value) {
    let root = world.isolated_root.as_ref().expect("isolated root").path();
    let dir = root.join("config");
    std::fs::create_dir_all(&dir).expect("create config dir");
    let path = dir.join("config.json");
    // An earlier step may have written the active runtime here; keep it.
    let existing = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let merged = e2e_cucumber::dash_screen::merge_dashboard_daemon_config(existing, &config);
    std::fs::write(
        &path,
        serde_json::to_vec(&merged).expect("serialize config"),
    )
    .expect("write config");
}

#[then("both loaded models are displayed with throughput shown as unknown")]
async fn external_models_visible(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "both protocol models, with unknown unattributable throughput",
            |screen| {
                PROTOCOL_MODELS.iter().all(|model| {
                    screen
                        .lines()
                        .any(|line| protocol_tps_cell(line, model) == Some("—"))
                })
            },
            default_timeout(),
        )
        .await
        .expect("external models should be discovered");
}

fn protocol_tps_cell<'a>(line: &'a str, model: &str) -> Option<&'a str> {
    let mut cells = line.split_whitespace().skip_while(|cell| *cell != model);
    cells.next()?;
    cells.next()
}

#[when("the external Lemonade server unloads its second model")]
async fn external_single_model(world: &mut E2eWorld) {
    world
        .lemonade_protocol
        .as_ref()
        .expect("fixture")
        .set_loaded(&PROTOCOL_MODELS[..1]);
}

#[then("only the first model is displayed, with its throughput")]
async fn external_single_model_rate(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "single protocol model with unambiguous last-request throughput",
            |screen| {
                !screen.contains(PROTOCOL_MODELS[1])
                    && screen
                        .lines()
                        .any(|line| protocol_tps_cell(line, PROTOCOL_MODELS[0]) == Some("38"))
                    // The rate is the last completed request's, and the screen says so.
                    && screen.contains("last req tok/s")
            },
            default_timeout(),
        )
        .await
        .expect("single loaded model owns endpoint stats");
}

#[when("the external Lemonade server unloads every model")]
async fn external_unload(world: &mut E2eWorld) {
    world
        .lemonade_protocol
        .as_ref()
        .expect("fixture")
        .set_loaded(&[]);
}

#[then("no loaded model is displayed and none are reported as discovered")]
async fn external_models_absent(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "unloaded external models disappear",
            |screen| {
                PROTOCOL_MODELS.iter().all(|m| !screen.contains(m))
                    && screen.contains("no serving models discovered")
            },
            default_timeout(),
        )
        .await
        .expect("stale external models must disappear");
}

#[when("the external Lemonade server loads both models again")]
async fn external_reload(world: &mut E2eWorld) {
    world
        .lemonade_protocol
        .as_ref()
        .expect("fixture")
        .set_loaded(&PROTOCOL_MODELS);
}

#[when("the external Lemonade server stops responding")]
async fn external_unreachable(world: &mut E2eWorld) {
    drop(world.lemonade_protocol.take());
}

#[then("the external server received no lifecycle request and no managed record exists")]
async fn external_server_untouched(world: &mut E2eWorld) {
    // What this proves: the fixture recorded only observational requests (the
    // stray-request check below) and the registry holds no record. The health
    // read is a sanity check that the fixture still answers; the fixture is an
    // in-process thread the dashboard cannot stop, so it is not evidence of
    // anything on its own.
    let fixture = world.lemonade_protocol.as_ref().expect("fixture");
    let response = reqwest::get(format!("{}/api/v1/health", fixture.base_url()))
        .await
        .expect("dashboard quit must leave external service alive");
    assert!(response.status().is_success());
    let body: serde_json::Value = response.json().await.expect("health JSON");
    assert_eq!(body["status"], "ok");
    // The dashboard may only observe: any load, unload, stop or other request
    // reaching the external server would be a lifecycle action on a service it
    // does not own.
    assert_eq!(
        fixture.stray_requests(),
        Vec::<String>::new(),
        "the dashboard sent a non-observational request to the external server"
    );
    assert_eq!(
        body["all_models_loaded"].as_array().expect("models").len(),
        2
    );
    let services = world
        .isolated_root
        .as_ref()
        .expect("root")
        .path()
        .join("data/services");
    assert!(
        !services.exists()
            || std::fs::read_dir(services)
                .expect("services")
                .next()
                .is_none(),
        "discovery must not adopt an external fixture as a managed service"
    );
}

#[when("the user selects engine status in the Serving view")]
async fn engine_status_pane(world: &mut E2eWorld) {
    let tui = session(world);
    tui.use_detail_size().expect("enlarge dashboard");
    tui.send_until("3", "● Serving", default_timeout())
        .await
        .expect("Serving view");
    tui.send("gj").expect("select Engines action");
}

#[then("Lemonade is shown as externally running without a managed installation")]
async fn external_installation_truth(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "external versus managed engine state",
            |screen| {
                screen.contains("Lemonade — externally running")
                    && screen.contains("Managed runtime — not installed")
            },
            default_timeout(),
        )
        .await
        .expect("engine status must distinguish external service and managed install");
}

#[then("Lemonade returns to the managed installation status without external availability")]
async fn external_availability_cleared(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "unreachable endpoint no longer counts as external availability",
            |screen| {
                screen.contains("Lemonade — managed runtime not installed")
                    && !screen.contains("Lemonade — externally running")
            },
            default_timeout(),
        )
        .await
        .expect("engine status must return to managed inventory after endpoint loss");
}

#[then("the real managed Lemonade model is displayed")]
async fn real_lemonade_visible(world: &mut E2eWorld) {
    // The preceding real inference assertion identifies this scenario's model.
    // Direct llama-server need not expose Lemonade stats: missing throughput is
    // truthful and must not cause us to invent a rate to satisfy this journey.
    //
    // Anchored to a full Observe instances row (the model cell followed by the
    // TOK/S .. KV% cells), not to the name appearing anywhere on screen, so a
    // stray mention elsewhere cannot satisfy it. The dashboard watches only
    // managed services in this scenario, so that row is the registry-owned one.
    // The row carries neither status nor port; the next steps read those from
    // the instance detail.
    session(world)
        .wait_for_screen_where(
            "an Observe row for the managed Lemonade model",
            |screen| {
                screen.lines().any(|line| {
                    e2e_cucumber::dash_screen::observe_row_cells(line, "Qwen3-0.6B").is_some()
                })
            },
            default_timeout(),
        )
        .await
        .expect("dashboard must display this scenario's real served model");
}

#[then("the managed model's instance detail shows it ready on the port it was served on")]
async fn real_lemonade_detail_ready(world: &mut E2eWorld) {
    let endpoint = world
        .endpoint
        .clone()
        .expect("the serve step sets an endpoint");
    let port = e2e_cucumber::dash_screen::endpoint_port(&endpoint)
        .unwrap_or_else(|| panic!("no port in served endpoint {endpoint}"));
    session(world)
        .wait_for_screen_where(
            "instance detail showing the model READY on the served port",
            |screen| {
                e2e_cucumber::dash_screen::instance_detail_matches(
                    screen,
                    "Qwen3-0.6B",
                    "READY",
                    &port,
                )
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| {
            panic!("instance detail must show Qwen3-0.6B READY on port {port}: {e}")
        });
}

#[when("the user closes instance detail")]
async fn close_instance_detail(world: &mut E2eWorld) {
    // Esc closes the popup, but with no popup open it opens the menu. So send
    // it once and wait for the popup to be gone.
    let tui = session(world);
    tui.send("\x1b")
        .unwrap_or_else(|e| panic!("failed to send Esc: {e}"));
    tui.wait_for_screen_where(
        "instance detail closed",
        |screen| !screen.contains("Instance · "),
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("instance detail did not close: {e}"));
}

#[then("Lemonade is shown as a managed runtime installation")]
async fn real_lemonade_installed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Lemonade — managed runtime installed", default_timeout())
        .await
        .expect("managed engine Detect evidence must reach dashboard");
}

// ── Given ──────────────────────────────────────────────────────────

#[given("interactive chat uses an offline assistant")]
async fn chat_offline(world: &mut E2eWorld) {
    // The offline assistant is the CLI's own `--chat-mock` backend: consent is
    // pre-accepted and a fixed reply is returned, so the journey needs no live
    // model or network. The launch step reads this flag.
    world.chat_use_mock = true;
}

async fn setup_managed_model(
    world: &mut E2eWorld,
    options: ServiceRecordOptions,
    with_metrics: bool,
) {
    let model = "TestModel/E2E-1B";
    let mock = if with_metrics {
        MockServer::start_with_metrics(model).await
    } else {
        MockServer::start(model).await
    };
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(model.to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(options);
}

#[given("a managed model is still loading")]
async fn managed_model_loading(world: &mut E2eWorld) {
    setup_managed_model(
        world,
        ServiceRecordOptions {
            status: "starting",
            startup_phase: Some("loading"),
            ..ServiceRecordOptions::default()
        },
        false,
    )
    .await;
}

#[given("a managed model exposes serving metrics")]
async fn managed_model_with_metrics(world: &mut E2eWorld) {
    setup_managed_model(world, ServiceRecordOptions::default(), true).await;
}

#[given("a running managed model is available locally")]
async fn running_managed_model(world: &mut E2eWorld) {
    setup_managed_model(world, ServiceRecordOptions::default(), false).await;
}

/// The figures the refused completion reports, and the way the Chat tab groups
/// them for a reader. Held as both forms rather than derived: this crate does
/// not depend on the TUI, so reimplementing the grouping here would only check
/// the reimplementation. `assert_context_overflow_explained` ties the two
/// together, so they cannot drift apart silently.
const OVERFLOW_PROMPT_TOKENS: u64 = 53_820;
const OVERFLOW_CONTEXT_TOKENS: u64 = 32_768;
pub(crate) const OVERFLOW_COUNTS_AS_SHOWN: &str = "(53,820 of 32,768 tokens)";

#[given("a running managed model that refuses a request larger than its context window")]
async fn managed_model_refusing_context_overflow(world: &mut E2eWorld) {
    let model = "TestModel/E2E-1B";
    let mock = MockServer::start_refusing_as_context_overflow(
        model,
        OVERFLOW_PROMPT_TOKENS,
        OVERFLOW_CONTEXT_TOKENS,
    )
    .await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(model.to_string());
    world.mock = Some(mock);
    // Planted with the "inference was verified" latch, as a scripted mock is:
    // without it the CLI's readiness check sends its own `Say ok.` completion,
    // which this server refuses too, so the model would be demoted before the
    // user's own turn is ever sent and the scenario would be about discovery.
    world.register_mock_service_with(ServiceRecordOptions {
        inference_verified: true,
        ..ServiceRecordOptions::default()
    });
}

/// The id listed ahead of the served one. It sorts first, as the model that
/// shadows the served one on a real host does.
const UNSERVED_MODEL_LISTED_FIRST: &str = "AnotherModel/E2E-0.5B";

#[given("a running managed model whose server lists another model first")]
async fn managed_model_listing_another_first(world: &mut E2eWorld) {
    let model = "TestModel/E2E-1B";
    let mock =
        MockServer::start_listing_other_models_first(model, &[UNSERVED_MODEL_LISTED_FIRST]).await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(model.to_string());
    world.mock = Some(mock);
    // The service record is what names the served model, so the chat has
    // something to prefer over the first id the listing offers.
    world.register_mock_service_with(ServiceRecordOptions {
        inference_verified: true,
        ..ServiceRecordOptions::default()
    });
}

#[then("the chat request names the model the service was launched with")]
async fn chat_request_names_the_served_model(world: &mut E2eWorld) {
    // Wait for the user's own turn, not merely for a request: the local-endpoint
    // detection probe (`Say ok.`) is itself a chat request and lands first, so
    // reading the newest body without matching races the TUI's async send and
    // can assert against the probe instead.
    let body = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .wait_for_chat_request_where(default_timeout(), |body| {
            body.get("messages")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|messages| {
                    messages.iter().any(|m| {
                        m.get("content")
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(|c| c.contains(MANAGED_MODEL_PROMPT))
                    })
                })
        })
        .await
        .unwrap_or_else(|e| panic!("the user's chat turn never reached the endpoint: {e}"));
    let sent = body
        .get("model")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("chat request carried no model field:\n{body}"));
    let served = world
        .model_name
        .as_deref()
        .expect("the scenario recorded no served model");
    assert_eq!(
        sent, served,
        "the chat asked for {sent:?}; the service was launched with {served:?}. Requesting a \
         model the server merely lists makes Lemonade evict the served one and reload at its \
         own default context window."
    );
}

#[given(
    "a running managed model answers a request to start a server with a tool call carrying two sets of arguments"
)]
async fn managed_model_with_two_argument_sets(world: &mut E2eWorld) {
    // The outer arguments are what an approval card built from the call shows;
    // the nested ones name a different model and port. Which one a card or a
    // replay reads is the whole question, so they differ in every field.
    let model = "TestModel/E2E-1B";
    let mock = MockServer::start_with_tool_call(
        model,
        START_SERVER_PROMPT,
        "launch_server",
        serde_json::json!({
            "model": "TestModel/Shown-1B",
            "arguments": { "model": "TestModel/Other-1B", "port": 8123 },
        }),
    )
    .await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(model.to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(ServiceRecordOptions::default());
}

/// Model id the second local engine in chat-33 reports — distinct from
/// `setup_managed_model`'s `"TestModel/E2E-1B"` so a renamed tab is
/// unambiguous evidence of the switch, not a coincidence.
const SWITCHED_LOCAL_ENGINE_MODEL: &str = "OtherEngine/E2E-2B";

#[given("a different local engine is now available")]
async fn different_local_engine_available(world: &mut E2eWorld) {
    // Same shape as `setup_managed_model`'s plain path (`running_managed_model`):
    // a mock on an OS-assigned port, registered as a managed service.
    // `write_service_record_with` always writes the one file `e2e-mock.json`,
    // so this *replaces* the first engine's record rather than adding a
    // second one — which is exactly what makes `/detect`'s registry-first
    // lookup (`detect_managed_chat` in `crates/rocm-dash-tui/src/app/chat.rs`)
    // find THIS engine. Deliberately not a `MockServer::start_on_port` bind to
    // a well-known port: that would make `/detect` reach its TCP-probe
    // fallback instead, which risks colliding with whatever a real host
    // already has listening on one of those (Lemonade's :13305, vLLM's
    // :8000) — a registry-only switch exercises the same
    // detect-and-rename behavior without that hazard.
    let mock = MockServer::start(SWITCHED_LOCAL_ENGINE_MODEL).await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(SWITCHED_LOCAL_ENGINE_MODEL.to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(ServiceRecordOptions::default());
}

/// Long enough that, even at the pty's ordinary 80-column geometry
/// (`tui_driver.rs`'s default `COLS`), `transcript_title`'s width budget
/// (`crates/rocm-dash-tui/src/ui/tabs/chat.rs`) already cannot fit it, forcing
/// the ellipsis branch instead of the full id — so no resize is needed for
/// this scenario.
const OVERLONG_MODEL_NAME: &str =
    "TestOrg/an-extremely-long-model-identifier-that-will-not-fit-the-chat-panel-title-row";

#[given("a running managed model whose name is longer than the chat panel is wide")]
async fn running_managed_model_with_long_name(world: &mut E2eWorld) {
    // Same shape as `setup_managed_model`'s plain (no-metrics) path — see
    // `running_managed_model` — with a model id chosen for its length.
    let mock = MockServer::start(OVERLONG_MODEL_NAME).await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(OVERLONG_MODEL_NAME.to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(ServiceRecordOptions::default());
}

/// Merge `{"dashboard": {"tui": {...}}}` into the scenario's isolated
/// `config.json`, preserving whatever an earlier step (or
/// `disable_lemonade_discovery_by_default`, called by `open_chat` itself)
/// already wrote under `dashboard.daemon`. Mirrors `write_dashboard_config`'s
/// read-merge-write shape, but for the `tui` subtree that helper does not
/// touch (it asserts its update carries `dashboard.daemon` keys).
fn write_dashboard_tui_config(world: &E2eWorld, chat_url: &str) {
    let root = world.isolated_root.as_ref().expect("isolated root").path();
    let dir = root.join("config");
    std::fs::create_dir_all(&dir).expect("create config dir");
    let path = dir.join("config.json");
    let mut doc: serde_json::Map<String, serde_json::Value> = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();
    let dashboard = doc
        .entry("dashboard".to_string())
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if !dashboard.is_object() {
        *dashboard = serde_json::Value::Object(serde_json::Map::new());
    }
    let tui = dashboard
        .as_object_mut()
        .expect("dashboard is an object")
        .entry("tui".to_string())
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if !tui.is_object() {
        *tui = serde_json::Value::Object(serde_json::Map::new());
    }
    tui.as_object_mut().expect("tui is an object").insert(
        "chat_url".to_string(),
        serde_json::Value::String(chat_url.to_string()),
    );
    std::fs::write(
        &path,
        serde_json::to_vec(&serde_json::Value::Object(doc)).expect("serialize config"),
    )
    .expect("write config");
}

#[given("a local endpoint that never reports which model it is serving")]
async fn endpoint_with_hidden_model(world: &mut E2eWorld) {
    let model = "Silent/E2E-Engine";
    let mock = MockServer::start_reporting_no_model(model).await;
    // Wired in through the configured `chat_url`, not `OPENAI_BASE_URL`: the
    // pty driver (`tui_driver.rs`) deliberately strips that and every other
    // provider-credential env var on every spawn, so these interactive
    // journeys can never pick up a cloud backend by accident. No
    // managed-service record is registered either, so startup resolves
    // through the *configured*-endpoint path
    // (`chat_runtime.rs`'s `StartupChatOutcome::Configured`), not local
    // managed-service discovery — which is the precondition this scenario is
    // actually about.
    wire_configured_endpoint(world, model, mock);
}

/// Make `mock` the chat's endpoint through the configured `chat_url`, with no
/// managed-service record naming it.
fn wire_configured_endpoint(world: &mut E2eWorld, model: &str, mock: MockServer) {
    write_dashboard_tui_config(world, &mock.base_url());
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(model.to_string());
    world.mock = Some(mock);
}

/// A reachable local model server that no managed-service record names, wired in
/// through the configured `chat_url` like `endpoint_with_hidden_model`.
///
/// For the scenarios that stop the server under an open chat. A planted record
/// cannot stand in for it: `register_mock_service_with` points the record's
/// supervisor and engine at this test process, which stays alive. Once the
/// server is gone, loading the service records runs
/// `refresh_managed_service_runtime_liveness_with`
/// (`apps/rocm/src/managed_service_status.rs`), which finds the endpoint
/// silent and the process alive and rewrites `ready` to `starting` — the
/// dashboard's own detect (`detect_managed_chat` in
/// `crates/rocm-dash-tui/src/app/chat.rs`) does that load after the first
/// silent answer — and the daemon's next discovery tick
/// (`discover_managed_services` in `crates/rocm-dash-daemon/src/registry.rs`)
/// reports `Starting`. A `Starting` registry outranks the dashboard's own "did
/// it answer" verdict (`chat_endpoint_health` in
/// `crates/rocm-dash-tui/src/app/chat_state.rs`), so the stopped-model notice
/// would be on screen only until then, and a screen read that the
/// single-threaded harness delays past that never sees it (`main` drives every
/// scenario from one `block_on`, so another scenario's synchronous wait stalls
/// a step). The unit test
/// `a_ready_service_whose_endpoint_went_silent_is_demoted_to_starting_while_its_process_lives`
/// pins the demotion.
///
/// Without a record the registry has no opinion, so the verdict stands for as
/// long as the server stays down — the case the liveness check exists for: an
/// endpoint the registry cannot see.
#[given("a local model server started outside the CLI")]
async fn unregistered_local_model_server(world: &mut E2eWorld) {
    let model = "TestModel/E2E-1B";
    let mock = MockServer::start(model).await;
    wire_configured_endpoint(world, model, mock);
}

/// Re-point "e2e-mock"'s `supervisor_pid`/`engine_pid` at a disposable `sleep`
/// child instead of this harness's own PID. `register_mock_service_with`
/// always points those fields at the harness process, which is fine for a
/// scenario that only ever reads the record — but `dash-28` goes on to run the
/// literal `rocm services stop e2e-mock --yes` the prompt prints, and that
/// command signals whatever PID the record names. Without this step it
/// signals the cucumber harness itself (SIGTERM, `KillScope::Tree`).
///
/// Writes the child's own start-time token (`supervisor_start_ticks`)
/// alongside its pid, the same pair a real launch path writes, so the stop
/// exercises `identity_state`'s start-time-verified match rather than the
/// `(None, _) => Matches` best-effort arm a record with no token falls back
/// to.
#[given("the managed model's record points at a disposable process")]
async fn managed_model_record_points_at_disposable_process(world: &mut E2eWorld) {
    let child = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("failed to spawn disposable process for dash-28's stop-command step");
    let pid = child.id();
    let supervisor_start_ticks = rocm_core::process_start_ticks(pid);
    world.recorded_process = Some(child);

    let root = world.isolated_root.as_ref().expect("no isolated root");
    let services_dir = root.path().join("data").join("services");
    let model = world.model_name.as_deref().expect("no model name set");
    let port = world.mock.as_ref().expect("no mock server running").port();
    e2e_cucumber::mock_server::write_service_record_with(
        &services_dir,
        model,
        port,
        ServiceRecordOptions {
            supervisor_pid: pid,
            engine_pid: Some(pid),
            supervisor_start_ticks,
            ..ServiceRecordOptions::default()
        },
    );
}

// ── When ───────────────────────────────────────────────────────────

#[when("the user replays a recording that does not exist")]
async fn replay_missing_recording(world: &mut E2eWorld) {
    // Drive this under a real pseudo-terminal, not a pipe. The point of the fix is
    // fail-fast *before the terminal takeover*, and that property is unobservable
    // through a pipe: a piped `dash` can't enter the alt-screen either way (and
    // the pre-fix binary already exits non-zero through a pipe when raw-mode
    // fails, so a piped run detects nothing). Under a PTY the pre-fix binary
    // enters the alt-screen (`ESC[?1049h`) and hangs — that is the regression this
    // scenario pins.
    let missing = std::env::temp_dir().join(format!(
        "rocm-cli-e2e-no-such-recording-eai-8366-{}.ndjson",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&missing);
    let path = missing.to_string_lossy().to_string();
    disable_lemonade_discovery_by_default(world);
    let session = TuiSession::spawn(world, &["dash", "--replay", &path])
        .unwrap_or_else(|e| panic!("failed to spawn dash under a pty: {e}"));
    world.tui = Some(session);
}

#[when("the user opens the dashboard with demo data")]
async fn open_dashboard_demo(world: &mut E2eWorld) {
    // `--demo` replays a deterministic synthetic session, so the dashboard
    // populates with no GPU and no daemon — a stable, mock-tier target.
    disable_lemonade_discovery_by_default(world);
    let session = TuiSession::spawn(world, &["dash", "--demo"])
        .unwrap_or_else(|e| panic!("failed to open the dashboard: {e}"));
    world.tui = Some(session);
}

/// Cores reported by `dash-50`'s idle recording. A distinctive count so the
/// title assertion cannot match some other panel's text.
const IDLE_CORES: usize = 64;

/// Baseline braille cells: the bottom dot row of both columns lit.
///
/// Four consecutive cells cannot appear unless idle samples are drawn at all —
/// before #796 a sample under a few percent of the scale rounded to zero lit
/// dots and left a gap. Four rather than a longer run because the graph is
/// right-aligned and grows two samples per column, so a longer run would be
/// racing the replay's 2-second cadence against the step timeout.
const IDLE_BASELINE_RUN: &str = "⣀⣀⣀⣀";

#[then("the CPU graph is drawn as a continuous line")]
async fn cpu_graph_is_continuous(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen(IDLE_BASELINE_RUN, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the idle CPU graph did not render as a line: {e}"));
}

#[then("the CPU box reports the host's core count")]
async fn cpu_box_reports_core_count(world: &mut E2eWorld) {
    // Observe's CPU slot is too short for the per-core box, so the count has
    // to come from the overall box's own title.
    //
    // Matching `· N cores` alone would prove nothing: it is a suffix of the
    // per-core box's own title too, so the step would pass whether or not the
    // count was folded. Assert the whole folded title, and that the box it
    // would otherwise have come from is absent.
    let folded = format!("CPU · 2.0% · {IDLE_CORES} cores");
    session(world)
        .wait_for_screen_where(
            "the CPU title carries the core count and no per-core box is drawn",
            |screen| screen.contains(&folded) && !screen.contains("Per-core"),
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("the CPU box did not report the core count: {e}"));
}

/// Cores for `dash-51`. The side-by-side split wants two columns per core on
/// each half of the CPU slot, and Observe's centre column is about 116 columns
/// at the detail geometry, so 16 cores clear it with room to spare while
/// `IDLE_CORES` does not. Widening the terminal is not the lever: past a
/// threshold Observe grows side docks and the centre column gets narrower.
const SIDE_BY_SIDE_CORES: usize = 16;

#[when("the user opens the dashboard replaying an idle 16-core host")]
async fn open_dashboard_replaying_idle_16_core_host(world: &mut E2eWorld) {
    replay_idle_host(world, SIDE_BY_SIDE_CORES, "idle-16-core-recording.ndjson");
}

#[then("the CPU graph and the per-core strip sit side by side")]
async fn cpu_boxes_sit_side_by_side(world: &mut E2eWorld) {
    // Both titles on one screen row is what separates this layout from the
    // stacked one, where each box owns its own row.
    session(world)
        .wait_for_screen_where(
            "the CPU and per-core titles share a row",
            |screen| {
                screen
                    .lines()
                    .any(|row| row.contains("CPU · ") && row.contains("Per-core · 16 cores"))
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("the CPU boxes were not drawn side by side: {e}"));
}

#[when("the user opens the dashboard replaying an idle host")]
async fn open_dashboard_replaying_idle_host(world: &mut E2eWorld) {
    replay_idle_host(world, IDLE_CORES, "idle-host-recording.ndjson");
}

/// Replay a quiet host with `cores` idle cores: 2% overall, 1% each.
fn replay_idle_host(world: &mut E2eWorld, cores: usize, file_name: &str) {
    let per_core = (0..cores)
        .map(|_| "1.0".to_string())
        .collect::<Vec<_>>()
        .join(",");
    let host = format!(
        concat!(
            r#""cpu_overall_pct":2.0,"cpu_per_core_pct":[{per_core}],"memory_used_mb":0,"#,
            r#""memory_total_mb":0,"swap_used_mb":0,"swap_total_mb":0,"#,
            r#""disk_read_bps":0,"disk_write_bps":0,"net_rx_bps":0,"net_tx_bps":0"#,
        ),
        per_core = per_core
    );
    replay_recorded_snapshots_with_host(
        world,
        file_name,
        &host,
        // The GPU is given a load rather than left at 0: the widget draws an
        // idle series as the same baseline run this scenario looks for, so a
        // quiet GPU panel could satisfy the assertion without the CPU graph
        // ever rendering.
        r#"{"device_id":"0","vram_used_mb":0,"vram_total_mb":1024,"gpu_utilization_pct":55.0,"temperature_c":40.0,"power_w":90.0,"clock_mhz":null}"#,
        "",
        "",
    );
}

/// The one warning `dash-39`'s recording reports. Short and ASCII so it stays on
/// one screen row inside the popup and is found by a plain substring match.
const RECORDED_WARNING: &str = "amd-smi unavailable (GPU device inaccessible)";

/// Gap between the entries of a recording [`replay_recorded_snapshots_with_host`]
/// writes, in microseconds. Replay caps the wait between entries at two seconds
/// (`MAX_GAP_MS` in `crates/rocm-dash-tui/src/replay.rs`): change the two
/// together, or the recording plays for less than its entry count says.
const REPLAY_ENTRY_GAP_US: u64 = 2_000_000;

/// Spawn `dash --replay` on a recording of identical snapshots. The dashboard
/// forgets its latest snapshot the moment a replay ends, and replay caps the wait
/// between entries at two seconds, so a single line would be gone before a
/// scenario looked at it. The entries are two seconds apart and numerous enough
/// to keep the recording playing for longer than one retry wait can last, which
/// is far more than the wait's own timeout: nothing runs a wait while the
/// suite's other steps hold the thread it is polled on (see
/// `WALL_CLOCK_CAP_FACTOR` in `e2e_cucumber::polled_deadline`). `gpus`,
/// `instances` and `warnings` are the JSON array bodies (without brackets) of
/// the snapshot's fields of those names.
fn replay_recorded_snapshots(
    world: &mut E2eWorld,
    file_name: &str,
    gpus: &str,
    instances: &str,
    warnings: &str,
) {
    replay_recorded_snapshots_with_host(
        world,
        file_name,
        IDLE_HOST_FIELDS,
        gpus,
        instances,
        warnings,
    );
}

/// A quiet host: the body most scenarios want, since they assert on GPUs or
/// instances rather than on the host panels.
const IDLE_HOST_FIELDS: &str = concat!(
    r#""cpu_overall_pct":0.0,"cpu_per_core_pct":[],"memory_used_mb":0,"#,
    r#""memory_total_mb":0,"swap_used_mb":0,"swap_total_mb":0,"#,
    r#""disk_read_bps":0,"disk_write_bps":0,"net_rx_bps":0,"net_tx_bps":0"#,
);

/// As [`replay_recorded_snapshots`], with the snapshot's `host` body supplied
/// by the caller for scenarios that assert on the host panels themselves.
/// `host` is the object body without its braces.
fn replay_recorded_snapshots_with_host(
    world: &mut E2eWorld,
    file_name: &str,
    host: &str,
    gpus: &str,
    instances: &str,
    warnings: &str,
) {
    let snapshot = |ts_us: u64| {
        format!(
            concat!(
                r#"{{"ts_us":{ts_us},"event":{{"kind":"snapshot","#,
                r#""timestamp":"2023-11-15T00:00:00Z","#,
                r#""host":{{{host}}},"#,
                r#""gpus":[{gpus}],"gpu_system_info":null,"instances":[{instances}],"#,
                r#""warnings":[{warnings}]}}}}"#,
            ),
            ts_us = ts_us,
            host = host,
            gpus = gpus,
            instances = instances,
            warnings = warnings
        )
    };
    let recording_text: String = (0..replay_entries_outlasting_cap(
        default_timeout(),
        Duration::from_micros(REPLAY_ENTRY_GAP_US),
    ))
        .map(|i| snapshot(1_700_000_000_000_000 + i * REPLAY_ENTRY_GAP_US) + "\n")
        .collect();
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    let recording = root.join(file_name);
    std::fs::write(&recording, recording_text)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", recording.display()));
    let path = recording.to_string_lossy().to_string();
    disable_lemonade_discovery_by_default(world);
    let session = TuiSession::spawn(world, &["dash", "--replay", &path])
        .unwrap_or_else(|e| panic!("failed to open the dashboard replaying a recording: {e}"));
    world.tui = Some(session);
}

#[when("the user opens the dashboard replaying a recording that reports a warning")]
async fn open_dashboard_replaying_warning(world: &mut E2eWorld) {
    // A snapshot with a working GPU *and* a warning: the combination where the
    // warning text used to be drawn nowhere in the dashboard.
    replay_recorded_snapshots(
        world,
        "warning-recording.ndjson",
        concat!(
            r#"{"device_id":"0","vram_used_mb":0,"vram_total_mb":1024,"#,
            r#""gpu_utilization_pct":0.0,"temperature_c":0.0,"power_w":0.0,"clock_mhz":null}"#,
        ),
        "",
        &format!(r#""{RECORDED_WARNING}""#),
    );
}

/// One recorded instance per lifecycle state the Services manager colors. The
/// model name carries the state so the scenario can find each row by it. Each is
/// recorded as managed, because the Services manager lists only instances the
/// daemon marked as registry-owned (a recording without the field replays as
/// unmanaged and would leave the overlay empty).
fn recorded_instance(id: &str, model: &str, status_json: &str) -> String {
    format!(
        concat!(
            r#"{{"container_id":"{id}","container_name":"vllm-{id}","managed":true,"status":{status},"#,
            r#""model_name":"{model}","gpu_ids":["0"],"tensor_parallel_size":1,"#,
            r#""vram_used_mb":0,"vram_total_mb":0,"gen_tps":null,"launch_args":[],"env_vars":{{}}}}"#,
        ),
        id = id,
        model = model,
        status = status_json
    )
}

#[when(
    "the user opens the dashboard replaying a recording with running, starting, stopped and failed services"
)]
async fn open_dashboard_replaying_services_in_each_state(world: &mut E2eWorld) {
    let instances = [
        recorded_instance("c1", "state-running", r#""running""#),
        recorded_instance("c2", "state-starting", r#"{"starting":{"phase":null}}"#),
        recorded_instance("c3", "state-stopped", r#""stopped""#),
        recorded_instance("c4", "state-failed", r#""error""#),
    ]
    .join(",");
    replay_recorded_snapshots(world, "service-states-recording.ndjson", "", &instances, "");
}

#[then("the header shows that one warning is reported")]
async fn header_shows_one_warning(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("⚠ 1", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the header warning badge did not appear: {e}"));
}

#[when("the user opens the warnings")]
async fn open_warnings(world: &mut E2eWorld) {
    // `!` toggles the popup, so it is not safe to resend; the previous step
    // already waited for a frame that shows the badge, so the event loop is up.
    session(world)
        .send("!")
        .unwrap_or_else(|e| panic!("failed to open the warnings: {e}"));
}

#[then("the warning text is displayed")]
async fn warning_text_is_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen(RECORDED_WARNING, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the warning text was not shown: {e}"));
}

#[then("the warning text is no longer displayed")]
async fn warning_text_is_gone(world: &mut E2eWorld) {
    session(world)
        .wait_until_gone(RECORDED_WARNING, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the warnings popup did not close: {e}"));
}

/// The name of a child directory `dash-25` plants under the scenario's cwd;
/// `existing_folder_browser_shows_scenario_folder` asserts the browser lists
/// it by this fixed, short label rather than its full path — the browser's
/// entry list labels children by `file_name()` alone (`build_entries` in
/// `folder_browser.rs`), so this stays robust however long the host's own
/// temp directory is, unlike the browser's *header* line, which renders
/// `current_dir` verbatim in an unwrapped `Paragraph` and would silently
/// clip (and falsely fail this scenario) on a long enough temp path. The
/// space in the name is explained in dash-25's scenario comment.
const ADOPT_SCENARIO_CHILD: &str = "adopt me";

#[when("the user opens the dashboard in a scenario-owned folder")]
async fn open_dashboard_in_scenario_folder(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    let child = root.join(ADOPT_SCENARIO_CHILD);
    std::fs::create_dir_all(&child).unwrap_or_else(|e| {
        panic!(
            "failed to create scenario-owned folder {}: {e}",
            child.display()
        )
    });
    disable_lemonade_discovery_by_default(world);
    let session = TuiSession::spawn_in(world, &["dash", "--demo"], &root)
        .unwrap_or_else(|e| panic!("failed to open the dashboard in {}: {e}", root.display()));
    world.tui = Some(session);
}

/// Name of the scenario-owned directory `dash-36` (#693) spawns directly
/// into. Unlike [`ADOPT_SCENARIO_CHILD`] — a whitespace-containing *child*
/// entry listed by a browser rooted elsewhere — the space here is in this
/// directory's own name, and this directory itself is the `spawn_in` cwd.
/// Onboarding's Adopt flow seeds its browser from `std::env::current_dir()`
/// (`activate_choice` in `onboarding.rs`) with no intervening navigation, so
/// choosing "[ use this folder ]" stages an approval whose `--root` argument
/// is this exact whitespace path — the one #500's `quote_display_arg`
/// (`crates/rocm-dash-tui/src/ui/exec.rs`) is supposed to quote for display,
/// and the one dash-25 never reaches.
///
/// Kept to two short words only for readability on screen, not for wrap
/// avoidance: the approval preview's command line wraps at word boundaries
/// (`Wrap { trim: false }` in `draw_approval`) once it outgrows the popup's
/// own content width, and on a long enough host temp path it reliably does,
/// regardless of how short this constant is (PR #707 review, 2026-10-16: a
/// runner `_temp` prefix long enough to push even the bare quoted value past
/// one row). `approval_preview_quotes_whitespace_root` handles that by
/// reconstructing the popup's own wrapped body
/// (`TuiSession::popup_body_text`) rather than requiring this value to fit
/// on one physical row — see that step for why. The `--python
/// <root>/bin/python` tail is not part of what that step asserts.
const ADOPT_WHITESPACE_ROOT: &str = "a b";

#[when("the user opens the dashboard in a scenario folder whose own name has a space")]
async fn open_dashboard_in_whitespace_named_folder(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    let cwd = root.join(ADOPT_WHITESPACE_ROOT);
    std::fs::create_dir_all(&cwd).unwrap_or_else(|e| {
        panic!(
            "failed to create scenario-owned folder {}: {e}",
            cwd.display()
        )
    });
    disable_lemonade_discovery_by_default(world);
    let session = TuiSession::spawn_in(world, &["dash", "--demo"], &cwd)
        .unwrap_or_else(|e| panic!("failed to open the dashboard in {}: {e}", cwd.display()));
    world.tui = Some(session);
}

#[when("the user opens interactive chat")]
async fn open_chat(world: &mut E2eWorld) {
    open_chat_with_flags(world, &[]);
}

#[when("the user opens interactive chat naming the Anthropic provider")]
async fn open_chat_naming_a_provider(world: &mut E2eWorld) {
    // The flag the interactive chat does not apply.
    open_chat_with_flags(world, &["--provider", "anthropic"]);
}

/// `rocm chat`, with `--chat-mock` when the scenario asked for the offline
/// assistant, then `flags`, under a pseudo-terminal.
fn open_chat_with_flags(world: &mut E2eWorld, flags: &[&str]) {
    let mut args = vec!["chat"];
    if world.chat_use_mock {
        args.push("--chat-mock");
    }
    args.extend_from_slice(flags);
    // `rocm chat` starts the embedded daemon too, and discovery is on by default.
    if world.isolated_root.is_some() {
        disable_lemonade_discovery_by_default(world);
    }
    let session = TuiSession::spawn(world, &args)
        .unwrap_or_else(|e| panic!("failed to open interactive chat: {e}"));
    world.tui = Some(session);
}

/// An empty simulated host root: no `/dev/kfd`, no WSL signals, so the
/// dashboard daemon's GPU pre-flight fails whatever the runner really has.
#[given("a machine with no GPU")]
async fn machine_with_no_gpu(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(&root).expect("failed to create the simulated host root");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.into_os_string()));
}

#[when("the user opens the dashboard")]
async fn open_dashboard(world: &mut E2eWorld) {
    disable_lemonade_discovery_by_default(world);
    let tui = TuiSession::spawn(world, &["dash"])
        .unwrap_or_else(|e| panic!("failed to open the dashboard: {e}"));
    world.tui = Some(tui);
}

#[when("the user opens the launcher")]
async fn open_launcher(world: &mut E2eWorld) {
    // Bare `rocm` (no subcommand) opens the launcher front door under an
    // interactive terminal — the PTY slave satisfies `interactive_terminal()`.
    disable_lemonade_discovery_by_default(world);
    let tui = TuiSession::spawn(world, &[])
        .unwrap_or_else(|e| panic!("failed to open the launcher: {e}"));
    world.tui = Some(tui);
}

#[when("the user opens the ROCm view")]
async fn open_rocm_view(world: &mut E2eWorld) {
    // Dashboard tabs are currently ordered Home, ROCm, Serving, Observe; these
    // numeric shortcuts intentionally exercise that user-visible ordering.
    session(world)
        .send("2")
        .unwrap_or_else(|e| panic!("failed to switch to the ROCm tab: {e}"));
}

#[when("the user opens the Observe view")]
async fn open_observe_view(world: &mut E2eWorld) {
    let tui = session(world);
    tui.use_detail_size()
        .unwrap_or_else(|e| panic!("failed to enlarge the dashboard: {e}"));
    // Every scenario using this step launches the dashboard and comes straight
    // here, with no assertion in between to prove the TUI is reading input yet
    // (unlike the ROCm journey, which asserts the home view first). A key
    // written that early can be swallowed before the event loop exists, so
    // repeat it until the Observe tab is actually selected — the `●` marks the
    // active chip. The step then fails only if the dashboard never gets there,
    // not if it was slow to start.
    tui.send_until("4", "● Observe", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("failed to switch to the Observe tab: {e}"));
}

#[when("the user opens the managed services overlay")]
async fn open_services_overlay(world: &mut E2eWorld) {
    // `s` opens the services overlay, but only from the Observe tab, so the
    // step before this one is load-bearing.
    //
    // Sent exactly once, never through `send_until`: once the overlay has focus
    // the *same* key stages a stop approval for the selected row
    // (`services_manager::on_key` -> `request_lifecycle`), so a second copy
    // still queued in the terminal when the title appears would put a stop
    // modal over the overlay in any scenario whose list is not empty.
    // `send_until` says so itself - idempotent keys only.
    //
    // One send is enough here because the preceding step (`the user opens the
    // Observe view`) returns only after the dashboard has *acted on* a key, so
    // the event loop is provably reading by the time this runs. That startup
    // race is the only thing the retry bought, and it is already closed. Any
    // future ordering that drops that guarantee has to re-establish it before
    // this step, not restore the retry.
    let tui = session(world);
    tui.send("s")
        .unwrap_or_else(|e| panic!("failed to send the services overlay key: {e}"));
    tui.wait_for_screen(SERVICES_OVERLAY_TITLE, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("failed to open the services overlay: {e}"));
}

#[then("the Services overlay has no managed servers")]
async fn external_services_are_read_only(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen(
            "No managed services. Start one with `rocm serve <model> --managed`.",
            default_timeout(),
        )
        .await
        .expect("discovered external models must not become lifecycle targets");
}

#[then("the Services overlay lists the managed model with its port")]
async fn services_overlay_lists_managed_model(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let port =
        e2e_cucumber::dash_screen::endpoint_port(world.endpoint.as_deref().expect("no endpoint"))
            .expect("endpoint has a port");
    let port_cell = format!(":{port}");
    session(world)
        .wait_for_screen_where(
            "a Services row for the managed model and its port",
            |screen| {
                !screen.contains("No managed services.")
                    && screen
                        .lines()
                        .any(|line| line.contains(&model) && line.contains(&port_cell))
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("the managed service is not listed in the overlay: {e}"));
}

#[when("the user asks to stop the listed service")]
async fn user_stages_stop(world: &mut E2eWorld) {
    // Sent once: the key stages an approval, and a second copy would land on the
    // approval prompt rather than the list.
    session(world)
        .send("s")
        .unwrap_or_else(|e| panic!("failed to send the stop key: {e}"));
}

#[then("a stop approval prompt names the managed model and its port")]
async fn stop_approval_is_shown(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let port =
        e2e_cucumber::dash_screen::endpoint_port(world.endpoint.as_deref().expect("no endpoint"))
            .expect("endpoint has a port");
    let detail = format!("model: {model}   port: {port}");
    session(world)
        .wait_for_screen_where(
            "a stop approval for the managed service",
            |screen| {
                screen.contains("Review: stop service")
                    && screen.contains("Approve (y)")
                    && screen.contains(&detail)
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("no stop approval prompt appeared: {e}"));
}

#[when("the user declines the approval prompt")]
async fn user_declines_approval(world: &mut E2eWorld) {
    // Esc declines without confirming. The prompt itself going away is the
    // proof the key was read; the overlay list stays open behind it.
    let tui = session(world);
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to decline the approval: {e}"));
    tui.wait_until_gone("Review: stop service", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the approval prompt did not close: {e}"));
}

#[when("the user attempts to stop and restart the external models")]
async fn external_lifecycle_keys_do_nothing(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("sr").expect("attempt stop and restart");
    // One Escape closes the list only if neither key staged an approval or a
    // lifecycle console. In either modal, it dismisses that modal instead and
    // leaves the Services overlay open, which the next step then catches.
    // Ends on a bare ESC without waiting, so `tests/escape_steps.rs` holds the
    // step after it to the same rule as after `press_escape`.
    tui.send("\u{1b}").expect("close Services list");
}

#[then("the Services overlay closes without an approval prompt or job")]
async fn external_lifecycle_keys_left_no_modal(world: &mut E2eWorld) {
    session(world)
        .wait_until_gone(SERVICES_OVERLAY_TITLE, default_timeout())
        .await
        .expect("external lifecycle keys must not stage approval or launch a job");
}

#[then("both loaded models are still displayed")]
async fn external_models_still_visible(world: &mut E2eWorld) {
    external_models_visible(world).await;
}

#[then("the overlay reports the record that is no longer running")]
async fn services_overlay_reports_past_attempts(world: &mut E2eWorld) {
    // The overlay renders only the live instances the daemon scrapes, so the
    // failed record left no trace here at all. The count is read from the
    // registry at launch, so it survives the daemon never having seen it.
    //
    // Asserted as the one note line the overlay renders, pointer included: the
    // count is only useful attached to the command that can show the record,
    // which the overlay itself cannot. Waiting for the pointer separately would
    // also pass with it rendered anywhere else on screen, or detached from the
    // count it belongs to.
    session(world)
        .wait_for_screen(
            "1 local server record(s) are no longer running - see `rocm services list --all`",
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| {
            panic!("the overlay never counted the failed record and named how to see it: {e}")
        });
}

#[when("the user closes the managed services overlay")]
async fn close_services_overlay(world: &mut E2eWorld) {
    // An open overlay eats the quit key - it closes the overlay instead - so a
    // scenario that opened one has to close it before the quit step, or the
    // dashboard is still running when that step gives up.
    //
    // What proves it closed is the overlay's *own* title going away. A panel
    // title the overlay was covering proves nothing on its own: which Observe
    // rows the overlay's rectangle covers depends on that tab's layout - the
    // no-live-data banner shifts the band down a row - so with live telemetry
    // such a title moves out from under the overlay and is visible while the
    // overlay is still up. This step would then return early and the quit key
    // would be eaten after all. `SERVICES_OVERLAY_TITLE` is drawn by the
    // overlay itself, so its absence cannot be satisfied while it is open.
    //
    // Sent exactly once, for the reason `open_services_overlay` gives: Esc past
    // the overlay is not idempotent either - on the Observe tab it opens the
    // launcher menu (`KeyAction::OpenMenu`) - and the event loop has provably
    // been reading keys since the overlay opened.
    let tui = session(world);
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to send the services overlay close key: {e}"));
    tui.wait_until_gone(SERVICES_OVERLAY_TITLE, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("failed to close the services overlay: {e}"));
}

#[when("the user opens the Chat view")]
async fn open_chat_view(world: &mut E2eWorld) {
    // Same resend-until-it-takes rationale as `open_observe_view`: nothing
    // before this step proves the event loop is reading input yet.
    session(world)
        .send_until("5", "● Chat", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("failed to switch to the Chat tab: {e}"));
}

#[when("the user opens instance detail")]
async fn open_instance_detail(world: &mut E2eWorld) {
    // `Enter` on the Observe tab opens the selected instance's detail popup
    // (`KeyAction::OpenDetail`); the demo session always seeds at least one
    // instance, so the default selection (index 0) is always present. Enter
    // toggles `Modal::Detail` open/closed, so it is NOT safe to resend via
    // `send_until` (its own doc comment restricts that to idempotent keys) —
    // a resend while the popup is already open would immediately close it.
    // Plain `send` + `wait_for_screen` instead.
    let tui = session(world);
    // The `● Observe` marker asserted by `open_observe_view` only proves the
    // tab switch rendered — the demo replay's `InstanceDiscovered` events
    // land afterward. Sending Enter before they do finds an empty instance
    // list (`selection_len()` == 0), so `OpenDetail` is silently ignored.
    // Wait for the populated table before the (non-retryable) Enter.
    tui.wait_for_screen("Instances · AI metrics", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("instance list did not populate: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to send Enter: {e}"));
    tui.wait_for_screen("Instance · ", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("instance detail did not open: {e}"));
}

#[when("the user shrinks the terminal until the detail body overflows")]
async fn shrink_until_detail_overflows(world: &mut E2eWorld) {
    // `open_observe_view` already enlarged the terminal (`use_detail_size`)
    // before this scenario reached the detail popup, and the demo fixtures'
    // `launch_args`/`env_vars` don't overflow the args/env panes at *that*
    // size — this is the terminal size small enough to force it relative to
    // the size the scenario is actually at, not relative to the true default.
    let tui = session(world);
    tui.use_overflow_size()
        .unwrap_or_else(|e| panic!("failed to shrink the dashboard: {e}"));
    // The resize is synchronous in the emulator but the app only learns of it
    // asynchronously via SIGWINCH, so this step does not itself prove a
    // redraw at the new geometry happened — `"Instance · "` was already on
    // screen before the resize (see `open_instance_detail`), so waiting on it
    // here is satisfied immediately regardless of whether the app redrew.
    // The `Then` step's own `wait_for_screen` on the scroll hint is what
    // actually gates on the post-resize render.
}

#[when("the user shrinks the terminal to a short window")]
async fn shrink_to_a_short_window(world: &mut E2eWorld) {
    // ROCMAI-1050: the same geometry `shrink_below_menu_logo_layout` uses, under
    // a name that does not speak of the Esc menu — this is also the height at
    // which the quit prompt cut the stop command off its own remediation
    // bullet. Only resizes; the `Then` steps after it gate on a post-resize
    // frame.
    session(world)
        .use_short_size()
        .unwrap_or_else(|e| panic!("failed to shrink the dashboard: {e}"));
}

#[when("the user shrinks the terminal below the Esc menu's logo layout")]
async fn shrink_below_menu_logo_layout(world: &mut E2eWorld) {
    // ROCMAI-1042: at this height the Esc menu's modal is too short for the
    // ROCm wordmark plus its three rows, which used to make `ui::menu` return
    // without drawing anything — an empty bordered box with a live selection
    // behind it. This step only resizes; the `Then` below is what gates on a
    // post-resize frame, for the reason `shrink_until_detail_overflows`
    // spells out.
    session(world)
        .use_short_size()
        .unwrap_or_else(|e| panic!("failed to shrink the dashboard: {e}"));
}

/// Wait for `label` to be drawn as the Esc menu's *selected* row — the cursor
/// (`"▸ "`, `ui/menu.rs`) immediately followed by the whole label.
///
/// Asserting the cursor and the label together is what makes this evidence
/// about ROCMAI-1042 rather than about the word being somewhere on screen:
/// the empty-modal bug left the selection live behind a blank box, and the
/// width floor this PR adds is there so the selected row is never truncated.
/// The box at this geometry is only tall enough for two of the three rows, so
/// "every row is on screen" would be wrong here — which row the *selection* is
/// on is the thing that has to hold at every size.
async fn menu_selection_is(world: &mut E2eWorld, label: &str) {
    let wanted = format!("▸ {label}");
    wait_for_frame(
        session(world),
        "the selected dashboard menu row",
        |screen| {
            if screen.contains(&wanted) {
                Vec::new()
            } else {
                vec![wanted.clone()]
            }
        },
    )
    .await;
}

#[then("the dashboard menu shows Options as the selected action")]
async fn dashboard_menu_selects_options(world: &mut E2eWorld) {
    menu_selection_is(world, "Options").await;
}

#[when("the user moves the dashboard menu selection down")]
async fn move_dashboard_menu_selection_down(world: &mut E2eWorld) {
    // `j` is `KeyAction::MenuMove` down, the same key
    // `select_quit_from_dashboard_menu` walks with.
    session(world)
        .send("j")
        .unwrap_or_else(|e| panic!("failed to move the dashboard menu selection: {e}"));
}

#[then("the dashboard menu shows Help as the selected action")]
async fn dashboard_menu_selects_help(world: &mut E2eWorld) {
    menu_selection_is(world, "Help").await;
}

#[when("the user opens the services manager")]
async fn open_services_manager(world: &mut E2eWorld) {
    // Bound to `s` only on the Observe tab (`OpenServices`) — a manager opened
    // from a non-domain tab, which is exactly the case
    // `should_pane_back_out`'s doc comment calls out as needing Esc to close it.
    session(world)
        .send("s")
        .unwrap_or_else(|e| panic!("failed to open the services manager: {e}"));
}

#[when("the user opens the services manager with Caps Lock on")]
async fn open_services_manager_caps_lock(world: &mut E2eWorld) {
    // A PTY cannot toggle Caps Lock; `S` is the byte the terminal sends for
    // `s` with it on.
    session(world)
        .send("S")
        .unwrap_or_else(|e| panic!("failed to open the services manager: {e}"));
}

/// Sends one bare ESC and does not wait. The step after it must wait for the
/// screen to show the Escape took effect before any further key is sent: an
/// ESC that reaches the dashboard in the same read as the next key is decoded
/// together with it (ESC ESC as one Esc, ESC `q` as Alt+`q`), so a key sent
/// straight after this one can swallow it. `tests/escape_steps.rs` names the
/// crossterm code that does this, and fails unless the next step in a feature
/// file is one of the `Then` steps in its `WAITING_THENS` list.
#[when("the user presses Escape")]
async fn press_escape(world: &mut E2eWorld) {
    session(world)
        .send("\x1b")
        .unwrap_or_else(|e| panic!("failed to send Escape: {e}"));
}

#[when("the user toggles mouse capture")]
async fn toggle_mouse_capture(world: &mut E2eWorld) {
    session(world)
        .send("m")
        .unwrap_or_else(|e| panic!("failed to send m: {e}"));
}

#[then("the terminal's mouse-tracking mode is on")]
async fn mouse_tracking_mode_is_on(world: &mut E2eWorld) {
    // Polls rather than reading `mouse_capture_active()` immediately: a
    // keystroke just sent races the reader thread actually processing the
    // response bytes, the same reason every other emitted-state read in this
    // driver waits first (`wait_for_screen`, `wait_for_refusal`).
    session(world)
        .wait_for_mouse_capture(true, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("mouse-tracking mode never turned on: {e}"));
}

#[then("the terminal's mouse-tracking mode is off")]
async fn mouse_tracking_mode_is_off(world: &mut E2eWorld) {
    session(world)
        .wait_for_mouse_capture(false, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("mouse-tracking mode never turned off: {e}"));
}

// The two steps below read the footer's own label off the real screen, in the
// same scenario that reads the terminal's real tracking mode — so "the footer
// reflects the terminal's actual state" is asserted against both halves at
// once, rather than resting on in-process unit tests that never drive a
// terminal. The label fits on the Home tab at the default 80-column pty
// (`which_help_and_theme_chips_survive_at_the_minimum_supported_width` renders
// that row), so there is no width reason to check it only in-process.
//
// The released label contains the captured one, so the "on" check has to
// require `mouse off` to be absent rather than merely matching `mouse`.
#[then("the footer says mouse capture is off")]
async fn footer_says_mouse_capture_off(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the footer to read `mouse off`",
            |screen| screen.contains("mouse off"),
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("the footer never reported capture released: {e}"));
}

#[then("the footer says mouse capture is on")]
async fn footer_says_mouse_capture_on(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the footer to read `mouse` without `off`",
            |screen| screen.contains("mouse") && !screen.contains("mouse off"),
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("the footer never reported capture restored: {e}"));
}

#[when("the user opens dashboard help")]
async fn open_dashboard_help(world: &mut E2eWorld) {
    session(world)
        .send("?")
        .unwrap_or_else(|e| panic!("failed to open dashboard help: {e}"));
}

#[when("the user closes dashboard help")]
async fn close_dashboard_help(world: &mut E2eWorld) {
    session(world)
        .send("?")
        .unwrap_or_else(|e| panic!("failed to close dashboard help: {e}"));
}

#[when("the user opens the command palette")]
async fn open_command_palette(world: &mut E2eWorld) {
    session(world)
        .send(":")
        .unwrap_or_else(|e| panic!("failed to open the command palette: {e}"));
}

#[when("the user opens the theme picker")]
async fn open_theme_picker(world: &mut E2eWorld) {
    let tui = session(world);
    // `t` toggles `Modal::ThemePicker` open/closed, so it is NOT safe to resend
    // via `send_until` (its own doc comment restricts that to idempotent
    // keys) — a resend after the picker is already open would immediately
    // close it. Nothing before this step proves the event loop is reading
    // input yet, so wait for the Home tab's readiness marker before the
    // (non-retryable) `t`, same rationale as `open_instance_detail`.
    tui.wait_for_screen("Updates", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("dashboard home view did not become ready: {e}"));
    tui.send("t")
        .unwrap_or_else(|e| panic!("failed to open the theme picker: {e}"));
    tui.wait_for_screen(
        "Theme — j/k select, Enter apply, Esc cancel",
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("theme picker did not open: {e}"));
}

#[when("the user chooses Serving")]
async fn choose_serving(world: &mut E2eWorld) {
    let tui = session(world);
    // The palette initially selects Home; Serving is the third destination, so
    // two downward moves intentionally assert the current destination ordering.
    tui.send("jj")
        .unwrap_or_else(|e| panic!("failed to select Serving: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to open Serving: {e}"));
}

#[when("the user opens the serve wizard")]
async fn open_serve_wizard(world: &mut E2eWorld) {
    // `w` opens the serve wizard, but only from the Observe tab (`actions.rs`),
    // so the preceding `the user opens the Observe view` step is load-bearing
    // — it also proves the event loop is reading input, the same way
    // `open_services_overlay` relies on it for `s`.
    let tui = session(world);
    tui.send("w")
        .unwrap_or_else(|e| panic!("failed to open the serve wizard: {e}"));
    tui.wait_for_screen("Serve a model", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("serve wizard did not open: {e}"));
}

#[then("the serve wizard shows only the model, Advanced settings, and Launch")]
async fn serve_wizard_shows_only_basic_fields(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("[ Launch ]", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("serve wizard did not finish drawing: {e}"));
    let screen = tui.screen_text();
    assert!(
        screen.contains("Model   ")
            && screen.contains("Advanced settings ▸ Automatic")
            && screen.contains("[ Launch ]"),
        "serve wizard is missing one of its collapsed-view fields:\n{screen}"
    );
    assert!(
        !screen.contains("Engine  ")
            && !screen.contains("Device  ")
            && !screen.contains("Host    ")
            && !screen.contains("Port    ")
            && !screen.contains("Mode    "),
        "serve wizard shows an advanced field while collapsed:\n{screen}"
    );
}

// `Field::Model` is at index 0 of the collapsed `BASIC_FIELDS`, so one Down
// reaches `Field::Advanced`. Arrow keys are sent as their raw VT100 escape
// sequences, same as a real terminal would report them; the wizard's `on_key`
// only matches literal `KeyCode::Up`/`Down`, not vim-style `j`/`k`, so those
// would be typed straight into the focused field instead of moving focus.
#[when("the user expands the serve wizard's Advanced settings")]
async fn expand_serve_wizard_advanced(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\x1b[B")
        .unwrap_or_else(|e| panic!("failed to move to Advanced settings: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to expand Advanced settings: {e}"));
    tui.wait_for_screen("Advanced settings ▾", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("Advanced settings did not expand: {e}"));
}

// With Advanced expanded, focus is still on `Field::Advanced` (index 1 of the
// full `FIELDS` order); three more Downs walk Engine → Device → Host.
#[when("the user starts editing the serve wizard's Host field")]
async fn start_editing_serve_wizard_host(world: &mut E2eWorld) {
    let tui = session(world);
    for _ in 0..3 {
        tui.send("\x1b[B")
            .unwrap_or_else(|e| panic!("failed to move toward the Host field: {e}"));
    }
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to start editing the Host field: {e}"));
    tui.wait_for_screen("editing host", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("Host field editor did not open: {e}"));
}

#[when(expr = "the user types {string} into the serve wizard")]
async fn type_into_serve_wizard(world: &mut E2eWorld, text: String) {
    session(world)
        .send(&text)
        .unwrap_or_else(|e| panic!("failed to type {text:?} into the serve wizard: {e}"));
}

#[then("the serve wizard is still open with the host unchanged")]
async fn serve_wizard_still_open_host_unchanged(world: &mut E2eWorld) {
    // Every part is read from the one frame that ended the wait rather than
    // from a second read of the screen.
    wait_for_frame(
        session(world),
        "the serve wizard with its Host edit cancelled",
        |screen| {
            let mut missing = Vec::new();
            if screen.contains("editing host") {
                missing.push("the Host edit cancelled".to_owned());
            }
            if !screen.contains("Serve a model") {
                missing.push("\"Serve a model\" (the wizard still open)".to_owned());
            }
            if !screen.contains("[127.0.0.1]") {
                missing.push("\"[127.0.0.1]\" (the host unchanged)".to_owned());
            }
            missing
        },
    )
    .await;
}

#[when(expr = "the user presses Down {int} times in the serve wizard")]
async fn press_down_in_serve_wizard(world: &mut E2eWorld, times: u32) {
    for _ in 0..times {
        session(world)
            .send("\x1b[B")
            .unwrap_or_else(|e| panic!("failed to move down in the serve wizard: {e}"));
    }
}

#[when("the user presses Enter in the serve wizard")]
async fn press_enter_in_serve_wizard(world: &mut E2eWorld) {
    session(world)
        .send("\r")
        .unwrap_or_else(|e| panic!("failed to press Enter in the serve wizard: {e}"));
}

#[when(expr = "the user presses Right {int} times in the serve wizard")]
async fn press_right_in_serve_wizard(world: &mut E2eWorld, times: u32) {
    for _ in 0..times {
        session(world)
            .send("\x1b[C")
            .unwrap_or_else(|e| panic!("failed to cycle right in the serve wizard: {e}"));
    }
}

// Enter on the Model field (where the wizard opens focused) is what opens the
// recipe picker, so this step deliberately does no navigation first.
#[when("the user opens the model list")]
async fn open_model_list(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to open the model list: {e}"));
    tui.wait_for_screen("Pick a model recipe", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the model list did not open: {e}"));
}

#[then(expr = "the model list offers {string} normally")]
async fn model_list_offers_normally(world: &mut E2eWorld, model: String) {
    let tui = session(world);
    tui.wait_for_screen(&model, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("{model} is not listed: {e}"));
    let screen = tui.screen_text();
    let row = screen
        .lines()
        .find(|line| line.contains(&model))
        .unwrap_or_else(|| panic!("no row for {model}:\n{screen}"));
    assert!(
        !row.contains("unavailable:"),
        "{model} is wrongly marked unavailable:\n{row}"
    );
}

#[then("the model list marks nothing as unavailable")]
async fn model_list_marks_nothing(world: &mut E2eWorld) {
    let screen = session(world).screen_text();
    assert!(
        !screen.contains("unavailable:"),
        "a host that can serve every engine marked something:\n{screen}"
    );
}

// The approval card is what the user is asked to approve, so the staged
// command line is asserted there: an automatic form stages a bare
// `serve <model>`, with no engine or port flag the CLI should be choosing.
#[then(expr = "the serve wizard asks to approve {string} with an automatic port")]
async fn serve_wizard_asks_to_approve_automatic(world: &mut E2eWorld, command: String) {
    let tui = session(world);
    tui.wait_for_screen(
        "Port: automatic; endpoint shown after launch",
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("the serve wizard did not stage an approval: {e}"));
    let screen = tui.screen_text();
    assert!(
        screen.contains(&command) && !screen.contains("--engine") && !screen.contains("--port"),
        "expected a bare `{command}` with no engine or port flag:\n{screen}"
    );
}

/// The approval card is up AND carries `--engine <engine>`.
///
/// Pins the key arithmetic the Windows-only engine-gate scenarios depend on:
/// if cycling or the walk to Launch were off by one, Enter would do something
/// else and no approval would be staged — which on the Windows lane would look
/// identical to the refusal those scenarios are asserting.
#[then(expr = "the serve wizard stages a launch on {string}")]
async fn serve_wizard_stages_launch_on(world: &mut E2eWorld, engine: String) {
    let tui = session(world);
    tui.wait_for_screen(
        "Port: automatic; endpoint shown after launch",
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("the serve wizard did not stage an approval: {e}"));
    let screen = tui.screen_text();
    let flag = format!("--engine {engine}");
    assert!(
        screen.contains(&flag),
        "expected the staged command to carry `{flag}`:\n{screen}"
    );
}

#[then("the serve wizard approval closes and the wizard stays open")]
async fn serve_wizard_approval_closes_wizard_stays(world: &mut E2eWorld) {
    // Waiting for the approval to clear between two Escapes keeps them from
    // coalescing into one in the same PTY read, and shows the first one closed
    // only the approval. Both halves are read from the one frame that ended
    // the wait rather than from a second read of the screen.
    wait_for_frame(
        session(world),
        "the serve wizard with its approval closed",
        |screen| {
            let mut missing = Vec::new();
            if screen.contains("Port: automatic; endpoint shown after launch") {
                missing.push("the serve approval closed".to_owned());
            }
            if !screen.contains("Serve a model") {
                missing.push("\"Serve a model\" (the wizard still open)".to_owned());
            }
            missing
        },
    )
    .await;
}

#[then(expr = "the serve wizard refuses to launch and says {string}")]
async fn serve_wizard_refuses_to_launch(world: &mut E2eWorld, message: String) {
    let tui = session(world);
    tui.wait_for_screen(&message, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the serve wizard did not refuse the launch: {e}"));
    let screen = tui.screen_text();
    assert!(
        screen.contains("Serve a model") && !screen.contains("Port: automatic;"),
        "a refused launch must leave the form open and stage nothing:\n{screen}"
    );
}

#[then("the model list closes and the serve wizard stays open")]
async fn model_list_closes_wizard_stays(world: &mut E2eWorld) {
    // Waiting for the list to clear between two Escapes keeps them from
    // coalescing into one in the same PTY read, and shows the first one closed
    // only the list. Both halves are read from the one frame that ended the
    // wait rather than from a second read of the screen.
    wait_for_frame(
        session(world),
        "the serve wizard with its model list closed",
        |screen| {
            let mut missing = Vec::new();
            if screen.contains("Pick a model recipe") {
                missing.push("the model list closed".to_owned());
            }
            if !screen.contains("Serve a model") {
                missing.push("\"Serve a model\" (the wizard still open)".to_owned());
            }
            missing
        },
    )
    .await;
}

#[then("the serve wizard is closed")]
async fn serve_wizard_closed(world: &mut E2eWorld) {
    session(world)
        .wait_until_gone("Serve a model", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the serve wizard is still open after Escape: {e}"));
}

#[when("the user opens onboarding setup")]
async fn open_onboarding_setup(world: &mut E2eWorld) {
    // `n` opens the onboarding wizard from the Observe tab
    // (`KeyAction::OpenOnboarding`). Same resend-until-it-takes rationale as
    // `open_observe_view`: nothing before this proves the event loop is
    // reading input yet. The wizard's panel title is step-independent, so it
    // is a safe marker regardless of which step renders first.
    session(world)
        .send_until("n", "Welcome to ROCm — first-run setup", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("failed to open onboarding setup: {e}"));
}

#[when("the user continues past the onboarding welcome screen")]
async fn continue_past_onboarding_welcome(world: &mut E2eWorld) {
    session(world)
        .send("\r")
        .unwrap_or_else(|e| panic!("failed to continue past the welcome screen: {e}"));
}

#[when("the user chooses to install the ROCm SDK")]
async fn choose_install_rocm_sdk(world: &mut E2eWorld) {
    // "Install ROCm SDK (pip)" is the choose-menu's default (first) entry, so
    // confirming needs no prior navigation keys.
    session(world)
        .send("\r")
        .unwrap_or_else(|e| panic!("failed to choose Install ROCm SDK: {e}"));
}

#[when("the user chooses to adopt an existing folder")]
async fn choose_adopt_existing_folder(world: &mut E2eWorld) {
    // "Adopt an existing ROCm folder" is the choose-menu's second entry, one
    // `Down` past the default "Install ROCm SDK (pip)".
    session(world)
        .send("j\r")
        .unwrap_or_else(|e| panic!("failed to choose Adopt an existing folder: {e}"));
}

#[when("the user browses for an install folder")]
async fn browse_for_install_folder(world: &mut E2eWorld) {
    session(world)
        .send("\t")
        .unwrap_or_else(|e| panic!("failed to open the install-folder browser: {e}"));
}

#[when("the user chooses the current folder")]
async fn choose_current_folder(world: &mut E2eWorld) {
    // "[ use this folder ]" is the browser's first, already-selected entry.
    session(world)
        .send("\r")
        .unwrap_or_else(|e| panic!("failed to choose the current folder: {e}"));
}

#[when("the user closes onboarding setup")]
async fn close_onboarding_setup(world: &mut E2eWorld) {
    // Two `Esc`: the first backs out of whichever sub-view currently has
    // focus — the SDK Configure channel/pin sub-view (reached via Install
    // SDK; its own folder browser, opened with `Tab`, is always closed by
    // the time this step runs, as in dash-23) or the Adopt-path's own folder
    // browser — the second closes the wizard entirely; it owns every key
    // while open (see `draw_onboarding`'s doc comment), so `q` cannot reach
    // the dashboard until it is gone. Each sub-view leaves its own marker on
    // screen (the Configure sub-view's "Tab browse folder" footer hint, or
    // the Adopt browser's own popup title); wait for one of them to actually
    // render — a single snapshot can race a step immediately before this
    // one that is still mid-repaint — then wait for that marker to clear
    // before the second `Esc`, or the two `Esc` bytes can land in the same
    // PTY read and coalesce into one `KeyCode::Esc` (crossterm reads
    // back-to-back ESC bytes as a single Esc key), which only backs out of
    // the sub-view and leaves the wizard open. Configure's own folder
    // browser ("Pick an install folder") is rejected outright rather than
    // silently waited past: closing it is the caller's job, not this
    // step's, so seeing it here means a scenario called this step too
    // early.
    const CONFIGURE_FOOTER: &str = "Tab browse folder";
    const ADOPT_BROWSER_TITLE: &str = "Pick an existing ROCm folder";
    const CONFIGURE_BROWSER_TITLE: &str = "Pick an install folder";
    let tui = session(world);
    // Recorded from inside the predicate below, not re-read from a second
    // `screen_text()` call afterward — the screen can keep moving between
    // the predicate matching and a later read, so only the frame the
    // predicate actually saw can be trusted to name which marker matched.
    let mut open_sub_view_marker: Option<&'static str> = None;
    tui.wait_for_screen_where(
        &format!("{CONFIGURE_FOOTER:?} or {ADOPT_BROWSER_TITLE:?} to appear"),
        |screen| {
            assert!(
                !screen.contains(CONFIGURE_BROWSER_TITLE),
                "the install-folder browser is still open; close it before calling this step:\n{screen}"
            );
            open_sub_view_marker = if screen.contains(ADOPT_BROWSER_TITLE) {
                Some(ADOPT_BROWSER_TITLE)
            } else if screen.contains(CONFIGURE_FOOTER) {
                Some(CONFIGURE_FOOTER)
            } else {
                None
            };
            open_sub_view_marker.is_some()
        },
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| {
        panic!("no sub-view is open, so there is nothing to close before the wizard itself: {e}")
    });
    let open_sub_view_marker =
        open_sub_view_marker.expect("wait_for_screen_where succeeded without recording a marker");
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to leave the open sub-view: {e}"));
    tui.wait_until_gone(open_sub_view_marker, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("sub-view did not close: {e}"));
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to close onboarding: {e}"));
    tui.wait_until_gone("Welcome to ROCm — first-run setup", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("onboarding wizard did not close: {e}"));
}

/// The approval modal's own popup title (`format!("Review: {}", req.title)`
/// in `draw_approval`, with `req.title` set from `OnboardingChoice::title()`
/// in `stage_approval`), used by `deny_adopt_approval_and_close_onboarding`
/// both to wait for the modal and as proof it closed.
const ADOPT_APPROVAL_TITLE: &str = "Review: adopt existing ROCm folder";

#[when("the user denies the adopt approval and closes onboarding setup")]
async fn deny_adopt_approval_and_close_onboarding(world: &mut E2eWorld) {
    // `close_onboarding_setup` above closes the two sub-views it was written
    // for (Configure, and the Adopt folder browser), but a staged approval is
    // a third, later sub-view neither of its markers matches — this scenario
    // (dash-36, #693) is the first to reach one. Same double-Esc shape:
    // the first Esc denies the approval (`on_key`'s approval-focused branch
    // treats Esc the same as `n`/`q` — `ApprovalVerdict::Cancel`), landing
    // back on the bare Choose step with nothing else open; the second Esc
    // then closes the wizard itself from there (`OnboardingStep::Choose`'s
    // own Esc arm). Waiting for the approval's own title to clear between
    // the two keys avoids the same coalescing risk `close_onboarding_setup`
    // guards against: two bare ESC bytes arriving in the same PTY read
    // collapse into a single `KeyCode::Esc`, which would only dismiss the
    // approval and leave the wizard open.
    let tui = session(world);
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to deny the adopt approval: {e}"));
    tui.wait_until_gone(ADOPT_APPROVAL_TITLE, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the adopt approval prompt did not close: {e}"));
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to close onboarding: {e}"));
    tui.wait_until_gone("Welcome to ROCm — first-run setup", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("onboarding wizard did not close: {e}"));
}

#[when("the user accepts the local endpoint")]
async fn accept_local_endpoint(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("Your request only leaves this machine", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("local endpoint consent did not appear: {e}"));
    tui.send("y")
        .unwrap_or_else(|e| panic!("failed to accept local endpoint: {e}"));
}

/// Mid-session re-detect-and-accept, through the `/detect` slash command
/// (`crates/rocm-dash-tui/src/app/slash.rs`) — the only way to swap the local
/// engine once chat is already accepted (the pre-accept gate's `d`/`y` keys no
/// longer apply). Accepting consent already focused the input (see
/// `send_managed_model_message`), so this types straight into it.
#[when("the user detects and accepts a local engine")]
async fn detect_and_accept_local_engine(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("/detect")
        .unwrap_or_else(|e| panic!("failed to type /detect: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit /detect: {e}"));
    tui.wait_for_screen("Detected a local engine:", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the local-engine detection offer never appeared: {e}"));
    tui.send("/detect accept")
        .unwrap_or_else(|e| panic!("failed to type /detect accept: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit /detect accept: {e}"));
}

#[when("the user sends a message to the managed model")]
async fn send_managed_model_message(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat surface never became ready: {e}"));
    // No `i` here: accepting local-endpoint consent (`accept_chat_consent`) already
    // focused the input, so an extra `i` would be typed as a literal character
    // instead of a focus gesture (contrast the offline path in
    // `send_gpu_message`, whose `--chat-mock` consent does not focus the input).
    tui.send(MANAGED_MODEL_PROMPT)
        .unwrap_or_else(|e| panic!("failed to type the chat message: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit the chat message: {e}"));
}

#[when("the user asks the managed model to start a model server")]
async fn ask_managed_model_to_start_server(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat surface never became ready: {e}"));
    // Consent already focused the input; see `send_managed_model_message`.
    tui.send(START_SERVER_PROMPT)
        .unwrap_or_else(|e| panic!("failed to type the chat message: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit the chat message: {e}"));
}

#[when("the user sends a message about GPU health")]
async fn send_gpu_message(world: &mut E2eWorld) {
    let tui = session(world);
    // Wait for the accepted, empty chat surface before typing so the input is
    // ready to receive focus.
    tui.wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat surface never became ready: {e}"));
    // `i` focuses the input; then the message, then Enter to submit.
    tui.send("i")
        .unwrap_or_else(|e| panic!("failed to focus the chat input: {e}"));
    tui.send("how is gpu-2 doing")
        .unwrap_or_else(|e| panic!("failed to type the chat message: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit the chat message: {e}"));
}

/// Counterpart of `send_gpu_message` for a chat input that is already
/// focused — `dash-29`'s `/quit`-then-decline round trip (`try_quit_chat`
/// presses `i` to focus before typing `/quit`) leaves `chat_focused` set,
/// since nothing on the decline path blurs it. Sending `send_gpu_message`'s
/// own leading `i` there would be read as a literal character rather than a
/// focus gesture (`actions.rs`'s `chat.focused` branch maps `Char('i')` to
/// `ChatInput('i')`, not `ChatFocus`), corrupting the message into
/// `"ihow is gpu-2 doing"` — not caught by this scenario only because the
/// mock replies to anything that isn't the approval-trigger phrase. Mirrors
/// `send_managed_model_message`'s own already-focused pattern.
#[when("the user sends a message about GPU health without refocusing the input")]
async fn send_gpu_message_already_focused(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat surface never became ready: {e}"));
    tui.send("how is gpu-2 doing")
        .unwrap_or_else(|e| panic!("failed to type the chat message: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit the chat message: {e}"));
}

#[when("the user sends a message that triggers a tool approval")]
async fn send_approval_trigger_message(world: &mut E2eWorld) {
    let tui = session(world);
    // Wait for the accepted, empty chat surface before typing so the input is
    // ready to receive focus.
    tui.wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat surface never became ready: {e}"));
    // `i` focuses the input; then the message, then Enter to submit. The
    // phrase must match `MockAgentClient`'s trigger ("install the sdk") without
    // colliding with `send_gpu_message`'s "how is gpu-2 doing".
    tui.send("i")
        .unwrap_or_else(|e| panic!("failed to focus the chat input: {e}"));
    tui.send("please install the sdk")
        .unwrap_or_else(|e| panic!("failed to type the chat message: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit the chat message: {e}"));
}

#[when("the user confirms the approval prompt without moving the cursor")]
async fn confirm_approval_without_moving(world: &mut E2eWorld) {
    session(world)
        .send("\r")
        .unwrap_or_else(|e| panic!("failed to press Enter on the approval prompt: {e}"));
}

async fn quit_tui(world: &mut E2eWorld, surface: &str) {
    session(world)
        .quit_and_wait(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("{surface} did not exit cleanly: {e}"));
}

#[when("the user quits the dashboard")]
async fn quit_dashboard(world: &mut E2eWorld) {
    quit_tui(world, "the dashboard").await;
}

#[when("the user quits the dashboard with Caps Lock on")]
async fn quit_dashboard_caps_lock(world: &mut E2eWorld) {
    // Sent once, not resent like `quit_and_wait` does: the previous step waited
    // for the idle Observe frame, so nothing transient can swallow the key.
    // Demo data never serves a model (`AppState::has_live_instance`), so no
    // quit-confirm prompt opens.
    session(world)
        .send_once_and_wait("Q", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the dashboard did not quit on Q: {e}"));
}

// ── Two dashboards at once (dash-56) ───────────────────────────────

/// Wait until `tui`'s header says it is connected to a telemetry daemon.
///
/// The header carries the socket path and is cut off before "rocm daemon" at
/// the default 80-column pty, so the terminal is widened first. Match
/// "· rocm daemon" rather than "connected", which "disconnected" contains.
async fn wait_until_connected(tui: &mut TuiSession, which: &str) {
    tui.use_wide_size()
        .unwrap_or_else(|e| panic!("failed to enlarge {which}: {e}"));
    tui.wait_for_screen_where(
        "the connected header",
        |screen| screen.contains("· rocm daemon"),
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("{which} is not connected to a telemetry daemon: {e}"));
}

const fn second_session(world: &mut E2eWorld) -> &mut TuiSession {
    world
        .second_tui
        .as_mut()
        .expect("no second dashboard is open for this scenario")
}

#[then("the dashboard is connected to its telemetry daemon")]
async fn dashboard_connected(world: &mut E2eWorld) {
    wait_until_connected(session(world), "the dashboard").await;
}

/// Same isolated environment as the first, so the same socket path: the
/// second dashboard finds the first one's daemon there.
#[when("the user opens a second dashboard")]
async fn open_second_dashboard(world: &mut E2eWorld) {
    let tui = TuiSession::spawn(world, &["dash"])
        .unwrap_or_else(|e| panic!("failed to open a second dashboard: {e}"));
    world.second_tui = Some(tui);
}

#[then("the second dashboard is connected to its telemetry daemon")]
async fn second_dashboard_connected(world: &mut E2eWorld) {
    wait_until_connected(second_session(world), "the second dashboard").await;
}

/// Records how many connections the client log holds first, so the surviving
/// dashboard's reconnection can be told from the connection it already had.
/// Both dashboards are connected by now, but the log is written through a
/// non-blocking appender, so the second one's line may not be in the file
/// yet; wait for both lines first, or that line arriving late would pass for
/// the reconnection.
#[when("the user quits the first dashboard")]
async fn quit_first_dashboard(world: &mut E2eWorld) {
    let log_dir = world.app_paths().client_log_dir();
    wait_for_log_lines(
        &log_dir,
        CLIENT_CONNECTED,
        2,
        "both dashboards' connections before the first one quits",
    )
    .await;
    world.dash_connections_before_quit =
        Some(client_log(&log_dir).matches(CLIENT_CONNECTED).count());
    quit_tui(world, "the first dashboard").await;
}

/// Everything the dashboards of this scenario wrote to the client log in
/// `log_dir`. Every `rocm` process of the scenario appends to the same daily
/// file.
fn client_log(log_dir: &std::path::Path) -> String {
    std::fs::read_dir(log_dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter_map(|entry| std::fs::read_to_string(entry.path()).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// The line the TUI client logs (with its `rocm_dash_tui::client` target)
/// once per connection to a telemetry daemon, in
/// `crates/rocm-dash-tui/src/client.rs`; this crate cannot import it, so the
/// text is copied. Change them together.
const CLIENT_CONNECTED: &str = "rocm_dash_tui::client: connected";

/// Wait until the client log in `log_dir` holds at least `count` lines
/// containing `needle`.
async fn wait_for_log_lines(log_dir: &std::path::Path, needle: &str, count: usize, what: &str) {
    let deadline = tokio::time::Instant::now() + default_timeout();
    loop {
        let seen = client_log(log_dir).matches(needle).count();
        if seen >= count {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "{what}: the client log holds {seen} of the {count} `{needle}` lines expected"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Where `rocm dash` puts its telemetry socket under the scenario's
/// environment: `rocmdashd.sock` directly in `XDG_RUNTIME_DIR` (see `pty_env`).
fn telemetry_socket_path(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("runtime")
        .join("rocmdashd.sock")
}

/// What the file at the socket path holds, so the scenario can tell the very
/// same file is still there.
const NOT_A_SOCKET_CONTENTS: &str = "not a socket: leave me alone\n";

#[given("a file that is not a socket sits where the dashboard's telemetry socket goes")]
async fn file_at_telemetry_socket_path(world: &mut E2eWorld) {
    let path = telemetry_socket_path(world);
    std::fs::create_dir_all(path.parent().expect("socket path has a parent"))
        .expect("failed to create the runtime dir");
    std::fs::write(&path, NOT_A_SOCKET_CONTENTS).expect("failed to plant the file");
}

/// `text` with all whitespace removed: a long report line wraps across
/// screen rows, possibly at a space, so both sides of a match are squashed.
fn squash(text: &str) -> String {
    text.split_whitespace().collect()
}

/// [`squash`] for text still inside a panel, where the border characters of
/// each row would otherwise land in the middle of a wrapped sentence.
fn squash_frame(screen: &str) -> String {
    squash(&e2e_cucumber::dash_screen::strip_box_drawing(screen))
}

/// Read once the dashboard has exited: the report goes to the terminal the
/// dashboard gave back, so it is on the main screen. A long line wraps across
/// rows, possibly at a space, so whitespace is dropped from both sides before
/// matching.
///
/// The fixed text matched here is copied from the producer, because this
/// crate does not depend on `rocm` or `rocm-dash-daemon`: the tail of
/// `REPORT_COULD_NOT_START` from "telemetry daemon", `REPORT_LOG_LINE` without
/// its leading `rocm: `, and the fragment "could not serve its socket" of
/// `KEEPER_WARNING`, all in `apps/rocm/src/dash_daemon.rs`, plus all of
/// `NOT_A_SOCKET` in `crates/rocm-dash-daemon/src/server.rs`. Change them
/// together.
#[then("the dashboard reports that its telemetry daemon could not use that file")]
async fn dashboard_reports_unusable_socket(world: &mut E2eWorld) {
    let path = telemetry_socket_path(world).display().to_string();
    let screen = session(world).drain_final_screen().await;
    let shown = squash(&screen);
    assert!(
        shown.contains(&squash(&format!(
            "telemetry daemon could not start: {path} exists and is not a socket"
        ))),
        "expected the dashboard to say it could not start because {path} is not a \
         socket, got:\n{screen}"
    );
    // The report names the log only when the warning was recorded there, so
    // check the log really holds it.
    let log_dir = world.app_paths().client_log_dir();
    assert!(
        shown.contains(&squash(&format!(
            "each failed attempt is logged in the files under {}",
            log_dir.display()
        ))),
        "expected the report to name {}, got:\n{screen}",
        log_dir.display()
    );
    let logged = client_log(&log_dir);
    assert!(
        logged.contains("could not serve its socket") && logged.contains(&path),
        "the log the report points at holds no warning about {path}"
    );
}

// ── A daemon that stopped serving (dash-59) ───────────────────────

/// Undo [`socket_directory_becomes_unreadable`], best effort, from the world's
/// teardown, so the isolated root can be removed.
#[cfg(unix)]
pub(crate) fn restore_telemetry_socket_dir_permissions(root: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    let dir = root.join("runtime");
    if dir.is_dir() {
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
}

/// The directory the telemetry socket sits in stops being readable: the
/// daemon serving it can no longer check its socket, and no client can reach
/// it. Root ignores directory permissions, hence `@requires-dir-permissions`.
#[when("the folder holding the dashboard's telemetry socket stops being readable")]
async fn socket_directory_becomes_unreadable(world: &mut E2eWorld) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = telemetry_socket_path(world)
            .parent()
            .expect("the socket path has a parent")
            .to_path_buf();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o000))
            .unwrap_or_else(|e| panic!("failed to make {} unreadable: {e}", dir.display()));
    }
    #[cfg(not(unix))]
    {
        let _ = world;
        panic!("dash-59 is Linux only (@requires-os:linux): no telemetry socket here");
    }
}

/// A serving daemon gives its path up after five unreadable checks two
/// seconds apart, and its keeper then logs the failure (`KEEPER_WARNING` in
/// `apps/rocm/src/dash_daemon.rs`; its fragment "could not serve its socket"
/// is copied here, as for dash-57).
#[when("the dashboard stays open until its telemetry daemon stops serving")]
async fn stay_open_until_daemon_stops_serving(world: &mut E2eWorld) {
    wait_for_log_lines(
        &world.app_paths().client_log_dir(),
        "could not serve its socket",
        1,
        "the telemetry daemon did not stop serving",
    )
    .await;
}

#[then("the dashboard shows it is disconnected from its telemetry daemon")]
async fn dashboard_shows_disconnected(world: &mut E2eWorld) {
    let tui = session(world);
    tui.use_wide_size()
        .unwrap_or_else(|e| panic!("failed to enlarge the dashboard: {e}"));
    tui.wait_for_screen_where(
        "the disconnected header",
        |screen| screen.contains("disconnected") && !screen.contains("· rocm daemon"),
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("the dashboard does not show it is disconnected: {e}"));
}

/// Matches the tail of `REPORT_STOPPED_SERVING` (`apps/rocm/src/dash_daemon.rs`)
/// from "telemetry daemon", copied as for dash-57. What follows it is the
/// error of the daemon's last attempt, which names the socket path.
#[then("the dashboard reports that its telemetry daemon stopped serving")]
async fn dashboard_reports_daemon_stopped_serving(world: &mut E2eWorld) {
    let path = telemetry_socket_path(world).display().to_string();
    let screen = session(world).drain_final_screen().await;
    let shown = squash(&screen);
    let opening = squash("telemetry daemon stopped serving:");
    let Some((_, report)) = shown.split_once(&opening) else {
        panic!("expected the dashboard to say its telemetry daemon stopped serving, got:\n{screen}")
    };
    assert!(
        report.contains(&squash(&path)),
        "expected the report to name {path}, got:\n{screen}"
    );
    assert!(
        !shown.contains(&squash("telemetry daemon could not start:")),
        "a daemon that served must not be reported as unable to start:\n{screen}"
    );
}

#[then("that file is left in place")]
async fn file_left_in_place(world: &mut E2eWorld) {
    let path = telemetry_socket_path(world);
    let contents = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{} is gone: {e}", path.display()));
    assert_eq!(contents, NOT_A_SOCKET_CONTENTS, "the file was changed");
}

/// The first dashboard ran the daemon, so its exit drops the second one's
/// connection, and the header the second one showed before that still reads
/// connected: a check of the header alone could pass on that stale frame. The
/// disconnected header in between is no reliable marker either -- it is on
/// screen for as little as the client's first 250 ms reconnect wait, which
/// can be over before this step starts. So the step first waits for the
/// client log to record one more connection than it held when the first
/// dashboard was quit -- the surviving dashboard connecting to the daemon
/// that took over, the only daemon left -- and then for the connected header.
#[then("the second dashboard is connected to its telemetry daemon again")]
async fn second_dashboard_connected_again(world: &mut E2eWorld) {
    let before = world
        .dash_connections_before_quit
        .expect("the first dashboard was not quit by this scenario");
    wait_for_log_lines(
        &world.app_paths().client_log_dir(),
        CLIENT_CONNECTED,
        before + 1,
        "the second dashboard did not connect again",
    )
    .await;
    wait_until_connected(second_session(world), "the second dashboard").await;
}

// ── Benchmark results across a hand-off (dash-58) ─────────────────

/// The cells of the benchmark results dash-58 records: names nothing else on
/// the dashboard shows.
const RECORDED_BENCH_CELLS: [&str; 2] = ["handoff-a", "handoff-b"];

/// Writes them to the benchmark CSV the telemetry daemon reads by default,
/// `bench/results.csv` under the data directory (the file `rocm bench load`
/// writes).
#[given("two benchmark results have been recorded")]
async fn two_benchmark_results_recorded(world: &mut E2eWorld) {
    let csv = world.app_paths().data_dir.join("bench").join("results.csv");
    std::fs::create_dir_all(csv.parent().expect("the CSV path has a parent"))
        .expect("failed to create the bench directory");
    let rows = RECORDED_BENCH_CELLS
        .map(|cell| format!("{cell},1,e2e-model\n"))
        .concat();
    std::fs::write(&csv, format!("cell,run,model\n{rows}"))
        .expect("failed to record the benchmark results");
}

#[when("the user opens the Observe view of the second dashboard")]
async fn open_observe_view_of_second(world: &mut E2eWorld) {
    second_session(world)
        .send_until("4", "● Observe", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the second dashboard did not open Observe: {e}"));
}

/// The total in the Bench rows table's title, `Bench rows · N total`.
fn bench_rows_total(screen: &str) -> Option<usize> {
    let (_, rest) = screen.split_once("Bench rows · ")?;
    rest.split_once(" total")?.0.trim().parse().ok()
}

/// How long the list must keep showing exactly the recorded rows once it
/// has: rows sent twice arrive within milliseconds of the first copy.
const BENCH_ROWS_SETTLE: Duration = Duration::from_secs(1);

/// Wait until `daemons` telemetry daemons have read the recorded results
/// (each logs `bench rows broadcast` once when it reads them, in
/// `crates/rocm-dash-daemon/src/runner.rs`; copied, as above), then until the
/// second dashboard's Bench table lists exactly those rows, and require it to
/// keep listing exactly those for [`BENCH_ROWS_SETTLE`].
async fn assert_second_lists_recorded_rows_once(world: &mut E2eWorld, daemons: usize) {
    wait_for_log_lines(
        &world.app_paths().client_log_dir(),
        "bench rows broadcast",
        daemons,
        "the telemetry daemon did not read the recorded benchmark results",
    )
    .await;
    let recorded = RECORDED_BENCH_CELLS.len();
    let tui = second_session(world);
    tui.use_tall_size()
        .unwrap_or_else(|e| panic!("failed to enlarge the second dashboard: {e}"));
    tui.wait_for_screen_where(
        "the Bench table lists the recorded results",
        |screen| {
            bench_rows_total(screen) == Some(recorded)
                && RECORDED_BENCH_CELLS
                    .iter()
                    .all(|cell| screen.contains(cell))
        },
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("the second dashboard does not list the recorded results: {e}"));
    let settled = tokio::time::Instant::now() + BENCH_ROWS_SETTLE;
    while tokio::time::Instant::now() < settled {
        let screen = tui.screen_text();
        let total = bench_rows_total(&screen);
        assert!(
            total.is_none_or(|total| total == recorded),
            "the second dashboard lists {total:?} benchmark rows, expected each of the \
             {recorded} recorded once:\n{screen}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let screen = tui.screen_text();
    assert_eq!(
        bench_rows_total(&screen),
        Some(recorded),
        "the Bench table must end listing the recorded results:\n{screen}"
    );
}

#[then("the second dashboard lists each recorded benchmark result once")]
async fn second_lists_each_result_once(world: &mut E2eWorld) {
    assert_second_lists_recorded_rows_once(world, 1).await;
}

/// After the hand-off a second daemon has read the results file from the
/// start and sent every row again.
#[then("the second dashboard still lists each recorded benchmark result once")]
async fn second_still_lists_each_result_once(world: &mut E2eWorld) {
    assert_second_lists_recorded_rows_once(world, 2).await;
}

/// Send the plain quit gesture and nothing else — unlike `quit_dashboard`,
/// this does not wait for (or resolve) the quit-confirm prompt that may open
/// (issue #145), since the point of this step is to observe that prompt.
#[when("the user tries to quit the dashboard")]
async fn try_quit_dashboard(world: &mut E2eWorld) {
    session(world)
        .send("q")
        .unwrap_or_else(|e| panic!("failed to send the quit key: {e}"));
}

/// Deliberately bypasses `quit_and_wait`: that helper's own retry loop
/// answers "y" to any quit-confirm prompt it finds on screen, so it would
/// silently paper over a regression that opened the prompt here. `q` with
/// nothing serving must exit the process outright on the first keystroke; if
/// the prompt opened instead, nothing resolves it and this times out rather
/// than passing.
#[then("the dashboard exits immediately with no quit confirmation")]
async fn dashboard_exits_without_confirmation(world: &mut E2eWorld) {
    session(world)
        .wait_for_exit(default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!(
                "`q` with nothing serving must exit immediately, with no \
                 quit-confirm prompt: {e}"
            )
        });
}

/// Chat counterpart of `try_quit_dashboard`: `/quit` shares the exact same
/// `request_quit` gate as the dashboard's `q` and the launcher's own `q`
/// (issue #145) — `rocm chat` is the same dashboard with the Chat tab focused
/// (`run_chat` calls the same `run_async`) — but had no scenario coverage of
/// its own before this. Sends `/quit` and nothing else: unlike
/// `quit_interactive_chat`, this does not resolve the prompt that may open,
/// since the point of this step is to observe it.
#[when("the user tries to quit chat")]
async fn try_quit_chat(world: &mut E2eWorld) {
    let tui = session(world);
    // Wait for the accepted, empty chat surface before typing so the input is
    // ready to receive focus — mirrors `send_gpu_message`'s own wait.
    tui.wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat surface never became ready: {e}"));
    // `i` focuses the input (a fresh session starts unfocused — slash commands
    // are plain text input, same as a chat message); then the command, then
    // Enter to submit it (`handle_slash_command` routes `/quit` to the shared
    // gate, same as a plain `q` keypress on the dashboard).
    tui.send("i")
        .unwrap_or_else(|e| panic!("failed to focus the chat input: {e}"));
    tui.send("/quit")
        .unwrap_or_else(|e| panic!("failed to type /quit: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit /quit: {e}"));
}

#[then("the dashboard asks whether to quit while a model is still being served")]
async fn quit_confirm_is_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen(QUIT_CONFIRM_MARKER, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("quit-confirm prompt never appeared: {e}"));
}

/// Proves the prompt's remediation line itself (not just that some prompt
/// appeared) names a command that is real: the fixture's own managed-service
/// record always carries `"service_id": "e2e-mock"` (`mock_server.rs`'s
/// `write_service_record_with`), so this checks for the literal, fillable
/// `rocm services stop e2e-mock --yes` — not a `<id>` placeholder or a bare
/// mention of the model name — directly answering AGENTS.md §3's rule that a
/// remediation command must be asserted, not just its wording.
///
/// The command sits on its own screen row (`ui::quit_confirm::quit_confirm_body` pushes it
/// as a separate line from the model-name row above it) rather than trailing
/// the model name on one combined line, so at this PTY's width it is not
/// expected to word-wrap. Whitespace is still
/// collapsed to single spaces before matching — this also merges the row
/// boundary between the model-name line and the command line into one
/// contiguous string — so the match is robust to that line break (and to any
/// wrap that does occur) without depending on exact column positions.
#[then("the quit prompt shows the real stop command for the managed model")]
async fn quit_confirm_shows_real_stop_command(world: &mut E2eWorld) {
    let expected = "rocm services stop e2e-mock --yes";
    session(world)
        .wait_for_screen_where(
            &format!("the quit prompt shows {expected:?}"),
            |screen| {
                screen
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .contains(expected)
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("{e}"));
}

/// ROCMAI-1050's overflow half: growing the popup cannot save every body, so a
/// body that still does not fit has to advertise itself instead of being cut
/// silently — which is the original defect, not a lesser version of it.
///
/// The notice and the key names are asserted together on purpose. A notice
/// that named no keys would leave the user exactly as stuck as the silent cut,
/// and the keys alone would not say there was anything below. Matched on the
/// whitespace-collapsed screen because the row is padded out to the popup's
/// width. It cannot wrap: the footer is an unwrapped `Paragraph` in a one-row
/// constraint, so a row too long for the popup is clipped instead. At this
/// geometry the tail is clipped, but "PgUp/PgDn" sits inside that boundary.
#[then("the quit prompt says there is more to read and names the keys that scroll it")]
async fn quit_confirm_announces_more_to_read(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the quit prompt says \"More to read\" and names PgUp/PgDn",
            |screen| {
                let flat = screen.split_whitespace().collect::<Vec<_>>().join(" ");
                flat.contains("More to read") && flat.contains("PgUp/PgDn")
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("{e}"));
}

/// Issue #145's actual stop action, not just the warning: `s` on the
/// dashboard's quit-confirm prompt is meant to close it and open the Services
/// overlay instead of resolving an Approve/Deny/Cancel verdict
/// (`AppState::quit_confirm_open_services_key`). Sent exactly once — the
/// prompt is already confirmed open by the preceding `Then` step, so there is
/// no startup race to retry through, the same reasoning `open_services_overlay`
/// gives for its own single send.
#[when("the user presses s to manage the serving model")]
async fn quit_confirm_presses_s_to_manage(world: &mut E2eWorld) {
    session(world)
        .send("s")
        .unwrap_or_else(|e| panic!("failed to send the manage-service key: {e}"));
}

/// Proves the hint that makes `s` discoverable is actually on screen before
/// it's pressed, not just that pressing it happens to work
/// (`services_overlay_opens_showing_managed_model` only proves the latter).
/// `quit_confirm_request`'s own `offer_stop_action` doc comment is what gates
/// this to the dashboard's copy of the prompt — the launcher's copy shares
/// the same body text but passes `false` and must never show it (see
/// `rocm_dash_tui::ui::launcher::tests::launcher_renders_the_quit_confirm_prompt_when_open`,
/// the unit-level counterpart for that half).
#[then("the quit prompt offers to open Services for the serving model")]
async fn quit_confirm_offers_services_hint(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Press s to open Services", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("quit prompt never offered the Services hint: {e}"));
}

/// Proves `s` actually did something, not just that it was sent: the
/// quit-confirm prompt's own marker must be gone (it closed, rather than
/// merely sitting underneath whatever rendered), the Services overlay's own
/// title must be on screen (`SERVICES_OVERLAY_TITLE`, drawn only by that
/// overlay), and the overlay's own row must show the fixture's real service
/// id (`e2e-mock` — `draw_services_manager` renders `r.id` as its own
/// column, `services_manager.rs`).
///
/// The id, not the model name: the model name is already on screen from the
/// earlier `the managed model is displayed` step and would still read true
/// from the dimmed Observe background behind a centered modal that doesn't
/// fully cover it (see `close_services_overlay`'s own comment on exactly
/// this), so a model-name match alone wouldn't prove the overlay's own
/// content, only that it rendered on top of something that already had it.
#[then("the services overlay opens showing the managed model")]
async fn services_overlay_opens_showing_managed_model(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_until_gone(QUIT_CONFIRM_MARKER, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the quit prompt never closed after `s`: {e}"));
    tui.wait_for_screen(SERVICES_OVERLAY_TITLE, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("`s` never opened the services overlay: {e}"));
    tui.wait_for_screen("e2e-mock", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the services overlay did not show its own row: {e}"));
}

/// Launcher counterpart of `try_quit_dashboard`: the launcher's own `q`/Esc
/// is a second, independent quit entry point (issue #145) and must not wait
/// for (or resolve) the prompt it may open, since the point of this step is
/// to observe that prompt.
#[when("the user tries to quit the launcher")]
async fn try_quit_launcher(world: &mut E2eWorld) {
    session(world)
        .send("q")
        .unwrap_or_else(|e| panic!("failed to send the quit key: {e}"));
}

/// Launcher counterpart of `quit_confirm_is_displayed`: same marker, same
/// prompt (`ui::launcher::draw`'s own quit_confirm arm renders the identical
/// `ui::quit_confirm::quit_confirm_body`), reached from the launcher's own event loop
/// instead of the dashboard's.
#[then("the launcher asks whether to quit while a model is still being served")]
async fn launcher_quit_confirm_is_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen(QUIT_CONFIRM_MARKER, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("quit-confirm prompt never appeared: {e}"));
}

#[when("the user declines the quit prompt")]
async fn decline_quit_prompt(world: &mut E2eWorld) {
    session(world)
        .send("n")
        .unwrap_or_else(|e| panic!("failed to decline the quit prompt: {e}"));
    // The prompt's own body names the serving model (`quit_confirm_body` in
    // `ui/quit_confirm.rs`), so the very next assertion — "the managed model is
    // displayed" (dash-26) or "the launcher shows the model serving"
    // (dash-27; a different step, same risk) — could pass on the prompt's
    // own text even if `n` did nothing and the prompt never actually closed.
    // Wait for it to actually leave the screen so that assertion proves the
    // decline worked, not just that the model's name is on screen somewhere.
    session(world)
        .wait_until_gone(QUIT_CONFIRM_MARKER, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("quit-confirm prompt never closed after declining: {e}"));
}

/// Whether `services list --json` currently lists the scenario's model as
/// `ready`/`running` — the same statuses `Instance::status.is_serving()`
/// treats as live on the TUI side. Shared by the "still listed as running"
/// and "no longer listed as running" `Then` steps below so the two assert the
/// literal opposite of the same live read rather than each re-deriving it
/// (and risking drifting on what "running" means).
///
/// `--json` (no `--all`) rather than the plain `--all` table: `--all` also
/// keeps stopped/failed records around, so a substring match against it would
/// pass even if the service had actually stopped and merely left its record
/// behind.
fn managed_model_is_listed_as_running(world: &E2eWorld) -> (bool, String) {
    let (stdout, _, _) = crate::run_rocm(world, &["services", "list", "--json"]);
    let model = world
        .model_name
        .as_deref()
        .expect("no model name set")
        .to_lowercase();
    let records: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("services list --json did not parse: {e}\n{stdout}"));
    let found = records.as_array().into_iter().flatten().any(|record| {
        let names_model = [record.get("model_ref"), record.get("canonical_model_id")]
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_str)
            .any(|v| v.to_lowercase().contains(&model));
        let is_running = record
            .get("status")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| matches!(s, "ready" | "running"));
        names_model && is_running
    });
    (found, stdout)
}

/// Proves the prompt's own claim ("it may still be running in the background
/// after you quit") against actual state, not just its wording (AGENTS.md §3) — a
/// plain CLI check against the managed-service registry, run after the TUI
/// process has already exited (or, for the declined-prompt assertion earlier
/// in the same scenario, while it's still open).
#[then("the managed model is still listed as running")]
async fn managed_model_still_listed_as_running(world: &mut E2eWorld) {
    let (found, stdout) = managed_model_is_listed_as_running(world);
    assert!(
        found,
        "model not listed as ready/running — quitting (or declining) must not stop it:\n{stdout}"
    );
}

/// Proves the quit prompt's own remediation line — the real, fillable
/// `rocm services stop <id> --yes` command (`quit_confirm_shows_real_stop_command`
/// pins the string) — actually clears the condition it warns about, not just
/// that the text is right (AGENTS.md §3). Runs the exact command a user would
/// copy from the prompt, as a plain CLI invocation independent of the TUI
/// under test (the fixture's own managed-service record always carries
/// `"service_id": "e2e-mock"` — `mock_server.rs`'s `write_service_record_with`).
#[when("the user runs the quit prompt's stop command")]
async fn run_quit_prompt_stop_command(world: &mut E2eWorld) {
    crate::run_rocm_ok(world, &["services", "stop", "e2e-mock", "--yes"]);
}

/// The negation of `managed_model_still_listed_as_running`: proves the stop
/// command above actually took effect on the registry `rocm services` itself
/// reads, not merely that the CLI invocation exited zero.
#[then("the managed model is no longer listed as running")]
async fn managed_model_no_longer_listed_as_running(world: &mut E2eWorld) {
    let (found, stdout) = managed_model_is_listed_as_running(world);
    assert!(
        !found,
        "model still listed as ready/running after running the prompt's own \
         stop command — the remediation it prints does not actually work:\n{stdout}"
    );
}

/// Proves the stop command signalled the real process, not only the
/// registry record (AGENTS.md §3: "actually clear the condition"). Without
/// this, a `rocm services stop` that merely rewrote the record's status to
/// `stopped` without signalling anything would still leave
/// `managed_model_no_longer_listed_as_running` above green — it only reads
/// the registry, never the process `dash-28`'s own
/// "the managed model's record points at a disposable process" step pointed
/// the record's `supervisor_pid`/`engine_pid` at.
#[then("the disposable process has exited")]
async fn disposable_process_has_exited(world: &mut E2eWorld) {
    let child = world
        .recorded_process
        .as_mut()
        .expect("no disposable process recorded for this scenario");
    let mut exited = false;
    for _ in 0..20 {
        if child.try_wait().ok().flatten().is_some() {
            exited = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        exited,
        "the stop command must actually terminate the process it names, not \
         just rewrite the registry record to stopped"
    );
}

#[when("the user quits interactive chat")]
async fn quit_interactive_chat(world: &mut E2eWorld) {
    quit_tui(world, "interactive chat").await;
}

#[when("the user quits the launcher")]
async fn quit_launcher(world: &mut E2eWorld) {
    quit_tui(world, "the launcher").await;
}

/// Deliver a termination signal to the TUI under test and wait for it to exit,
/// stashing the observed exit code for the `Then` steps. Shared by the
/// SIGTERM/SIGINT `When` steps so the two cannot drift.
///
/// Deliberately not named for the dashboard: the process under test is the
/// launcher in the hub round-trip scenario, and the signal handling being
/// asserted is process-wide, not dashboard-specific.
async fn signal_tui(world: &mut E2eWorld, signal: TermSignal) {
    session(world)
        .deliver_signal_and_wait(signal, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the process under test did not exit after {signal:?}: {e}"));
}

#[when("the user opens the dashboard from the launcher")]
async fn open_dashboard_from_launcher(world: &mut E2eWorld) {
    let tui = session(world);
    // Sync on the launcher front door before sending a key, so `d` is not
    // swallowed before the launcher's synchronous event loop is reading input.
    tui.wait_for_screen("Set up this system", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the launcher front door never appeared: {e}"));
    // `d` escalates straight into the full dashboard (LauncherChoice::OpenDashboard),
    // which builds and then, on quit, drops its own Tokio runtime.
    tui.send("d")
        .unwrap_or_else(|e| panic!("failed to open the dashboard from the launcher: {e}"));
    tui.wait_for_screen("Updates", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the dashboard did not open from the launcher: {e}"));
}

/// The launcher's "Serve a model" row (`LauncherChoice::Serve`, index 1 of
/// `ui::launcher::ROWS`, after "Set up this system"), which routes to
/// `run_focused(Focus::Serve)` — a focused host, not the full dashboard.
///
/// The form's own panel title is also "Serve a model", the same words as the
/// menu row that opens it, so the title cannot tell the two screens apart.
/// `[ Launch ]` can: it is the form's launch button and the front door never
/// draws it.
#[when("the user chooses to serve a model from the launcher")]
async fn open_serve_from_launcher(world: &mut E2eWorld) {
    let tui = session(world);
    // Sync on the front door before sending keys, same rationale as
    // `open_dashboard_from_launcher`.
    tui.wait_for_screen("Set up this system", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the launcher front door never appeared: {e}"));
    // Serve has no single-key shortcut like `d` (`OpenDashboard`'s): it is the
    // 2nd row, one move down from the default (Set up) selection, then `Enter`
    // (`choice_for(sel)`).
    tui.send("j")
        .unwrap_or_else(|e| panic!("failed to select Serve in the launcher: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to open the serve flow from the launcher: {e}"));
    tui.wait_for_screen("[ Launch ]", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the serve form did not open from the launcher: {e}"));
}

/// The focused host is asserted by what only it draws: `ui::draw_focused`'s
/// single footer hint, whose whole point is that this window returns to the
/// launcher menu rather than to a tab shell. The full dashboard draws its tab
/// legend there instead — so a regression that routed this row into the
/// dashboard (or that opened the form over a tab shell) fails here rather than
/// passing on the form alone, which both routes show.
#[then("the serve form is shown in a window that offers the way back to the menu")]
async fn focused_serve_window_displayed(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("Esc  back to menu", default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the serve form did not open as a focused window — if the form is \
                 showing but this footer is not, the launcher's Serve row stopped \
                 routing to `run_focused`: {e}"
            )
        });
    let screen = tui.screen_text();
    assert!(
        screen.contains("[ Launch ]"),
        "the focused window is not showing the serve form:\n{screen}"
    );
    // "Updates" is the marker `open_dashboard_from_launcher` waits for to prove
    // the FULL dashboard opened, so its absence is what distinguishes the two
    // routes from the same menu.
    assert!(
        !screen.contains("Updates"),
        "the Serve row opened the full dashboard instead of a focused window:\n{screen}"
    );
}

#[when("the user quits back to the launcher")]
async fn quit_back_to_launcher(world: &mut E2eWorld) {
    let tui = session(world);
    // `q` quits the dashboard; the hub loop drops the session runtime and
    // redraws the launcher front door — the exact "back at the menu after a
    // session" state where a per-session signal watcher would have gone deaf.
    tui.send("q")
        .unwrap_or_else(|e| panic!("failed to quit the dashboard: {e}"));
    // A launcher-hosted session (dash-30) must exit on this one `q` with no
    // confirm prompt of its own, even while a model is serving — only the
    // launcher's own gate should ever show it. If `AppState::launcher_hosted`
    // failed to suppress the dashboard's own gate, this session would open
    // its own quit-confirm prompt instead of exiting, and the launcher front
    // door below would never come back — the panic message names that
    // specific failure mode so a timeout here reads as "the double-prompt
    // regression" rather than an unexplained hang.
    tui.wait_for_screen("Set up this system", default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the launcher front door did not return after the session — \
                 if a quit-confirm prompt is still showing instead, \
                 `AppState::launcher_hosted` failed to suppress this \
                 session's own gate (issue #145's double-prompt fix): {e}"
            )
        });
}

#[when("the user opens chat from the launcher")]
async fn open_chat_from_launcher(world: &mut E2eWorld) {
    let tui = session(world);
    // Sync on the launcher front door before sending keys, same rationale as
    // `open_dashboard_from_launcher`.
    tui.wait_for_screen("Set up this system", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the launcher front door never appeared: {e}"));
    // Chat has no single-key shortcut like `d` (`OpenDashboard`'s) — it's the
    // 4th row (`LauncherChoice::Chat`, after Set up/Serve/Diagnose), reached
    // by moving down three times from the default (Set up) selection, then
    // `Enter` (`choice_for(sel)`).
    tui.send("jjj")
        .unwrap_or_else(|e| panic!("failed to select Chat in the launcher: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to open chat from the launcher: {e}"));
    // Unlike every other chat-opening step in this file, this one can't pass
    // `--chat-mock`: the bare launcher's own top-level dispatch hardcodes
    // `run_launcher(false)` (`main.rs`), so there is no flag to carry it
    // through to the `Chat` escalation. The fixture's mock HTTP endpoint
    // (`a running managed model is available locally`) is still real enough
    // for chat's own auto-detection to find, so it always offers the
    // one-time "use this endpoint?" consent prompt (`ChatConsent::Pending`)
    // first — accept it before the empty chat surface appears.
    tui.wait_for_screen("Chat — use this endpoint?", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat's endpoint-consent prompt never appeared: {e}"));
    tui.send("y")
        .unwrap_or_else(|e| panic!("failed to accept the detected chat endpoint: {e}"));
    tui.wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("chat did not open from the launcher: {e}"));
}

#[when("the user quits chat back to the launcher")]
async fn quit_chat_back_to_launcher(world: &mut E2eWorld) {
    let tui = session(world);
    // Same `/quit` route `try_quit_chat` uses (`handle_slash_command` routes
    // it to the shared `request_quit` gate), but unlike that step this one
    // resolves straight through: a launcher-hosted chat session
    // (`run_chat`'s own `launcher_hosted`) must exit this inner loop
    // unconditionally rather than open a quit-confirm prompt of its own —
    // see `request_quit`'s doc comment.
    //
    // No `i` here, unlike `try_quit_chat`: that step's own comment notes "a
    // fresh session starts unfocused", but `accept_chat_consent` (`app/chat_state.rs`)
    // sets `chat_focused = true` as part of accepting the endpoint prompt this
    // step's caller (`open_chat_from_launcher`) already sent `y` to, so the
    // input here is already focused. Sending `i` first — as a first attempt
    // at this step did — typed a literal leading `i` into the box instead of
    // focusing it, submitting "i/quit" as a chat message rather than running
    // the slash command at all.
    tui.send("/quit")
        .unwrap_or_else(|e| panic!("failed to type /quit: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit /quit: {e}"));
    // Same failure-mode framing as `quit_back_to_launcher`: if `run_chat`
    // failed to propagate `launcher_hosted` into `AppState`, this session
    // would open its own quit-confirm prompt instead of exiting, and the
    // launcher front door below would never come back.
    tui.wait_for_screen("Set up this system", default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the launcher front door did not return after the chat session — \
                 if a quit-confirm prompt is still showing instead, `run_chat` \
                 failed to propagate `launcher_hosted` into this session's \
                 `AppState` (issue #145's double-prompt fix): {e}"
            )
        });
}

#[when("the launcher receives a SIGTERM")]
async fn launcher_receives_sigterm(world: &mut E2eWorld) {
    signal_tui(world, TermSignal::Term).await;
}

#[when("the dashboard receives a SIGTERM")]
async fn dashboard_receives_sigterm(world: &mut E2eWorld) {
    signal_tui(world, TermSignal::Term).await;
}

#[when("the dashboard receives a SIGINT")]
async fn dashboard_receives_sigint(world: &mut E2eWorld) {
    signal_tui(world, TermSignal::Int).await;
}

/// Type a literal Ctrl-C at the running TUI and wait for it to exit. Shared by
/// the dashboard and launcher wordings, which press the same key at the two
/// separate key loops the process runs.
async fn press_ctrl_c(world: &mut E2eWorld, subject: &str) {
    session(world)
        .press_ctrl_c_and_wait(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("{subject} did not exit after Ctrl-C: {e}"));
}

#[when("the user presses Ctrl-C in the dashboard")]
async fn dashboard_ctrl_c(world: &mut E2eWorld) {
    press_ctrl_c(world, "the dashboard").await;
}

#[when("the user presses Ctrl-C in the launcher")]
async fn launcher_ctrl_c(world: &mut E2eWorld) {
    press_ctrl_c(world, "the launcher").await;
}

// ── Then ───────────────────────────────────────────────────────────

#[then("the dashboard is refused before taking over the terminal")]
async fn dashboard_refused_before_takeover(world: &mut E2eWorld) {
    // Fail-fast contract: the child must exit non-zero *promptly*. Under a PTY the
    // pre-fix binary takes over the terminal and hangs, so `wait_for_refusal`
    // times out there — the timeout IS the regression, not a flake.
    let tui = session(world);
    tui.wait_for_refusal(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    // And it never entered the alt-screen: the refusal happened before the
    // dashboard could take over the terminal.
    assert!(
        !tui.in_alternate_screen(),
        "dash entered the alt-screen before refusing a missing replay file:\n{}",
        tui.screen_text(),
    );
}

#[then("the user is told the replay file was not found")]
async fn told_replay_file_not_found(world: &mut E2eWorld) {
    // Read the screen from the PTY session itself rather than stashing it in
    // `world.cli_output`, which carries piped stdout for the non-PTY steps.
    // Draining first lets the reader thread commit the final buffered frame, so
    // this does not race the PTY being drained after the child exits.
    let screen = session(world).drain_final_screen().await;
    assert!(
        screen.to_lowercase().contains("replay file not found"),
        "expected a clear 'replay file not found' error on screen, got:\n{screen}"
    );
}

#[then("the dashboard home view is displayed")]
async fn home_view_displayed(world: &mut E2eWorld) {
    // The Home tab's summary cards (Running / Health / Updates) are drawn at any
    // size; the wider "GPU UTILIZATION" hero is not, so assert on the cards.
    wait_for_all_markers(
        session(world),
        "the home summary cards",
        &["Running", "Health", "Updates"],
    )
    .await;
}

#[then("the hero reports no GPU telemetry available")]
async fn hero_reports_no_gpu_telemetry(world: &mut E2eWorld) {
    let tui = session(world);
    // The VRAM/TEMP/POWER/T/S rows sit low in the hero, and a short pty
    // squeezes the hero until `hero_rows` drops its bottom rows; enlarge first.
    tui.use_wide_size()
        .unwrap_or_else(|e| panic!("failed to enlarge the dashboard: {e}"));

    // Runs after the resize: the header line carries the socket path and is
    // cut off before "rocm daemon" at the default 80-column pty.
    // A client that never reached the daemon also reads "Unknown GPU" with
    // "—" values (`Disconnected` ends the pending placeholder), so first
    // require the connected header, which proves a snapshot channel exists.
    // Match "rocm daemon" rather than "connected", which "disconnected"
    // contains.
    tui.wait_for_screen_where(
        "the connected header",
        |screen| screen.contains("· rocm daemon"),
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("the dashboard never connected to its daemon: {e}"));

    // `use_wide_size` only resizes the pty; the TUI redraws asynchronously
    // once it processes the resulting SIGWINCH. Wait for that redraw by
    // polling for the hero's wide-layout content, not just "Unknown GPU"
    // (already visible pre-resize from the title bar alone).
    // The VRAM, TEMP and POWER rows are drawn one under the other, so VRAM on
    // screen does not mean TEMP and POWER are. Wait until all three carry their
    // placeholder in the same frame; a fake reading in one of them leaves it
    // lacking, and the failure names the row.
    wait_for_frame(tui, "the hero's wide VRAM/TEMP/POWER layout", |screen| {
        let mut lacking = Vec::new();
        if !screen.contains("Unknown GPU") {
            lacking.push("\"Unknown GPU\"".to_string());
        }
        for label in ["VRAM", "TEMP", "POWER"] {
            let Some(row) = screen.lines().find(|line| line.contains(label)) else {
                lacking.push(format!("a {label} row"));
                continue;
            };
            // Check the text *after* the label, not the whole row: the
            // utilization gauge on the same row draws its own "—" placeholder,
            // which would make this pass even if this mini-spark's value were a
            // fake reading instead of the placeholder.
            if !row
                .split_once(label)
                .is_some_and(|(_, rest)| rest.contains('—'))
            {
                lacking.push(format!("the \"—\" placeholder after {label}"));
            }
        }
        lacking
    })
    .await;
}

#[then("the hero reports no generation throughput")]
async fn hero_reports_no_generation_throughput(world: &mut E2eWorld) {
    let tui = session(world);
    // Self-contained rather than relying on a preceding step: cucumber matches
    // step text globally, so this has to hold wherever it is written. The T/S
    // row sits low in the hero and a short pty drops it, so enlarge and wait
    // for the redraw before reading the screen.
    tui.use_wide_size()
        .unwrap_or_else(|e| panic!("failed to enlarge the dashboard: {e}"));
    tui.wait_for_screen_where(
        "the hero's T/S row",
        |screen| screen.contains("T/S"),
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("the hero's T/S row did not render: {e}"));

    let screen = tui.screen_text();
    let row = screen
        .lines()
        .find(|line| line.contains("T/S"))
        .unwrap_or_else(|| panic!("no T/S row on screen:\n{screen}"));
    let value = row
        .split_once("T/S")
        .and_then(|(_, rest)| rest.split('│').next())
        .map_or_else(|| panic!("no text after T/S on row:\n{row}"), str::trim);
    assert_eq!(
        value, "—",
        "T/S should show the \"—\" placeholder when nothing is served:\n{row}"
    );
}

#[then("the dashboard reports live GPU telemetry")]
async fn gpu_telemetry_displayed(world: &mut E2eWorld) {
    let tui = session(world);
    tui.use_wide_size()
        .unwrap_or_else(|e| panic!("failed to enlarge the dashboard: {e}"));

    tui.wait_for_screen_where(
        "a nonzero GPU count with a known model",
        |screen| {
            let nonzero_gpu_count = screen
                .lines()
                .any(|line| line.contains("GPUs · ") && !line.contains("GPUs · 0"));
            nonzero_gpu_count && !screen.contains("Unknown GPU")
        },
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("GPU telemetry did not appear: {e}"));
}

#[when("the user selects the ROCm diagnose action")]
async fn select_rocm_diagnose_action(world: &mut E2eWorld) {
    // The ROCm actions list opens on "Set up / Install ROCm"; "Diagnose & fix"
    // is two rows down, after "Check for updates".
    session(world)
        .send("jj")
        .unwrap_or_else(|e| panic!("failed to move to the diagnose action: {e}"));
}

#[then("the diagnose action says it runs rocm examine")]
async fn diagnose_action_runs_examine(world: &mut E2eWorld) {
    // The detail pane draws top to bottom and the 80x24 session clips it at the
    // `Runs:` line, so that line is the last one drawn: once it is on screen,
    // everything the `rocm doctor` check below could find in the pane is too.
    let screen = wait_for_all_markers(
        session(world),
        "the diagnose action",
        &["Diagnose & fix", "Runs: rocm examine"],
    )
    .await;
    assert!(
        !screen.contains("rocm doctor"),
        "the `Runs:` line must belong to the diagnose action and name a real \
         subcommand, not `rocm doctor`:\n{screen}"
    );
}

#[then("ROCm setup actions are displayed")]
async fn rocm_actions_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Set up / Install ROCm", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the ROCm setup actions did not appear: {e}"));
}

#[then("the assistant's GPU status response is displayed")]
async fn gpu_response_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("GPU-2 is running hot", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the assistant's response did not appear: {e}"));
}

#[then("a tool approval prompt is displayed")]
async fn approval_prompt_displayed(world: &mut E2eWorld) {
    wait_for_all_markers(
        session(world),
        "the approval prompt",
        &[
            "Review: Install TheRock ROCm SDK?",
            "Approve (y)",
            "Deny (n)",
        ],
    )
    .await;
}

#[then("the tool call is shown as declined")]
async fn tool_call_shown_declined(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_until_gone("Review: Install TheRock ROCm SDK?", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the approval prompt is still open after Enter: {e}"));
    tui.wait_for_screen("Action declined.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the declined-tool-call message did not appear: {e}"));
}

#[then("the model is told the tool call was refused")]
async fn model_told_tool_call_refused(world: &mut E2eWorld) {
    // The client reports a tool's outcome back to the model in a `tool`
    // message on its next request. That message is the CLI's own account of
    // what it did with the call, so it is asserted here, not the canned reply.
    let body = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .wait_for_chat_request_where(default_timeout(), |body| {
            body.get("messages")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|messages| {
                    messages
                        .iter()
                        .any(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("tool"))
                })
        })
        .await
        .unwrap_or_else(|e| panic!("the model was never sent the tool call's outcome: {e}"));
    let outcome = body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("tool"))
        .map(|m| chat_message_text(m.get("content").unwrap_or(&serde_json::Value::Null)))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        outcome.contains("nested `arguments`") && !outcome.contains("surfaced_for_approval"),
        "the tool call should have been refused for its nested arguments, \
         not surfaced for approval; the model was told:\n{outcome}"
    );
}

#[then("no tool approval prompt is displayed")]
async fn no_approval_prompt_displayed(world: &mut E2eWorld) {
    // The model's reply to the refusal is the last thing this turn renders, so
    // once it is on screen any approval prompt the call raised would be too.
    // The dialog's title prefix and approve button are the strings the dash
    // draws in `rocm_dash_tui::ui::approval` (`draw_approval_inner`,
    // `buttons_line`); its test
    // `an_approval_dialog_shows_its_review_title_and_approve_button` pins them
    // there, so a rename fails that test instead of passing this check.
    let tui = session(world);
    tui.wait_for_screen("mock response for testing", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the model's reply to the refusal did not appear: {e}"));
    let screen = tui.screen_text();
    assert!(
        !screen.contains("Approve (y)") && !screen.contains("Review: "),
        "an approval prompt was shown for a refused tool call:\n{screen}"
    );
}

#[then("the managed model's response is displayed")]
async fn managed_model_response_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("mock response for testing", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the managed model's response did not appear: {e}"));
}

/// The transcript panel's title prefix, copied from `TITLE_PREFIX` and the
/// separator in `transcript_title` in
/// `crates/rocm-dash-tui/src/ui/tabs/chat.rs` because this crate does not
/// depend on the TUI. Change them together. The separator is an em dash (U+2014)
/// with a space either side, as the panel renders it.
const CHAT_TITLE_NAMING: &str = "Chat — ";

#[then("the chat names the model that is answering")]
async fn chat_names_the_answering_model(world: &mut E2eWorld) {
    let model = world
        .model_name
        .clone()
        .expect("the scenario's Given must record which model is served");
    let tui = session(world);
    // The pre-accept consent gate already prints the bare model id (it echoes
    // `{base_url}  (model: {model})`), so waiting on the id alone would be
    // satisfied by a frame drawn *before* the title this scenario is about —
    // exactly the failure `wait_for_screen`'s own doc comment warns of, since
    // `accept_local_endpoint` returns without waiting for the gate to go.
    // So wait the gate out first, then assert on the rendered title, whose
    // `"Chat — <model>"` shape the gate never produces (its own title is
    // `"Chat — use this endpoint?"`).
    tui.wait_until_gone("Your request only leaves this machine", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the consent gate is still up after accepting it: {e}"));
    let title = format!("{CHAT_TITLE_NAMING}{model}");
    tui.wait_for_screen(&title, default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!("the chat never named the model it is connected to ({title:?}): {e}")
        });
}

#[then("the chat names the newly connected model")]
async fn chat_names_the_newly_connected_model(world: &mut E2eWorld) {
    let model = world
        .model_name
        .clone()
        .expect("the scenario's Given must record the newly detected model");
    let tui = session(world);
    // No gate to wait out here (chat was already accepted before the
    // mid-session `/detect accept`), so the rendered title is the only place
    // this model id appears — unlike `chat_names_the_answering_model`'s first
    // accept, which also has the pre-accept gate's bare echo to get past.
    let title = format!("{CHAT_TITLE_NAMING}{model}");
    tui.wait_for_screen(&title, default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!("the chat never renamed itself to the newly connected model ({title:?}): {e}")
        });
}

/// Copied from `crate::llm::DEFAULT_CHAT_MODEL` in
/// `crates/rocm-dash-tui/src/llm.rs` because this crate does not depend on the
/// TUI. Change them together.
const UNRESOLVED_MODEL_PLACEHOLDER: &str = "local-model";

/// Copied from `UNRESOLVED_MODEL_SUFFIX` in
/// `crates/rocm-dash-tui/src/ui/tabs/chat.rs`. Change them together.
const UNRESOLVED_MODEL_SUFFIX: &str = " (endpoint reported no model)";

/// Copied from `UNRESOLVED_MODEL_SHORT` in
/// `crates/rocm-dash-tui/src/ui/tabs/chat.rs`. Change them together.
const UNRESOLVED_MODEL_SHORT: &str = "(model unknown)";

#[then("the chat captions the connection as a model the endpoint never named")]
async fn chat_captions_unresolved_model(world: &mut E2eWorld) {
    let tui = session(world);
    // Same hazard as `chat_names_the_answering_model`: the pre-accept gate
    // echoes the endpoint's own bare config first, so wait it out before
    // reading the rendered title.
    tui.wait_until_gone("Your request only leaves this machine", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the consent gate is still up after accepting it: {e}"));
    let title =
        format!("{CHAT_TITLE_NAMING}{UNRESOLVED_MODEL_PLACEHOLDER}{UNRESOLVED_MODEL_SUFFIX}");
    tui.wait_for_screen(&title, default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!("the chat never captioned the connection as unresolved ({title:?}): {e}")
        });
}

#[when("the user shrinks the terminal until the chat title narrows")]
async fn shrink_until_chat_title_narrows(world: &mut E2eWorld) {
    // Only resizes; the `Then` step after this gates on a post-resize frame,
    // for the reason `shrink_until_detail_overflows` spells out.
    session(world)
        .use_narrow_chat_size()
        .unwrap_or_else(|e| panic!("failed to narrow the chat panel: {e}"));
}

#[then("the chat's caption narrows but still never names a model")]
async fn chat_narrows_caption_to_unresolved_stand_in(world: &mut E2eWorld) {
    let tui = session(world);
    // The exact stand-in string is itself the proof the placeholder id was
    // dropped: `transcript_title` draws this title as one literal
    // replacement for the full caption, never alongside it, so a frame
    // containing this exact string cannot also carry the stranded
    // placeholder id — a separate "frame excludes the placeholder" assertion
    // on top of this wait could never fail.
    let title = format!("{CHAT_TITLE_NAMING}{UNRESOLVED_MODEL_SHORT}");
    tui.wait_for_screen(&title, default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the chat never narrowed the caption to the unresolved stand-in ({title:?}): {e}"
            )
        });
}

#[then("the chat names a shortened form of the model, not its full name")]
async fn chat_names_a_shortened_model(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_until_gone("Your request only leaves this machine", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the consent gate is still up after accepting it: {e}"));
    // Comfortably inside the cut `transcript_title`'s ellipsis branch keeps —
    // see `OVERLONG_MODEL_NAME`'s own doc comment — so this does not depend on
    // the exact column the cut lands on, only that it lands past this prefix.
    let prefix = format!("{CHAT_TITLE_NAMING}{}", &OVERLONG_MODEL_NAME[..30]);
    let frame = wait_for_frame(tui, "a shortened model title", move |screen| {
        if screen.contains(&prefix) {
            Vec::new()
        } else {
            vec![format!("{prefix:?}")]
        }
    })
    .await;
    assert!(
        !frame.contains(OVERLONG_MODEL_NAME),
        "the full model name must not reach the screen once the title shortens it: {frame:?}"
    );
}

/// The sentence the Chat tab shows in place of a provider's context-overflow
/// body, copied from `context_overflow_message` in
/// `crates/rocm-dash-core/src/chat_error.rs` because `e2e-cucumber` does not
/// depend on `rocm-dash-core`. Change them together. Squashed before matching: it wraps
/// across transcript rows, possibly at a space (see [`squash`]).
///
/// `chat_steps.rs` reads the same three for the one-shot CLI (chat-39). One
/// copy, deliberately: the whole point of the shared rewrite is that both front
/// ends say the identical thing, so two scenarios asserting two copies of the
/// sentence could pass while the front ends disagreed.
pub(crate) const CONTEXT_OVERFLOW_SENTENCE: &str =
    "This request is larger than the model's context window";
pub(crate) const CONTEXT_OVERFLOW_CAUSES: &str =
    "The assistant's built-in instructions and any long ROCm check result both count toward it.";
pub(crate) const CONTEXT_OVERFLOW_REMEDY: &str = "use a model served with a larger context";

/// The refusal body's own wire detail, which either front end would leak if it
/// showed the engine's body instead of the rewrite, so both assert against it.
/// Deliberately not `400`, which a port or a byte count elsewhere on screen
/// could supply.
pub(crate) const REFUSAL_BODY_WIRE_DETAIL: [&str; 3] =
    ["exceed_context_size_error", "n_prompt_tokens", "n_ctx"];

/// The chat backend's own transport wrapper, which only the Chat tab's error
/// text can carry: the TUI reaches the provider through `rig`, whose failure
/// reads `CompletionError: HttpError: …`, while the CLI's funnel has no such
/// layer and refuses as `local provider returned …`. Kept apart from
/// [`REFUSAL_BODY_WIRE_DETAIL`] rather than folded in, because a marker
/// asserted absent from text that could never contain it is a check that
/// cannot fail.
pub(crate) const TUI_TRANSPORT_WIRE_DETAIL: &str = "HttpError";

#[then(
    "the user is told the request is larger than the model's context window and what counts toward it"
)]
async fn assert_context_overflow_explained(world: &mut E2eWorld) {
    assert_eq!(
        OVERFLOW_COUNTS_AS_SHOWN.replace(',', ""),
        format!("({OVERFLOW_PROMPT_TOKENS} of {OVERFLOW_CONTEXT_TOKENS} tokens)"),
        "the counts asserted on screen must be the ones the mock refuses with"
    );
    let markers = [
        squash(CONTEXT_OVERFLOW_SENTENCE),
        squash(OVERFLOW_COUNTS_AS_SHOWN),
        squash(CONTEXT_OVERFLOW_CAUSES),
        squash(CONTEXT_OVERFLOW_REMEDY),
    ];
    let tui = session(world);
    wait_for_frame(tui, "the context-overflow explanation", move |screen| {
        let squashed = squash_frame(screen);
        markers
            .iter()
            .filter(|marker| !squashed.contains(marker.as_str()))
            .map(|marker| format!("{marker:?}"))
            .collect()
    })
    .await;
}

/// Stop the server backing the chat endpoint.
///
/// Dropping the handle shuts the server down (`ServerHandle`'s `Drop`). The
/// scenarios that use this give the chat an endpoint no managed-service record
/// names (`a local model server started outside the CLI`, which says why a
/// planted record would not do): a dashboard that noticed only because the
/// registry changed would pass them while the reported defect — an endpoint the
/// registry cannot see going quiet — stayed broken.
#[when("the served model stops")]
async fn served_model_stops(world: &mut E2eWorld) {
    drop(world.mock.take().expect("scenario has no mock server"));
}

#[when("the user leaves the Chat view and returns to it")]
async fn leave_and_return_to_chat(world: &mut E2eWorld) {
    let tui = session(world);
    // Accepting the endpoint focused the input, so a tab digit would be typed
    // into the message rather than switching tabs. Esc leaves insert mode, but
    // it is NOT safe to resend: a second Esc on an unfocused tab opens the Esc
    // menu. Plain `send` plus a wait, as `open_instance_detail` does for the
    // same reason. An idle hint is the marker rather than the panel title,
    // which reads "Message" focused or not.
    //
    // EITHER idle hint, because which one is drawn depends on the liveness
    // verdict (`draw_input` in `crates/rocm-dash-tui/src/ui/tabs/chat.rs`) and
    // the verdict is not settled here. Accepting the endpoint itself asks —
    // `accept_chat_consent` does whenever no managed instance holds the chat
    // port, and none does for the endpoint these scenarios configure through
    // `chat_url` — and the stop just before this step can land ahead of that
    // answer, so the input may already read stopped; waiting on the healthy
    // hint alone would race it. Both hints mean the same thing about the input,
    // which is all this wait is for: unfocused, and still empty.
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to leave the chat input: {e}"));
    tui.wait_for_screen_where(
        "the chat input shows an idle hint",
        |screen| screen.contains("press i to type") || screen.contains("model stopped — /detect"),
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("chat input did not leave insert mode: {e}"));
    tui.send_until("3", "● Serving", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("failed to leave the Chat tab: {e}"));
    // The return half is exactly the existing step; call it rather than keep a
    // second copy of "send 5, wait for ● Chat" here to drift from it.
    open_chat_view(world).await;
}

/// Wait until the liveness verdict has actually reached the screen.
///
/// The question is asked on arrival and answered off the reducer, so the tab
/// round-trip returning — which only waits for the `● Chat` marker — does not
/// mean the endpoint has been found silent yet. Everything that acts on the
/// verdict waits here first: asserting it, and sending a message that has to
/// be refused. Without the wait the keystrokes can land while the answer is
/// still in flight, the send dispatches for real, and the scenario fails on a
/// timeout that says nothing about the behaviour under test.
async fn await_stopped_model_notice(world: &mut E2eWorld) {
    let markers = [squash("Message (model stopped)")];
    let tui = session(world);
    wait_for_frame(tui, "the stopped-model notice", move |screen| {
        let squashed = squash_frame(screen);
        markers
            .iter()
            .filter(|marker| !squashed.contains(marker.as_str()))
            .map(|marker| format!("{marker:?}"))
            .collect()
    })
    .await;
}

/// The input row titles itself for the stopped endpoint and the hint names the
/// way back, so the user learns the model is gone on arrival rather than from a
/// failed message.
#[then("the Chat view reports that the model is no longer served")]
async fn assert_chat_reports_model_stopped(world: &mut E2eWorld) {
    await_stopped_model_notice(world).await;
}

/// Type and submit a message after the round trip away from the tab.
///
/// Differs from `send_managed_model_message` twice over. It does not wait for
/// "No messages yet.", which is gone by now — finding the endpoint silent also
/// starts a search for a live one, and that search reports itself into the
/// transcript. And it does press `i`, because leaving the tab required leaving
/// insert mode first, so the input is no longer focused.
#[when("the user sends a message to the stopped model")]
async fn send_message_to_stopped_model(world: &mut E2eWorld) {
    // The verdict is answered asynchronously; sending before it lands would
    // dispatch the message for real.
    await_stopped_model_notice(world).await;
    let tui = session(world);
    // A single `i`, not `send_until`: once the endpoint is known down the panel
    // title is "Message (model stopped)" whether or not the input has focus, so
    // there is no focus marker to wait on. One press is still deterministic —
    // the step before this left insert mode, so `i` is read as the focus
    // gesture, and keys on one stream are handled in order.
    tui.send("i")
        .unwrap_or_else(|e| panic!("failed to focus the chat input: {e}"));
    tui.send(MANAGED_MODEL_PROMPT)
        .unwrap_or_else(|e| panic!("failed to type the chat message: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit the chat message: {e}"));
}

/// The same send through `/chat <prompt>`, which is a separate dispatch site:
/// the slash branch returns `Handled` before `submit_chat` reaches its refusal,
/// so this route had to carry the guard itself. Identical to the step above
/// except for the leading `/chat `, so the two differ only in the thing under
/// test.
#[when("the user sends a message to the stopped model with the /chat command")]
async fn send_slash_chat_to_stopped_model(world: &mut E2eWorld) {
    await_stopped_model_notice(world).await;
    let tui = session(world);
    tui.send("i")
        .unwrap_or_else(|e| panic!("failed to focus the chat input: {e}"));
    tui.send(&format!("/chat {MANAGED_MODEL_PROMPT}"))
        .unwrap_or_else(|e| panic!("failed to type the /chat command: {e}"));
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to submit the /chat command: {e}"));
}

/// The refusal replaces the raw transport error the send used to produce, so
/// both halves matter: the plain-language explanation, and the command that
/// picks up another engine.
///
/// Matched as **one contiguous span** of `ENDPOINT_DOWN_MSG`
/// (`crates/rocm-dash-tui/src/app/chat_state.rs`) rather than as two
/// independent markers, so the explanation and the command are pinned to the
/// same string rather than to any two places on screen that happen to carry
/// them. `squash_frame` removes all whitespace, so the TUI's wrapping of this
/// sentence across rows does not break the span.
///
/// The hazard this guards against is real but is *not* currently live, and the
/// difference is worth recording so nobody re-derives it wrongly. `draw_input`
/// (`ui/tabs/chat.rs`) has its own idle hint, "model stopped — /detect to
/// reconnect", which would satisfy a bare `"/detect"` marker on its own. It is
/// drawn only in the unfocused-and-empty branch, and both scenarios using this
/// step send a message first, which leaves the input focused — so the hint is
/// off screen here and the old two-marker form did still fail when `/detect`
/// was renamed in `ENDPOINT_DOWN_MSG` alone (checked by running exactly that
/// mutation against both forms). The contiguous span keeps it that way if the
/// step is ever reused from an unfocused state.
///
/// Keep this in step with `ENDPOINT_DOWN_MSG`; this crate cannot depend on
/// `rocm-dash-tui`, so the text is copied, as elsewhere in this file.
#[then("the user is told the model is no longer served and how to reconnect")]
async fn assert_stopped_model_refusal(world: &mut E2eWorld) {
    let markers = [squash(
        "no longer being served — start it again and this tab will pick it up, \
         or use `/detect`",
    )];
    let tui = session(world);
    wait_for_frame(tui, "the stopped-endpoint refusal", move |screen| {
        let squashed = squash_frame(screen);
        markers
            .iter()
            .filter(|marker| !squashed.contains(marker.as_str()))
            .map(|marker| format!("{marker:?}"))
            .collect()
    })
    .await;
}

#[then("none of the provider's wire detail is shown")]
async fn assert_no_provider_wire_detail(world: &mut E2eWorld) {
    // Waits for the tail of the same explanation rather than reading the
    // screen directly: a negative assertion is only as strong as the frame is
    // complete, and the frame this returns is one the whole sentence -- which
    // is where the wire detail used to sit -- was drawn into. See
    // `wait_for_frame`. The wait itself is already satisfied by the step above.
    let tui = session(world);
    let frame = wait_for_frame(
        tui,
        "a complete frame carrying the context-overflow explanation",
        |screen| {
            let marker = squash(CONTEXT_OVERFLOW_REMEDY);
            if squash_frame(screen).contains(&marker) {
                Vec::new()
            } else {
                vec![format!("{marker:?}")]
            }
        },
    )
    .await;
    // Squashed, so a token the panel wrapped across two rows is still caught:
    // read raw, `n_prompt_tokens` broken over a border would pass this.
    let squashed = squash_frame(&frame);
    // The transport wrapper only this front end's error carries is asserted
    // here and nowhere else, for the reason its own comment gives.
    for noise in REFUSAL_BODY_WIRE_DETAIL
        .iter()
        .copied()
        .chain([TUI_TRANSPORT_WIRE_DETAIL])
    {
        assert!(
            !squashed.contains(&squash(noise)),
            "`{noise}` leaked into the transcript:\n{frame}"
        );
    }
}

#[then("the mock received the typed prompt")]
async fn managed_chat_request_carried_prompt(world: &mut E2eWorld) {
    // The canned reply above is fixed regardless of what was sent, so it alone
    // can't prove the TUI actually submitted `MANAGED_MODEL_PROMPT` (a stray
    // keystroke corrupting the prompt would still show that reply). Assert on
    // the request the mock actually received instead. `wait_for_chat_request`
    // polls rather than reading a single snapshot: the response already
    // rendering on screen only proves the reply arrived, not that the mock's
    // handler finished recording the request into shared state first.
    let body = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .wait_for_chat_request(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the mock never received a chat request: {e}"));
    let messages = body
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("chat request had no messages array:\n{body}"));
    let last_user_content = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("user"))
        .and_then(|m| m.get("content"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("no user message found in chat request:\n{body}"));
    assert_eq!(
        last_user_content, MANAGED_MODEL_PROMPT,
        "mock did not receive the exact typed prompt; full request:\n{body}"
    );
}

/// The recorded chat request's message contents, in order.
///
/// The grounding steps look across every role rather than only `system`: what
/// matters is that the model was told, not which envelope carried it (the
/// built-in local provider folds system text into the user turn).
///
/// Waits for the request carrying `MANAGED_MODEL_PROMPT` specifically. Accepting
/// any chat request instead picks up the local-endpoint detection probe, which
/// is sent before the user types and carries no system prompt at all — the
/// grounding then looks absent when it was simply asserted against the wrong
/// request. Unlike `chat-03`, these steps have no screen wait ahead of them to
/// order the two.
async fn recorded_chat_messages(world: &mut E2eWorld) -> Vec<String> {
    let body = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .wait_for_chat_request_where(default_timeout(), |body| {
            body.get("messages")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|messages| {
                    messages.iter().any(|m| {
                        m.get("role").and_then(serde_json::Value::as_str) == Some("user")
                            && chat_message_text(
                                m.get("content").unwrap_or(&serde_json::Value::Null),
                            )
                            .contains(MANAGED_MODEL_PROMPT)
                    })
                })
        })
        .await
        .unwrap_or_else(|e| panic!("the mock never received the user's chat turn: {e}"));
    body.get("messages")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("chat request had no messages array:\n{body}"))
        .iter()
        .filter_map(|m| m.get("content"))
        .map(chat_message_text)
        .collect()
}

/// The single line of the sent prompt that opens with `label`, or a failure
/// naming what was actually sent. Asserting on the request — never on the
/// canned reply — is the point: the mock answers identically whatever it is
/// told, so only the request can show the assistant was grounded.
fn sent_fact_line(messages: &[String], label: &str) -> String {
    messages
        .iter()
        .flat_map(|m| m.lines())
        .map(str::trim)
        .find(|line| line.starts_with(label))
        .unwrap_or_else(|| {
            panic!(
                "the assistant was never told `{label}`; the request carried:\n{}",
                messages.join("\n---\n")
            )
        })
        .to_owned()
}

#[then("the assistant is told which operating system this machine runs")]
async fn assistant_told_the_operating_system(world: &mut E2eWorld) {
    let messages = recorded_chat_messages(world).await;
    let line = sent_fact_line(&messages, "- Operating system:");
    let host = e2e_cucumber::capability::host_capability();
    let expected = if host.os_family.eq_ignore_ascii_case("windows") {
        "Windows"
    } else {
        "Linux"
    };
    assert!(
        line.contains(expected),
        "this machine runs {}, but the assistant was told: {line}",
        host.os_family
    );
    // WSL is the case the old prompt got wrong — it told WSL users vLLM was
    // unavailable — so a WSL host must be named as one, not flattened to Linux.
    assert_eq!(
        line.contains("WSL"),
        host.is_wsl,
        "WSL must be stated exactly when this machine is WSL (is_wsl={}): {line}",
        host.is_wsl
    );
}

#[then("the assistant is told which GPU this machine has")]
async fn assistant_told_the_gpu(world: &mut E2eWorld) {
    let messages = recorded_chat_messages(world).await;
    let line = sent_fact_line(&messages, "- AMD GPU:");
    let host = e2e_cucumber::capability::host_capability();
    match host.gfx_target.as_deref() {
        // A host with a real GPU must see that GPU named, not a placeholder.
        Some(target) => assert!(
            line.contains(target),
            "this machine's GPU is {target}, but the assistant was told: {line}"
        ),
        // A host without one must be told so explicitly, rather than left to
        // fill the silence from pretraining.
        None => assert!(
            line.contains("no AMD GPU detected"),
            "no GPU is detectable here, so the assistant must be told that: {line}"
        ),
    }
}

#[then("the managed model is shown as loading rather than ready")]
async fn managed_model_shown_loading(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let tui = session(world);
    tui.wait_for_screen(&model, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the managed model did not appear: {e}"));
    // The compact Observe table intentionally omits lifecycle status; opening
    // the selected instance exposes the status a user uses to diagnose startup.
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to open instance details: {e}"));
    let screen = wait_for_all_markers(
        tui,
        "the loading instance details",
        &["LOADING", model.as_str()],
    )
    .await;
    assert!(
        !screen
            .lines()
            .any(|line| line.contains(&model) && line.contains("READY")),
        "loading model was presented as ready:\n{screen}"
    );
}

#[then("the Home view counts the managed model as running and shows it as loading")]
async fn home_counts_loading_model_as_running(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let tui = session(world);
    tui.use_detail_size()
        .unwrap_or_else(|e| panic!("failed to enlarge the dashboard: {e}"));
    tui.wait_for_screen("Running · 1", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("Home did not count the starting model: {e}"));
    tui.wait_for_screen(&model, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the starting model did not appear on Home: {e}"));
    let screen = tui.screen_text();
    assert!(
        screen
            .lines()
            .any(|l| l.contains(&model) && l.contains("loading")),
        "the loading stage is not on the model's row:\n{screen}"
    );
    assert!(
        !screen.contains("Nothing running"),
        "Home claims nothing is running:\n{screen}"
    );
}

#[then("live serving metrics are displayed for the managed model")]
async fn managed_model_metrics_displayed(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model name set");
    let tui = session(world);
    tui.wait_for_screen(&model, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the managed model did not appear: {e}"));
    // Wait for the whole row, not its first cell: the cells are drawn left to
    // right, so "50ms" can be on screen while "20ms", "1/0" and "25%" are not.
    wait_for_frame(tui, "the managed model's metrics row", |screen| {
        let Some(row) = screen.lines().find(|line| line.contains(&model)) else {
            return vec![format!("a row naming {model:?}")];
        };
        ["50ms", "20ms", "1/0", "25%"]
            .into_iter()
            .filter(|cell| !row.contains(cell))
            .map(|cell| format!("{cell:?} in the model's row"))
            .collect()
    })
    .await;
}

#[then("navigation and next-step guidance are displayed")]
async fn navigation_guidance_displayed(world: &mut E2eWorld) {
    // The markers sit at different depths of the help popup, so the first one
    // on screen does not mean the popup is fully drawn.
    wait_for_all_markers(
        session(world),
        "the dashboard help",
        &[
            "toggle this help",
            "next / previous tab",
            "Home tab",
            "jump ±60s",
        ],
    )
    .await;
}

#[then("the services manager is displayed")]
async fn services_manager_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Services — managed inference servers", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the services manager did not appear: {e}"));
}

#[then("each service's status is colored by its state")]
async fn services_status_colored_by_state(world: &mut E2eWorld) {
    let tui = session(world);
    // Every row carries its model name; waiting for the last one means the whole
    // list has rendered.
    tui.wait_for_screen("state-failed", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the services list did not render every row: {e}"));
    // A row is read only when it carries both the model name and the status
    // word, and every such row (the Instances tab behind the overlay can draw
    // one too) must agree, so no layout order can hide a wrong color.
    let color = |model: &str, label: &str| {
        let found = tui.foregrounds_in_rows_with(model, label);
        let first = *found.first().unwrap_or_else(|| {
            panic!(
                "no row shows {label} next to {model}:\n{}",
                tui.screen_text()
            )
        });
        assert!(
            found.iter().all(|c| *c == first),
            "{label} next to {model} is not colored consistently: {found:?}\n{}",
            tui.screen_text()
        );
        first
    };
    let running = color("state-running", "RUNNING");
    let starting = color("state-starting", "STARTING");
    let stopped = color("state-stopped", "STOPPED");
    let failed = color("state-failed", "ERROR");
    // Before the fix every row's status was painted the "ok" color, so a stopped
    // or failed service looked as healthy as a running one.
    assert_ne!(
        running, stopped,
        "a stopped service is colored like a running one"
    );
    assert_ne!(
        running, failed,
        "a failed service is colored like a running one"
    );
    assert_ne!(
        running, starting,
        "a starting service is colored like a running one"
    );
    assert_ne!(
        starting, stopped,
        "a stopped service is colored like a starting one"
    );
    assert_eq!(
        stopped, failed,
        "stopped and failed services are both errors and share a color"
    );
}

#[then("the services manager is closed")]
async fn services_manager_closed(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_until_gone("Services — managed inference servers", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the services manager is still open after Escape: {e}"));
    // The tab bar is drawn above the manager and stays on screen while it is
    // open, so "● Observe" alone proves nothing about the redraw. The footer is
    // the last row drawn, and its Esc chip reads "menu" only when no manager and
    // no modal is open (`footer.rs`): waiting for it means the frame is drawn
    // through the rows where the main menu would be. The same chip is what
    // guards against Esc falling through to open the main menu instead: with
    // `Modal::Menu` open it reads "close", so this wait fails rather than
    // passing on a frame with the menu over the closed manager. The literal
    // depends on the chip's spacing and on the "menu" arm, which the dash-tui
    // unit test `footer_esc_chip_renders_the_text_the_e2e_dashboard_steps_wait_for`
    // (`footer.rs`) pins for both the idle and the menu-open footer, so a change
    // to either fails there rather than as a timeout here.
    wait_for_all_markers(
        tui,
        "the Observe tab, with no main menu opened by Escape",
        &["● Observe", "Esc  menu"],
    )
    .await;
}

#[then("instance details are displayed")]
async fn instance_details_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Instance · ", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("instance details did not appear: {e}"));
}

#[then("the instance detail lists recent throughput samples")]
async fn detail_lists_recent_throughput_samples(world: &mut E2eWorld) {
    // A populated row is "<N>s ago" then a numeric tok/s cell. The panel title
    // and the idle placeholder both contain "recent throughput", and the
    // summary's freshness line ("held · 1s ago") contains " ago", so neither
    // substring alone distinguishes rows from the placeholders.
    session(world)
        .wait_for_screen_where(
            "the detail modal's recent throughput panel lists an 'Ns ago <tok/s>' row",
            |screen| {
                screen.lines().any(|line| {
                    line.split_once("s ago").is_some_and(|(head, tail)| {
                        head.ends_with(|c: char| c.is_ascii_digit())
                            && tail.trim_start().starts_with(|c: char| c.is_ascii_digit())
                    })
                })
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("recent throughput samples never appeared: {e}"));
}

#[then("the instance detail footer shows the scroll hint")]
async fn detail_footer_shows_scroll_hint(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("↑/↓ scroll", default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!("footer did not show the scroll hint once the detail body overflowed: {e}")
        });
}

#[then("the instance detail footer does not show the scroll hint")]
async fn detail_footer_does_not_show_scroll_hint(world: &mut E2eWorld) {
    // Pins the precondition the later shrink step's barrier depends on: the
    // enlarged pre-shrink geometry must genuinely have no hint yet, or the
    // shrink step's own wait would silently revert to a no-op (its marker
    // already present) for the same reason a prior round of this scenario
    // was flagged for. `open_instance_detail` only waited for the popup's
    // title, and the footer is the last thing the popup draws, so wait for its
    // "log: " label before asserting the hint is absent from it.
    let screen = wait_for_all_markers(
        session(world),
        "the instance detail footer",
        &["Instance · ", "log: "],
    )
    .await;
    assert!(
        !screen.contains("↑/↓ scroll"),
        "footer must not show the scroll hint before the terminal shrinks:\n{screen}"
    );
}

#[then("the instance detail body shows a scrollbar")]
async fn detail_body_shows_scrollbar(world: &mut E2eWorld) {
    // Runs immediately after the scroll-hint `Then`, which already
    // synchronized to the post-resize frame via `wait_for_screen` — no
    // further redraw is expected between the two assertions, so a plain
    // read is correct here too.
    let screen = session(world).screen_text();
    assert!(
        screen.contains('║') || screen.contains('█'),
        "detail body did not show a scrollbar once it overflowed:\n{screen}"
    );
}

#[then("the backdrop behind the popup is dimmed")]
async fn backdrop_is_dimmed(world: &mut E2eWorld) {
    let tui = session(world);
    assert!(
        tui.corner_backdrop_is_dimmed(),
        "the screen behind the popup was not dimmed:\n{}",
        tui.screen_text()
    );
}

#[then("dashboard destinations are displayed")]
async fn dashboard_destinations_displayed(world: &mut E2eWorld) {
    // The tab bar behind the palette already draws "Home", "Serving", "Observe"
    // and "Chat", and the dimmed backdrop can carry any of those words beside
    // the popup, so the words alone are not evidence the popup is on screen.
    // Each destination is therefore looked for as a palette row (the cursor
    // column `PALETTE_DESTS` rows start with, then the label) at the popup's own
    // text column, on a later line than the row before it
    // (`e2e_cucumber::palette_rows`, unit-tested). Chat is the palette's last
    // destination row, so the wait ends only once every row is drawn.
    wait_for_frame(session(world), "the command palette", |screen| {
        e2e_cucumber::palette_rows::palette_rows_missing(
            screen,
            &["Home", "ROCm", "Serving", "Observe", "Chat"],
        )
    })
    .await;
}

#[then("the dashboard menu is displayed")]
async fn dashboard_menu_is_displayed(world: &mut E2eWorld) {
    // "Quit" is used here as a marker for `Modal::Menu`'s three items
    // (Options/Help/Quit). Unlike "Options", "Quit" appears nowhere else in
    // the TUI's rendered chrome, so it unambiguously identifies the menu.
    session(world)
        .wait_for_screen("Quit", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("dashboard menu did not appear: {e}"));
}

/// Navigates `Modal::Menu`'s items (Options, Help, Quit: `MENU_ITEMS` in
/// the dash-TUI's `app/types.rs`) down to "Quit" and activates it — `j` twice from the
/// default `menu_sel: 0`, then `Enter` (`KeyAction::MenuActivate`). Requires
/// the menu to already be open (`the dashboard menu is displayed`).
#[when("the user selects Quit from the dashboard menu")]
async fn select_quit_from_dashboard_menu(world: &mut E2eWorld) {
    session(world)
        .send("jj\r")
        .unwrap_or_else(|e| panic!("failed to select Quit from the dashboard menu: {e}"));
}

#[then("the dashboard menu is closed")]
async fn dashboard_menu_is_closed(world: &mut E2eWorld) {
    // A bare Escape send is not guaranteed to have been acted on yet by the
    // time the next step runs — confirm `Modal::Menu` actually closed before
    // quitting, the same way `services_manager_closed` does. Without this,
    // an unlanded close leaves the menu open and swallows the subsequent
    // quit keystroke (`Modal::Menu` has no `q` arm), hanging until the
    // quit step's timeout.
    session(world)
        .wait_until_gone("Options", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the dashboard menu is still open after Escape: {e}"));
}

#[then("Serving actions are displayed")]
async fn serving_actions_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Serving actions", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("Serving actions did not appear: {e}"));
}

#[then("the onboarding welcome screen is displayed")]
async fn onboarding_welcome_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Let's get ROCm set up on this machine.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the onboarding welcome screen did not appear: {e}"));
}

#[then("the onboarding setup choices are displayed")]
async fn onboarding_choices_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Install ROCm SDK (pip)", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the onboarding setup choices did not appear: {e}"));
}

#[then("the SDK Configure step is displayed")]
async fn sdk_configure_step_displayed(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("default managed folder", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the SDK Configure step did not appear: {e}"));
}

#[then("the install-folder browser is displayed")]
async fn install_folder_browser_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("Pick an install folder", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the install-folder browser did not appear: {e}"));
}

#[then("the existing-folder browser lists the scenario folder's contents")]
async fn existing_folder_browser_shows_scenario_folder(world: &mut E2eWorld) {
    // The browser lists `ADOPT_SCENARIO_CHILD` as a child entry only if it's
    // browsing our scenario's own cwd (seeded from `std::env::current_dir()`
    // in `onboarding.rs`'s `AdoptExisting` arm) — so this is only reachable if
    // `spawn_in` actually set the child process's working directory to our
    // scenario root, exactly as the full path would prove, but without
    // depending on the host's temp-directory length (see
    // `ADOPT_SCENARIO_CHILD`'s doc comment).
    let marker = format!("{ADOPT_SCENARIO_CHILD}/");
    session(world)
        .wait_for_screen(&marker, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the existing-folder browser did not show {marker:?}: {e}"));
}

#[then("the existing-folder browser is displayed")]
async fn existing_folder_browser_displayed(world: &mut E2eWorld) {
    // The Adopt browser's own popup title (`FolderBrowser::new("Pick an
    // existing ROCm folder", ...)` in `onboarding.rs`'s `activate_choice`) —
    // distinct from the Configure-path browser's "Pick an install folder"
    // the existing `install_folder_browser_displayed` step waits for.
    // Synchronizes before `choose_current_folder`, which has no wait of its
    // own, the same way `install_folder_browser_displayed` does for dash-23.
    session(world)
        .wait_for_screen("Pick an existing ROCm folder", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the existing-folder browser did not appear: {e}"));
}

#[then("the approval preview quotes the whitespace-containing root path")]
async fn approval_preview_quotes_whitespace_root(world: &mut E2eWorld) {
    // The real path the Adopt browser resolved: `activate_choice` seeds it
    // from the spawned child's own `std::env::current_dir()`, which on
    // Linux always reports the fully resolved (symlink-free) absolute path
    // of the `spawn_in` cwd — the same string `Path::canonicalize` computes
    // here on the directory `open_dashboard_in_whitespace_named_folder`
    // created, so the two agree without hardcoding a path.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join(ADOPT_WHITESPACE_ROOT)
        .canonicalize()
        .unwrap_or_else(|e| panic!("failed to canonicalize the scenario root: {e}"));
    // `quote_display_arg` (`crates/rocm-dash-tui/src/ui/exec.rs`) wraps any
    // value that is not one inert word in POSIX single quotes, escaping only
    // an embedded `'` (our path has none), so the rendered `--root` argument
    // is this exact string, single-quoted. #500 first introduced it with
    // double quotes. #693's contract is "rendered as one unambiguous, quoted
    // unit" — not any particular quote character — so this accepts either
    // convention; a change to the quote character alone should not read as a
    // regression here.
    //
    // Deliberately *without* a `--root ` prefix, and matched against
    // `TuiSession::popup_body_text` rather than the raw `screen_text()` grid
    // (PR #707 review, 2026-10-16, and a follow-up review of that fix on the
    // same date): the popup wraps its command line at word boundaries, and
    // on a long enough host temp path a plain single-row substring match —
    // of the `--root ` prefix and its quoted value together, or even of the
    // quoted value alone — times out even though the product rendered the
    // path quoted correctly, because the match can't see across the row
    // break. `popup_body_text` reconstructs the popup's own body across
    // however many rows it actually wrapped onto, so this holds regardless
    // of host path length. The quoted value alone is still unambiguous
    // within that reconstruction: the only other quoted argument in this
    // body is `--python`, and `quote_display_arg` quotes that argument's
    // *entire* value (`<root>/bin/python`), so its closing quote never lands
    // right after `<root>` the way it does for `--root`'s value alone.
    let expected_double_quoted = format!("\"{}\"", root.display());
    let expected_single_quoted = format!("'{}'", root.display());
    session(world)
        .wait_for_popup_body_where(
            &format!(
                "the approval preview to contain {expected_double_quoted:?} or {expected_single_quoted:?}"
            ),
            ADOPT_APPROVAL_TITLE,
            |body| body.contains(&expected_double_quoted) || body.contains(&expected_single_quoted),
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the approval preview never showed {expected_double_quoted:?} or {expected_single_quoted:?}: {e}"
            )
        });
}

#[then("the Configure step shows the chosen folder instead of the placeholder")]
async fn configure_shows_chosen_folder(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the Folder row shows a chosen path rather than the unset placeholder, with the install-folder browser closed",
            |screen| {
                screen.contains("Folder:")
                    && !screen.contains("default managed folder · Tab to browse")
                    && !screen.contains("Pick an install folder")
            },
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("the Folder row never showed a chosen path with the browser closed: {e}"));
}

#[then("the managed model is displayed")]
async fn managed_model_displayed(world: &mut E2eWorld) {
    let model = world
        .model_name
        .as_deref()
        .expect("no model name set")
        .to_string();
    session(world)
        .wait_for_screen(&model, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("managed model did not appear: {e}"));
}

fn assert_tui_opened(world: &E2eWorld) {
    // `quit_and_wait` (in the "quits" step) already reaped the process and
    // asserted a zero exit; reaching here means the whole launch→interact→quit
    // round trip through the real terminal succeeded.
    assert!(
        world.tui.is_some(),
        "no TUI session was opened for this scenario"
    );
}

#[then("the dashboard exits successfully")]
async fn dashboard_exited(world: &mut E2eWorld) {
    assert_exited_cleanly(world, "the dashboard");
}

#[then("the first dashboard exits successfully")]
async fn first_dashboard_exited(world: &mut E2eWorld) {
    assert_exited_cleanly(world, "the first dashboard");
}

/// Reads the exit code the quit recorded, rather than relying on the `When`
/// step having succeeded, so a `Then` that says the dashboard exited
/// successfully holds that outcome itself.
fn assert_exited_cleanly(world: &mut E2eWorld, which: &str) {
    assert_tui_opened(world);
    let tui = session(world);
    assert!(tui.is_finished(), "{which} is still running");
    assert_eq!(
        tui.observed_exit_code(),
        Some(0),
        "{which} did not exit successfully"
    );
}

/// Assert the exit code stashed by the terminating `When` step. Shared by the
/// dashboard and launcher wordings — the assertion is identical, only the
/// process under test differs, and `subject` keeps the failure message honest
/// about which one it was. `gesture` names how the exit was requested, so a
/// failure says whether the signal path or the keystroke path is broken.
fn assert_exited_with(world: &mut E2eWorld, subject: &str, gesture: &str, expected: i32) {
    let observed = session(world)
        .observed_exit_code()
        .expect("no exit code was recorded; terminate the session first");
    assert_eq!(
        observed, expected,
        "{subject} exited with {observed} after {gesture}, expected {expected}"
    );
}

#[then(expr = "the dashboard exits from the signal with code {int}")]
async fn dashboard_exited_from_signal(world: &mut E2eWorld, expected: i32) {
    assert_exited_with(world, "the dashboard", "the signal", expected);
}

// The launcher hub is a different process shape from a dashboard session (it
// outlives each session's runtime), so scenarios that signal the hub say so
// rather than borrowing the dashboard's wording.
#[then(expr = "the launcher exits from the signal with code {int}")]
async fn launcher_exited_from_signal(world: &mut E2eWorld, expected: i32) {
    assert_exited_with(world, "the launcher", "the signal", expected);
}

// Separate wording from the signal steps on purpose: a typed Ctrl-C never
// becomes a signal while the terminal is in raw mode, so a scenario that says
// "from the signal" here would assert the wrong thing about how the exit
// happened, even though the code it lands on is the same 130.
#[then(expr = "the dashboard exits from the keystroke with code {int}")]
async fn dashboard_exited_from_keystroke(world: &mut E2eWorld, expected: i32) {
    assert_exited_with(world, "the dashboard", "the keystroke", expected);
}

#[then(expr = "the launcher exits from the keystroke with code {int}")]
async fn launcher_exited_from_keystroke(world: &mut E2eWorld, expected: i32) {
    assert_exited_with(world, "the launcher", "the keystroke", expected);
}

#[then("the launcher front door is displayed")]
async fn launcher_front_door_displayed(world: &mut E2eWorld) {
    let tui = session(world);
    // "Set up this system" is the front door's first menu entry, drawn at any
    // size. Waiting (rather than reading the screen once) synchronises on the
    // first paint after a launch or after a session hands control back.
    tui.wait_for_screen("Set up this system", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the launcher front door was not displayed: {e}"));
}

#[then("the terminal is restored to the normal screen")]
async fn terminal_restored(world: &mut E2eWorld) {
    // The dashboard's signal handler must leave the alternate screen and show
    // the cursor before exiting; otherwise the shell is left in the broken
    // raw/alt-screen state that needs a `reset`.
    session(world)
        .expect_terminal_restored()
        .unwrap_or_else(|e| panic!("{e}"));
}

#[then("the launcher shows the model serving")]
async fn launcher_shows_serving(world: &mut E2eWorld) {
    let model = world
        .model_name
        .as_deref()
        .expect("no model name set")
        .to_string();
    let tui = session(world);
    // The front door's status strip renders "Serving <model>" for a live
    // registry instance, or "Idle — nothing serving" on the same row when none
    // is running. Wait for the model name and "Serving" together; the idle check
    // below then names that failure mode if the strip regresses to idle.
    let screen = wait_for_all_markers(
        tui,
        "the launcher's status strip",
        &[model.as_str(), "Serving"],
    )
    .await;
    assert!(
        !screen.contains("Idle — nothing serving"),
        "launcher still reported idle despite a live registry instance:\n{screen}"
    );
}

#[then("the launcher exits successfully")]
async fn launcher_exited(world: &mut E2eWorld) {
    assert_tui_opened(world);
}

#[then("interactive chat exits successfully")]
async fn interactive_chat_exited(world: &mut E2eWorld) {
    assert_tui_opened(world);
}

/// The note is written to standard error before the chat takes over the
/// terminal, so the user reads it once the chat has closed and the terminal is
/// back on its normal screen; this reads that screen after the exit. Whitespace
/// is normalised because the 80-column terminal wraps the line. This pins the
/// wording as the user sees it; that the interactive route is the one that
/// drops `--provider` is proven by
/// `chat_route_notes_the_provider_flag_only_where_the_dashboard_drops_it`, and
/// that `/provider <name>` switches the provider by
/// `slash_provider_switches_backend` in `rocm-dash-tui`'s `app/slash.rs`.
#[then("the terminal shows that --provider was not applied and how to switch")]
async fn terminal_shows_provider_note(world: &mut E2eWorld) {
    let screen = session(world).drain_final_screen().await;
    let seen = screen.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        seen.contains(
            "note: --provider is not applied in the interactive chat, which chooses its own \
             provider; switch with /provider <name>"
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .as_str()
        ),
        "the note was not on the terminal after the chat closed:\n{screen}"
    );
}

// ── Then: chat privacy consent gate (real endpoint) ──

#[then("the local endpoint is shown for confirmation")]
async fn local_endpoint_shown(world: &mut E2eWorld) {
    // The consent gate echoes the detected endpoint; its port is the mock's
    // OS-assigned one, proving the CLI offered the endpoint the scenario set up
    // (a planted managed service or the configured `chat_url`), not a
    // hard-coded default.
    let port = world
        .mock
        .as_ref()
        .expect("no mock server running")
        .port()
        .to_string();
    session(world)
        .wait_for_screen(&port, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the detected endpoint was not shown: {e}"));
}

#[then("the privacy notice is shown before any message is sent")]
async fn privacy_notice_shown(world: &mut E2eWorld) {
    // The gate is reached before any message can be submitted, so seeing this
    // line proves the notice precedes the first request.
    session(world)
        .wait_for_screen(
            "Your request only leaves this machine after you accept.",
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| panic!("the privacy notice was not shown: {e}"));
}

// ── EAI-7960: scripted metrics / validity-window regression ────────────────

/// Start the mock in Growing mode so the daemon builds a positive gen_tps
/// baseline before the scenario injects the Failure transition.
#[given("a managed model exposes scripted serving metrics")]
async fn managed_model_scripted_metrics(world: &mut E2eWorld) {
    let model = "TestModel/E2E-1B";
    let mock = MockServer::start_with_scripted_metrics(model).await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some(model.to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(ServiceRecordOptions::default());
}

/// Plant the clock file before the dashboard is launched.
///
/// `rocm dash` decides once, at daemon construction, whether a logical clock is
/// in play — it takes the file's presence as the signal. So this must run before
/// the "opens the dashboard" step, which the scenarios guarantee by ordering
/// this `Given` ahead of them.
#[given("dashboard observation time is deterministic")]
async fn dashboard_observation_time_is_deterministic(world: &mut E2eWorld) {
    write_dash_clock(&dash_clock_path(world), "0");
}

/// Path of this scenario's test-clock file, inside the isolated data root the
/// CLI resolves from `ROCM_CLI_DATA_DIR` — no env var of its own, so the
/// binary under test carries no test-only branch.
///
/// Resolved through `rocm_core::AppPaths::dash_test_clock_file`, the same method
/// `rocm dash` reads it with, so where the harness plants the file and where the
/// dashboard looks for it cannot drift apart. Only the data root is the harness's
/// own: it is the directory this suite hands the CLI as `ROCM_CLI_DATA_DIR`.
fn dash_clock_path(world: &E2eWorld) -> std::path::PathBuf {
    world.app_paths().dash_test_clock_file()
}

/// Wait until `rocm dash`'s own client log records that it found the planted
/// clock file — the WARN it logs only when it switches off wall time.
///
/// Without this, nothing proves the dashboard under test is on the logical
/// clock at all. Measured: with `rocm dash` made to ignore the file, dash-09
/// still passes, because the 6 s validity window simply elapses on wall time
/// inside the expiry step's wait. The held-clock assertions then hold only by
/// timing, which is the flake the clock exists to remove. Checking the log is
/// deterministic: the line names the exact file, or it never appears.
///
/// Polled rather than read once: the client log is written by a non-blocking
/// appender, so the line can trail the launch slightly.
///
/// Takes the resolved paths rather than the world: a `&E2eWorld` held across the
/// `.await` below would need `E2eWorld: Sync`, which it is not.
async fn assert_dashboard_reads_the_planted_clock(paths: rocm_core::AppPaths) {
    let clock = paths.dash_test_clock_file().display().to_string();
    let log_dir = paths.client_log_dir();
    let deadline = std::time::Instant::now() + default_timeout();
    loop {
        let found = std::fs::read_dir(&log_dir)
            .into_iter()
            .flatten()
            .filter_map(|entry| std::fs::read_to_string(entry.ok()?.path()).ok())
            .any(|log| {
                log.lines()
                    .any(|line| line.contains("TEST mode") && line.contains(&clock))
            });
        if found {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "`rocm dash` never logged that it found the planted clock file {clock} \
             (searched {}), so it is on wall time and the held-clock assertions \
             below would pass or fail by timing alone",
            log_dir.display()
        );
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
}

/// Publish a clock directive atomically (write a sibling temp file, then
/// rename). The daemon re-reads this file every cycle, so a plain truncating
/// write can be observed mid-update as an empty file; rename makes each
/// directive visible all-at-once instead.
fn write_dash_clock(path: &std::path::Path, directive: &str) {
    // The telemetry state dir is created by `AppPaths::ensure()` on the first
    // CLI run, which for these scenarios happens after this step.
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("failed to create {}: {e}", parent.display()));
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, directive).expect("failed to stage the dashboard test clock");
    std::fs::rename(&tmp, path).expect("failed to publish the dashboard test clock");
}

/// The count on the header's `⚠ N` warnings badge, or 0 while no badge is drawn.
///
/// The badge counts the daemon's current warnings, and a failed `/metrics`
/// scrape adds a `vllm scrape: N failed` warning to the snapshot it publishes.
/// A TTFT or throughput cell cannot serve as proof that a failure reached the
/// screen: those values are deliberately *held* through a failed scrape (and,
/// with the clock held, stay marked fresh), so the badge growing is the
/// visible evidence that a frame assembled after the failure is on display.
fn warning_badge_count(screen: &str) -> usize {
    screen
        .split('⚠')
        .nth(1)
        .map(|after| {
            after
                .trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
        })
        .and_then(|digits| digits.parse().ok())
        .unwrap_or(0)
}

/// The Observe tab's node-throughput hero shows the "tok/s" unit whenever
/// `gen_tps` is `Some(_)`. Wait for it to confirm a positive baseline was
/// established through at least two successful Growing-mode scrapes.
#[then("positive generation throughput is displayed for the managed model")]
async fn positive_gen_tps_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("tok/s", default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!("positive gen_tps (\"tok/s\") never appeared after Growing-mode scrapes: {e}")
        });
}

/// Stop the daemon's logical observation clock where it stands.
///
/// Free-running, that clock advances one `gpu_tick` per daemon cycle and the
/// cycles are paced by a wall-clock interval — so it tracks wall time, and a
/// scenario descheduled between the failure below and its assertion spends
/// validity budget it never meant to. That is not hypothetical: on the
/// 64-concurrent-scenario mock lane this step's successor was reached four
/// failed scrapes (8 logical seconds) late, past the 6 s window, and the
/// scenario reported a regression the daemon had not committed.
///
/// Held, the clock cannot be moved by anything except this scenario rewriting
/// the file, so the assertions below hold at any later moment, and only the
/// explicit advance in `validity_window_elapsed` crosses the boundary.
///
/// Held *before* the failure, deliberately: the daemon adopts the directive
/// within one cycle of the write, independently of how the harness is
/// scheduled, so the last successful observation is at most
/// `instance_tick + gpu_tick` (3 s) older than the frozen instant — inside the
/// 6 s window with margin, and it stays there.
#[when("dashboard observation time is held")]
async fn dashboard_observation_time_is_held(world: &mut E2eWorld) {
    // Holding a clock the dashboard never picked up would do nothing, silently.
    assert_dashboard_reads_the_planted_clock(world.app_paths()).await;
    write_dash_clock(&dash_clock_path(world), "hold");
}

/// Switch the scripted mock to Failure mode and wait for the failure to reach
/// the screen: first the mock's own counter proves the daemon was served a 503,
/// then the header warnings badge growing proves the frame on display is one
/// the daemon assembled after that scrape. Both waits are synchronizations on
/// observed events, not fixed sleeps, and — the clock being held — neither can
/// consume the validity window they precede.
#[when("the metrics endpoint fails transiently")]
async fn metrics_endpoint_fails(world: &mut E2eWorld) {
    // Read the badge before the failure is injected: the count that matters is
    // the one this failure adds, and other warnings (e.g. no amd-smi on a
    // GPU-less runner) are already present and constant.
    let before = warning_badge_count(&session(world).screen_text());

    let mock = world.mock.as_ref().expect("no mock server running");
    mock.set_metrics_mode(MetricsMode::Failure);

    // Poll until the daemon delivers at least one 503 to the mock endpoint.
    // The production instance_tick is 2 s, so this converges in 2–3 s.
    let budget = default_timeout();
    let deadline = Instant::now() + budget;
    loop {
        if mock.metrics_failure_count() >= 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "scripted failure was never served within {budget:?}; \
             check instance_tick and scrape cadence"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    session(world)
        .wait_for_screen_where(
            &format!("the header warnings badge grows past {before}"),
            |screen| warning_badge_count(screen) > before,
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the failed scrape never reached the screen, so no frame here is known \
                 to postdate the failure: {e}"
            )
        });
}

/// Create `path` as a symbolic link to itself, so opening it fails with a loop
/// error. The scenario that uses it is `@requires-os:linux`.
#[cfg(unix)]
fn make_unreadable_record(path: &std::path::Path) {
    std::os::unix::fs::symlink(path, path).expect("failed to plant the unreadable record");
}

#[cfg(not(unix))]
fn make_unreadable_record(_path: &std::path::Path) {
    panic!("the unreadable-registry scenario is Linux-only (@requires-os:linux)");
}

/// Make the managed-service registry unreadable and wait for the failure to
/// reach the screen. The registry is made unreadable by adding one record file
/// that cannot be opened: a symbolic link to itself, which fails with a loop
/// error rather than "not found" (a dangling link would read as a record that
/// was removed on purpose, and be skipped). That is a single atomic step that
/// leaves the existing record and the directory in place, and it works for a
/// privileged user, which a permission change does not. The dashboard process
/// polls the registry on its own schedule, so the step must never expose a
/// registry with the records gone: deleting the directory before putting
/// something in its place would let a poll in between read an absent registry,
/// which is a confirmed-empty one, and retire the model the scenario expects to
/// survive. The header warnings badge growing is the evidence that a frame the
/// daemon assembled after the failed pass is on display (the daemon adds a
/// warning for as long as the registry cannot be read); the count is read before
/// the change because other warnings, such as no amd-smi on a GPU-less runner,
/// are already present and constant.
#[when("the managed-service registry becomes unreadable")]
async fn managed_registry_becomes_unreadable(world: &mut E2eWorld) {
    let before = warning_badge_count(&session(world).screen_text());
    let services_dir = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("services");
    let looping = services_dir.join("unreadable.json");
    make_unreadable_record(&looping);

    session(world)
        .wait_for_screen_where(
            &format!("the header warnings badge grows past {before}"),
            |screen| warning_badge_count(screen) > before,
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the unreadable registry never reached the header warnings badge, so no \
                 frame here is known to postdate the failed read: {e}"
            )
        });
}

/// The badge growing is what the `When` step waited for; this reads it back so
/// the scenario states the expectation, and a failure here names the half that
/// broke: the registry failure went unreported, rather than the model dropped.
#[then("the header warns that the registry is not being read")]
async fn header_warns_registry_unread(world: &mut E2eWorld) {
    assert!(
        warning_badge_count(&session(world).screen_text()) > 0,
        "the header shows no warning after the registry became unreadable"
    );
}

/// The model must be on screen in the frame that carries the warning and stay
/// on every frame for a few seconds after it. A daemon that retired the model
/// on a failed read would drop it in the same frame as the warning appears, so
/// the first sample already catches it; the dwell covers a retirement that
/// trails by a discovery tick.
#[then("the managed model stays displayed")]
async fn managed_model_stays_displayed(world: &mut E2eWorld) {
    let model = world
        .model_name
        .as_deref()
        .expect("no model name set")
        .to_string();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let screen = session(world).screen_text();
        assert!(
            screen.contains(&model),
            "the managed model left the screen while its registry could not be read:\n{screen}"
        );
        if Instant::now() >= deadline {
            return;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// The model `another managed model is served` adds beside the first one.
const OTHER_MODEL: &str = "TestModel/E2E-2B";

/// Serve a second model: write a record for it into the registry, as `rocm serve`
/// does, by copying the first model's record under another service id and name.
/// It is written to a temporary name and renamed into place, so a poll of the
/// registry never reads half a record (which would read as a malformed one, not
/// as the new service).
///
/// The record points at a disposable `sleep` child, not at the harness, for the
/// reason `managed_model_record_points_at_disposable_process` gives: the World's
/// teardown runs `rocm services stop <id> --yes` for every record but the first
/// model's, and that signals whatever process the record names. The child is kept
/// in `recorded_process`, which teardown reaps.
#[when("another managed model is served")]
async fn another_managed_model_is_served(world: &mut E2eWorld) {
    let child = std::process::Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("failed to spawn the disposable process for the second model");
    let pid = child.id();
    let start_ticks = rocm_core::process_start_ticks(pid);
    world.recorded_process = Some(child);
    let services_dir = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("services");
    let first = std::fs::read(services_dir.join("e2e-mock.json"))
        .expect("the first model's record should be in the registry");
    let mut record: serde_json::Value =
        serde_json::from_slice(&first).expect("the first model's record should be JSON");
    record["service_id"] = "e2e-second".into();
    record["model_ref"] = OTHER_MODEL.into();
    record["canonical_model_id"] = OTHER_MODEL.into();
    record["supervisor_pid"] = pid.into();
    record["engine_pid"] = pid.into();
    record["supervisor_start_ticks"] = serde_json::to_value(start_ticks).unwrap();
    let staged = services_dir.join("e2e-second.json.tmp");
    std::fs::write(
        &staged,
        serde_json::to_vec_pretty(&record).expect("failed to serialize the second record"),
    )
    .expect("failed to stage the second record");
    std::fs::rename(&staged, services_dir.join("e2e-second.json"))
        .expect("failed to publish the second record");
}

/// The second model is on screen although the registry still holds a record that
/// cannot be opened. The step before it left the header warning in place, so the
/// registry is known to be failing while this waits.
#[then("the other managed model is displayed")]
async fn other_managed_model_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen(OTHER_MODEL, default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!(
                "the newly served model never appeared while one registry record could not \
                 be read: {e}"
            )
        });
}

/// EAI-7960 principal regression assertion.
///
/// The frame under assertion is provably post-failure (the header warnings
/// badge has grown past its pre-failure count) and the logical clock is held, so the only way "tok/s" can be
/// missing here is the regression itself: the daemon clearing a held rate on a
/// failed scrape instead of keeping it for the validity window.
#[then("generation throughput remains visible within the validity window")]
async fn gen_tps_held_after_failure(world: &mut E2eWorld) {
    let screen = session(world).screen_text();
    assert!(
        screen.contains("tok/s"),
        "EAI-7960 REGRESSION: gen throughput (\"tok/s\") was cleared immediately \
         after the first failed scrape instead of being held for the validity \
         window (clamp(3 × instance_tick, 6 s, 30 s)).\n\n\
         Last screen:\n{screen}"
    );
}

// ── EAI-7960: expiry boundary helpers ───────────────────────────────────────

/// Step the held clock 7 s past where it was held — one second beyond the 6 s
/// window, from an observation at most 3 s older than the hold point, so the
/// held value is unambiguously expired and stays expired. Nothing else moves
/// this clock, so the assertion below is about the daemon's arithmetic alone.
#[when("the validity window has elapsed")]
async fn validity_window_elapsed(world: &mut E2eWorld) {
    write_dash_clock(&dash_clock_path(world), "hold 7");
}

/// Assert that gen_tps is no longer rendered after the scenario steps the held
/// clock past the validity boundary.
///
/// The expired state is published every cycle and, the clock being held, it is
/// permanent — so waiting for it to reach the screen cannot mask a daemon that
/// kept the value: that daemon simply never clears it and this times out.
#[then("generation throughput is no longer displayed")]
async fn gen_tps_no_longer_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "generation throughput leaves the screen",
            |screen| !screen.contains("tok/s"),
            default_timeout(),
        )
        .await
        .unwrap_or_else(|e| {
            panic!(
                "EAI-7960 BOUNDARY-2: gen_tps (\"tok/s\") is still visible after the \
                 validity window clamp(3 × instance_tick, 6 s, 30 s) elapsed. Expected \
                 the daemon to have cleared the held value and the TUI to show the \
                 unavailable placeholder: {e}"
            )
        });
}

/// Terminal rows tall enough that the Observe tab's 35%-height GPU sub-panel
/// (`super::hardware::draw` called from `tabs/observe.rs`) has enough of its
/// own area to show GPU rows at all. The demo session's 8 GPUs are already far
/// past `plan_gpu_rows`'s full-panel threshold at this height (that would need
/// the GPU sub-panel's own area north of 65 rows), so this lands solidly in
/// its compact one-line-per-GPU layout — the regime `gpu_compact_line` draws.
/// `grow_rows` keeps the standard 80-column width, comfortably over the 54
/// columns `gpu_compact_line`'s own truncation budget needs to keep the vram
/// segment on the line (`gpu_compact_line_vram_truncation_threshold` pins
/// that exact 54 in `hardware.rs`).
const GPU_COMPACT_ROWS: u16 = 70;

#[when("the user grows the terminal until the GPU section shows compact rows")]
async fn grow_for_gpu_compact_rows(world: &mut E2eWorld) {
    let tui = session(world);
    tui.grow_rows(GPU_COMPACT_ROWS)
        .unwrap_or_else(|e| panic!("failed to resize the terminal: {e}"));
    // The demo replay's GPU telemetry lands asynchronously, same as the
    // instance table `open_instance_detail` waits on above; wait for a GPU
    // row's own marker rather than assuming the first post-resize frame
    // already carries it.
    tui.wait_for_screen("°C", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("GPU compact rows never rendered: {e}"));
}

#[then("the GPU section reports VRAM in binary units")]
async fn gpu_section_reports_binary_units(world: &mut E2eWorld) {
    let screen = session(world).screen_text();
    // Scoped to the compact GPU row itself (the line carrying its "°C"
    // cell) rather than the whole screen: "GiB" alone also appears in the
    // section header's per-logical-GPU figure and the instances table, so a
    // screen-wide positive assertion would pass even if this row regressed.
    let gpu_row = screen
        .lines()
        .find(|line| line.contains("°C"))
        .unwrap_or_else(|| panic!("no compact GPU row on screen:\n{screen}"));
    assert!(
        gpu_row.contains("GiB"),
        "expected the GPU row's VRAM figure in binary (GiB) units, got:\n{gpu_row}"
    );
    assert!(
        !gpu_row.contains(" GB"),
        "#673 REGRESSION: GPU VRAM is labeled in decimal-looking GB units \
         instead of binary GiB, got:\n{gpu_row}"
    );
}

// ── Doctor report ──────────────────────────────────────────────────

/// The Diagnose screen's own panel title, drawn by `draw_examine_manager`. It is
/// on screen exactly while the screen is open, so it proves the screen opened
/// and, as an absence, that it closed.
const DIAGNOSE_SCREEN_TITLE: &str = "Examine — environment check";

#[when("the user opens the Diagnose screen")]
async fn open_diagnose_screen(world: &mut E2eWorld) {
    // `d` opens it from the Observe tab (`KeyAction::OpenExamine`). Resent until
    // it takes, for the same reason `open_observe_view` resends: nothing before
    // this proves the event loop is reading input yet.
    session(world)
        .send_until("d", DIAGNOSE_SCREEN_TITLE, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("failed to open the Diagnose screen: {e}"));
}

#[when("the user prepares a Doctor report")]
async fn prepare_doctor_report(world: &mut E2eWorld) {
    session(world)
        .send("p")
        .unwrap_or_else(|e| panic!("failed to ask for a Doctor report: {e}"));
}

#[then("the report is displayed for review")]
async fn report_displayed_for_review(world: &mut E2eWorld) {
    // Whichever way this machine goes, the command prints one JSON object that
    // carries a `schema`: the report, or the refusal envelope. The console's
    // dismiss hint appears only once the job has finished, so the key that
    // follows cannot land on a job still running. Both are waited for together
    // so the answer below is read from the frame that ended the wait, not from a
    // later read of a screen that can still be changing.
    let frame = wait_for_all_markers(
        session(world),
        "the report preview, finished",
        &["\"schema\"", "Enter/Esc dismiss"],
    )
    .await;
    // What the CLI said, read from its own output on the console: the refusal
    // envelope is the one with a `refused` key. The card is checked against it
    // after the console is left.
    world.dash_report_refused = Some(frame.contains("\"refused\""));
}

#[when("the user leaves the report review")]
async fn leave_report_review(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\r")
        .unwrap_or_else(|e| panic!("failed to leave the report review: {e}"));
    tui.wait_for_screen("Prepare a Doctor report", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the Diagnose screen did not come back: {e}"));
}

#[then("the dashboard offers to send a report only if the CLI prepared one")]
async fn dashboard_offers_send_only_if_the_cli_prepared_one(world: &mut E2eWorld) {
    let refused = world
        .dash_report_refused
        .expect("the preview step records whether the CLI refused");
    let screen = session(world).screen_text();
    let ready = screen.contains("A report is ready");
    let offers_send = screen.contains("· s review & send");
    // The CLI decides. A report is ready exactly when the CLI printed one, and
    // the dashboard may offer to send exactly then.
    assert_eq!(
        ready, !refused,
        "the card must say a report is ready exactly when the CLI did not refuse \
         (CLI refused: {refused}, card ready: {ready}):\n{screen}"
    );
    assert_eq!(
        offers_send, !refused,
        "send must be offered exactly when the CLI did not refuse \
         (CLI refused: {refused}, send offered: {offers_send}):\n{screen}"
    );
    // A refusal reaches the card as the CLI's own explanation, not as the
    // dashboard's "could not be read". Every refusal the CLI gives says that no
    // report was prepared. The card puts the outcome first, so a short terminal
    // does not cut it off.
    if refused {
        assert!(
            screen.contains("prepared"),
            "the CLI's explanation did not reach the card:\n{screen}"
        );
        assert!(
            !screen.contains("could not be read"),
            "a refusal was shown as unreadable output:\n{screen}"
        );
    }
}

/// Title of the send approval the `s` key opens.
const SEND_REVIEW_TITLE: &str = "Report this diagnosis";

/// The part of the dashboard's sender notice this suite matches on, mirrored
/// from `REPORT_SENDER_NOTICE` in `crates/rocm-dash-tui/src/ui/examine_manager.rs`
/// (this crate runs the built binary and links neither).
const SENDER_NOTICE_FRAGMENT: &str = "it goes from your own mail account and carries your address";

/// The send review's title as the shared approval popup stamps it, which is
/// what `TuiSession::wait_for_popup_body_where` finds the popup by.
const SEND_REVIEW_TITLE_BAR: &str = "Review: Report this diagnosis";

#[when("the user asks to review the report for sending")]
async fn ask_to_review_for_sending(world: &mut E2eWorld) {
    // `s` only opens the review. Nothing is sent before an approve, and this
    // scenario never approves.
    session(world)
        .send("s")
        .unwrap_or_else(|e| panic!("failed to ask to review the report for sending: {e}"));
}

#[then("the review says the mail carries the user's own address before showing the report")]
async fn review_states_the_sender_notice_first(world: &mut E2eWorld) {
    let refused = world
        .dash_report_refused
        .expect("the preview step records whether the CLI refused");
    let tui = session(world);
    if refused {
        // Nothing to send, so no review may open. Give a stray dialog the
        // time it would take to draw before looking.
        tokio::time::sleep(Duration::from_millis(500)).await;
        let screen = tui.screen_text();
        assert!(
            !screen.contains(SEND_REVIEW_TITLE),
            "a refusal opened a send review:\n{screen}"
        );
        return;
    }
    // Read the popup's own body, not the whole screen. The review is drawn
    // over the Diagnose screen and the Observe panels, which share its rows,
    // so the whole screen joined into one line puts their text (a panel's
    // "MODEL" heading, say) into the middle of any sentence the review
    // wrapped. `wait_for_popup_body_where` slices each row to the popup's own
    // columns and undoes the wrap. It waits for the report's first key so the
    // body is read once the review has drawn the report.
    //
    // Both sides are then compared with all whitespace removed. A wrap that
    // ends flush with the popup's right border cannot be told apart from a
    // word split mid-word, so the rejoined body can read "carriesyour" there
    // (see `popup_body_text`). Without whitespace the fragment still occurs
    // only in the notice.
    let mut body = String::new();
    tui.wait_for_popup_body_where(
        "the send review shows the report",
        SEND_REVIEW_TITLE_BAR,
        |text| {
            text.clone_into(&mut body);
            text.contains("\"schema\"")
        },
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| panic!("the send review did not open with the report: {e}"));
    let screen = tui.screen_text();
    let unspaced = |text: &str| text.split_whitespace().collect::<String>();
    let compact = unspaced(&body);
    let notice = compact.find(&unspaced(SENDER_NOTICE_FRAGMENT));
    let report = compact.find("\"schema\"");
    assert!(
        notice.is_some(),
        "the send review does not say the mail carries the user's address:\n{body}\n{screen}"
    );
    // On the first screen of the review, above the report: the body scrolls
    // and Approve does not, so a notice below the report could be approved
    // past without ever being seen. The report's first key, `"schema"`, is on
    // that first screen too; requiring it keeps the order check from passing
    // only because the report was missing.
    assert!(
        report.is_some(),
        "the review's first screen does not show the report it asks about:\n{screen}"
    );
    assert!(
        notice < report,
        "the notice must come before the report in the review:\n{screen}"
    );
}

#[when("the user declines the send")]
async fn decline_the_send(world: &mut E2eWorld) {
    if world.dash_report_refused == Some(true) {
        return;
    }
    let tui = session(world);
    tui.send("n")
        .unwrap_or_else(|e| panic!("failed to decline the send: {e}"));
    tui.wait_until_gone(SEND_REVIEW_TITLE, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the send review is still open after declining: {e}"));
}

#[when("the user closes the Diagnose screen")]
async fn close_diagnose_screen(world: &mut E2eWorld) {
    // An open overlay eats the quit key, so a scenario that opened one closes it
    // before the quit step.
    let tui = session(world);
    tui.send("\u{1b}")
        .unwrap_or_else(|e| panic!("failed to close the Diagnose screen: {e}"));
    tui.wait_until_gone(DIAGNOSE_SCREEN_TITLE, default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the Diagnose screen is still open after Escape: {e}"));
}

// ---------------------------------------------------------------------------
// ROCMAI-1476 — a streaming dialog follows its job's newest output.
// ---------------------------------------------------------------------------

/// The Logs dialog's search-box footer, on screen exactly while the dialog is
/// still asking for a search term. Its disappearance is what says the job
/// console has replaced it — a marker that holds whether or not the job is
/// still running, unlike the console's own footer, which rewords the moment
/// `rocm logs` exits.
const LOGS_OUTPUT_HEAD: &str = "CLI  Activity 009";
const LOGS_OUTPUT_TAIL: &str = "TUI  Activity 040 needle";
const SCROLL_PAGES: usize = 15;

#[given("recorded command logs with more output than a dialog window can show")]
async fn plant_logs_longer_than_a_dialog(world: &mut E2eWorld) {
    use std::fmt::Write as _;

    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root for the planted logs");
    let logs = root.path().join("data/logs");
    for (source, first, last) in [("cli", 1, 20), ("tui", 21, 40)] {
        let directory = logs.join(source);
        std::fs::create_dir_all(&directory).expect("create fixture directory");
        let mut body = String::new();
        for i in first..=last {
            let suffix = if i == 40 { " needle" } else { "" };
            writeln!(body, "Activity {i:03}{suffix}").expect("fixture line");
        }
        let file_name = if source == "cli" {
            "needle.log"
        } else {
            "e2e-activity.log"
        };
        std::fs::write(directory.join(file_name), body).expect("write logs fixture");
    }
}

#[when("the user shrinks the terminal so the dialog cannot show everything")]
async fn shrink_for_the_dialog(world: &mut E2eWorld) {
    // Deliberately after the dialog is already streaming, not before: a
    // resize is followed by a redraw the harness cannot gate on, so a bare
    // keystroke sent immediately after one can be swallowed. Resizing here
    // leaves only a polling `Then` behind it, and it exercises the more
    // interesting path anyway — the console has to re-measure its viewport
    // and re-pin to the tail at the new geometry.
    session(world)
        .use_overflow_size()
        .unwrap_or_else(|e| panic!("failed to shrink the terminal: {e}"));
}

fn managed_log_path(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("isolated root")
        .path()
        .join("data/services/e2e-mock.log")
}

#[given("the managed model has a saved log line")]
async fn seed_managed_log(world: &mut E2eWorld) {
    std::fs::write(managed_log_path(world), "Service booted\n").expect("seed service log");
}

#[given("the managed model has enough log lines to scroll")]
async fn seed_scrollable_managed_log(world: &mut E2eWorld) {
    use std::fmt::Write as _;

    let mut lines = String::new();
    for n in 1..=100 {
        writeln!(lines, "Older service line {n}").expect("write fixture line");
    }
    lines.push_str("Service booted\n");
    std::fs::write(managed_log_path(world), lines).expect("seed scrollable service log");
}

fn send_logs_mouse(tui: &mut TuiSession, marker: &str, button: u8, release: bool) {
    let screen = tui.screen_text();
    let (row, column) = screen
        .lines()
        .enumerate()
        .find_map(|(row, line)| {
            line.find(marker)
                .map(|byte| (row + 1, line[..byte].chars().count() + 1))
        })
        .unwrap_or_else(|| panic!("could not locate {marker:?} in the Logs view:\n{screen}"));
    tui.send(&format!("\x1b[<{button};{column};{row}M"))
        .expect("send SGR mouse event");
    if release {
        tui.send(&format!("\x1b[<{button};{column};{row}m"))
            .expect("release mouse button");
    }
}

#[when(expr = "the user clicks {string} in Logs")]
async fn click_logs_label(world: &mut E2eWorld, marker: String) {
    send_logs_mouse(session(world), &marker, 0, true);
}

#[when(expr = "the user scrolls up over {string} in Logs")]
async fn scroll_up_over_logs(world: &mut E2eWorld, marker: String) {
    send_logs_mouse(session(world), &marker, 64, false);
}

#[when(expr = "the user scrolls down over {string} in Logs")]
async fn scroll_down_over_logs(world: &mut E2eWorld, marker: String) {
    send_logs_mouse(session(world), &marker, 65, false);
}

#[then("the activity source is selected while the service output stays visible")]
async fn activity_source_is_selected_without_switching_output(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the selected activity source alongside the following service output",
            |screen| {
                screen.contains("▸ ROCm activity")
                    && screen.contains("(Following)")
                    && screen.contains("Service booted")
            },
            default_timeout(),
        )
        .await
        .expect("source wheel changes selection");
}

#[then("the service log shows older lines and following is paused")]
async fn service_older_lines_are_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "older service lines without the tail and a Paused header",
            |screen| {
                screen.contains("(Paused)")
                    && screen.contains("Older service line")
                    && !screen.contains("Service booted")
            },
            default_timeout(),
        )
        .await
        .expect("paused service log");
}

const WARN_LOG_LINE: &str = "[WARN] service warning";
const COPY_LOG_SUFFIX: &str = "off-screen suffix ;";

fn error_log_line() -> String {
    format!(
        "[ERROR] service error {}{COPY_LOG_SUFFIX}",
        "details ".repeat(25)
    )
}

#[given("the managed model has log lines with severity and an off-screen suffix")]
async fn seed_severity_logs(world: &mut E2eWorld) {
    world.command_env.push(("TMUX_PANE", "".into()));
    let contents = format!(
        "[INFO] service info mentions [ERROR] in its message\n\n{WARN_LOG_LINE}\n{}\n",
        error_log_line()
    );
    std::fs::write(managed_log_path(world), contents).expect("seed severity logs");
}

#[given("a CLI lifecycle warning has been saved")]
async fn seed_cli_lifecycle_warning(world: &mut E2eWorld) {
    let root = world.isolated_root.as_ref().expect("isolated root");
    let directory = root.path().join("data/logs");
    std::fs::create_dir_all(&directory).expect("lifecycle log directory");
    std::fs::write(
        directory.join("cli-lifecycle.log"),
        "123 level=warn category=service action=serve_stop service_id=e2e-mock message=fixture lifecycle warning\n",
    ).expect("seed a lifecycle event");
}

#[then("the lifecycle warning has a distinct level color in activity")]
async fn activity_warning_label_has_color(world: &mut E2eWorld) {
    let tui = session(world);
    let message = "fixture lifecycle warning";
    tui.wait_for_screen(message, default_timeout())
        .await
        .expect("activity warning");
    let label = tui.foregrounds_in_rows_with(message, "[WARN]");
    let prose = tui.foregrounds_in_rows_with(message, message);
    assert_eq!(label.len(), 1);
    assert_eq!(prose.len(), 1);
    assert_ne!(label, prose);
}

#[then("only the service severity labels are colored")]
async fn only_log_labels_are_colored(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("service error", default_timeout())
        .await
        .expect("severity logs");
    let info = tui.foregrounds_in_rows_with("service info", "[INFO]");
    let warn = tui.foregrounds_in_rows_with("service warning", "[WARN]");
    let error = tui.foregrounds_in_rows_with("service error", "[ERROR]");
    let prose = tui.foregrounds_in_rows_with("service info", "service info");
    assert_eq!(info.len(), 1);
    assert_eq!(warn.len(), 1);
    assert_eq!(error.len(), 1);
    assert_eq!(prose.len(), 1);
    assert_ne!(info, warn);
    assert_ne!(warn, error);
    assert_ne!(info, error);
    assert_ne!(info, prose);
    assert_ne!(warn, prose);
    assert_ne!(error, prose);
    assert_eq!(
        tui.foregrounds_in_rows_with("service info", "[ERROR]"),
        prose
    );
    assert!(!tui.screen_text().contains(COPY_LOG_SUFFIX));
}

#[when("the user selects a log line with Up")]
async fn log_select_up(world: &mut E2eWorld) {
    session(world).send("\x1b[A").expect("select log line");
}

#[then("the service log is paused with a copy hint")]
async fn service_log_paused_for_copy(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "paused log selection with a copy hint",
            |screen| screen.contains("(Paused)") && screen.contains("Enter copy"),
            default_timeout(),
        )
        .await
        .expect("log selection");
}

#[when("the user presses Enter in the log output")]
async fn log_copy_enter(world: &mut E2eWorld) {
    session(world).send("\r").expect("copy log line");
}

async fn assert_log_clipboard(tui: &mut TuiSession, expected: &str) {
    let deadline = Instant::now() + default_timeout();
    while tui.copied_text() != expected.as_bytes() {
        assert!(
            Instant::now() < deadline,
            "clipboard did not receive the selected line"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tui.wait_for_screen("Copy sent", default_timeout())
        .await
        .expect("clipboard feedback");
}

#[then("the clipboard receives the full error line")]
async fn clipboard_receives_error_log(world: &mut E2eWorld) {
    assert_log_clipboard(session(world), &error_log_line()).await;
}

#[then("the clipboard receives the warning line")]
async fn clipboard_receives_warn_log(world: &mut E2eWorld) {
    assert_log_clipboard(session(world), WARN_LOG_LINE).await;
}

#[then("the empty line leaves the clipboard unchanged")]
async fn clipboard_skips_empty_line(world: &mut E2eWorld) {
    let tui = session(world);
    tui.wait_for_screen("Empty line", default_timeout())
        .await
        .expect("empty line feedback");
    assert_eq!(tui.copied_text(), WARN_LOG_LINE.as_bytes());
}

#[when("the user presses End in the log output")]
async fn log_follow_end(world: &mut E2eWorld) {
    session(world).send("\x1b[F").expect("follow live log");
}

#[then("the service log resumes following")]
async fn log_resumes_following(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "following without a selected log row",
            |screen| {
                screen.contains("(Following)")
                    && !screen.contains("Copy sent")
                    && !screen.contains("Esc clear selection")
            },
            default_timeout(),
        )
        .await
        .expect("live log resumed");
}

const SERVICE_SEARCH_INITIAL: &str = "[INFO] Alpha initial match";
const SERVICE_SEARCH_INITIAL_OTHER: &str = "[WARN] Initial unrelated line";
const SERVICE_SEARCH_LIVE: &str = "[ERROR] New ALPHA match";
const SERVICE_SEARCH_LIVE_OTHER: &str = "[INFO] New unrelated live line";
const SERVICE_SEARCH_LATE: &str = "[INFO] Previously missing term arrived";

#[given("the managed model has matching and nonmatching log lines")]
async fn seed_service_search_logs(world: &mut E2eWorld) {
    world.command_env.push(("TMUX_PANE", "".into()));
    std::fs::write(
        managed_log_path(world),
        format!("{SERVICE_SEARCH_INITIAL}\n{SERVICE_SEARCH_INITIAL_OTHER}\n"),
    )
    .expect("seed service search lines");
}

#[then("the service search fixture lines are visible")]
async fn service_search_fixture_visible(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the service output and both initial lines",
            |screen| {
                screen.contains("(Following)")
                    && screen.contains(SERVICE_SEARCH_INITIAL)
                    && screen.contains(SERVICE_SEARCH_INITIAL_OTHER)
            },
            default_timeout(),
        )
        .await
        .expect("unfiltered service log");
}

#[when(expr = "the user searches service output for {string}")]
async fn search_service_output(world: &mut E2eWorld, query: String) {
    let tui = session(world);
    tui.send("/").expect("open service search");
    tui.wait_for_screen("Search:", default_timeout())
        .await
        .expect("service search field");
    tui.send(&format!("{query}\r"))
        .expect("apply service search");
}

fn contains_only_alpha_service_lines(screen: &str) -> bool {
    screen.contains("Filter: alpha")
        && screen.contains(SERVICE_SEARCH_INITIAL)
        && !screen.contains(SERVICE_SEARCH_INITIAL_OTHER)
        && !screen.contains(SERVICE_SEARCH_LIVE_OTHER)
}

#[then("the live service log shows only matching lines")]
async fn only_matching_service_lines(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "following service output without unrelated lines",
            |screen| screen.contains("(Following)") && contains_only_alpha_service_lines(screen),
            default_timeout(),
        )
        .await
        .expect("service log filtered");
}

#[when("the service writes a matching and a nonmatching log line")]
async fn append_matching_and_nonmatching(world: &mut E2eWorld) {
    append_managed_log_lines(world, &[SERVICE_SEARCH_LIVE, SERVICE_SEARCH_LIVE_OTHER]);
}

#[then("the live service search includes the new matching line")]
async fn live_service_search_has_new_match(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "filtered live service output including the incoming match",
            |screen| {
                screen.contains("(Following)")
                    && contains_only_alpha_service_lines(screen)
                    && screen.contains(SERVICE_SEARCH_LIVE)
            },
            default_timeout(),
        )
        .await
        .expect("service search follows incoming matches");
}

#[then("the clipboard receives the earlier matching service line")]
async fn clipboard_receives_earlier_service_match(world: &mut E2eWorld) {
    assert_log_clipboard(session(world), SERVICE_SEARCH_INITIAL).await;
}

#[then("the service filter remains active after the selection clears")]
async fn service_filter_kept_after_esc(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "filtered service output without a selected line",
            |screen| {
                contains_only_alpha_service_lines(screen)
                    && screen.contains(SERVICE_SEARCH_LIVE)
                    && !screen.contains("Copy sent")
                    && !screen.contains("clear selection")
            },
            default_timeout(),
        )
        .await
        .expect("Escape clears selection first");
}

#[then("clearing the service search restores all lines")]
async fn service_search_restores_all_lines(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "service output with both unrelated lines and both matches",
            |screen| {
                !screen.contains("Filter: alpha")
                    && [
                        SERVICE_SEARCH_LIVE,
                        SERVICE_SEARCH_INITIAL,
                        SERVICE_SEARCH_INITIAL_OTHER,
                        SERVICE_SEARCH_LIVE_OTHER,
                    ]
                    .iter()
                    .all(|line| screen.contains(line))
            },
            default_timeout(),
        )
        .await
        .expect("Escape restores unfiltered output");
}

#[then("the service search has no matches and is still following")]
async fn service_search_no_match(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the empty service search view",
            |screen| {
                screen.contains("Filter: missing")
                    && screen.contains("(Following)")
                    && screen.contains("No matching lines")
                    && !screen.contains(SERVICE_SEARCH_INITIAL)
                    && !screen.contains(SERVICE_SEARCH_LIVE)
            },
            default_timeout(),
        )
        .await
        .expect("no search matches");
}

#[when("the service writes a line containing the missing term")]
async fn append_late_service_match(world: &mut E2eWorld) {
    append_managed_log_lines(world, &[SERVICE_SEARCH_LATE]);
}

#[then("the service search shows the new matching line")]
async fn service_search_matches_late_line(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the match replacing the empty search state",
            |screen| {
                screen.contains("Filter: missing")
                    && screen.contains("(Following)")
                    && screen.contains(SERVICE_SEARCH_LATE)
                    && !screen.contains("No matching lines")
            },
            default_timeout(),
        )
        .await
        .expect("late match");
}

#[when("the user opens the Logs tab with its number key")]
async fn open_logs_tab_with_digit(world: &mut E2eWorld) {
    session(world)
        .send_until("6", "● Logs", default_timeout())
        .await
        .expect("Logs tab");
}

#[then("the Logs tab shows its sources")]
async fn logs_tab_shows_sources(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "Logs is the active tab and displays both sources",
            |screen| {
                screen.contains("● Logs")
                    && screen.contains("Sources")
                    && screen.contains("ROCm activity")
                    && screen.contains("e2e-mock")
            },
            default_timeout(),
        )
        .await
        .expect("Logs tab sources");
}

#[when("the user opens Logs from the Serving actions")]
async fn open_serving_logs(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send_until("3", "● Serving", default_timeout())
        .await
        .expect("Serving view");
    tui.send("gjjjj\r").expect("open the Logs action");
    tui.wait_for_screen_where(
        "Serving opened Logs with the managed service selected",
        |screen| screen.contains("● Logs") && screen.contains("▸ e2e-mock"),
        default_timeout(),
    )
    .await
    .expect("Serving Logs destination");
}

#[when("the user opens the selected service log")]
async fn open_selected_service_log(world: &mut E2eWorld) {
    session(world)
        .send("\x1b[C")
        .expect("open the selected log with Right");
}

#[then("the saved service log line is displayed under a compact header")]
async fn saved_service_log_is_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "a service header and log lines with metadata kept out of the body",
            |screen| {
                screen.contains("● e2e-mock ∙")
                    && screen.contains("(Following)")
                    && screen.contains("i open info")
                    && screen.contains("Service booted")
                    && !screen.contains("Service: e2e-mock")
                    && !screen.contains("Endpoint:")
                    && !screen.contains("Details file:")
                    && !screen.contains("keeps running")
            },
            default_timeout(),
        )
        .await
        .expect("compact service log view");
}

#[when("the user opens the service log info")]
async fn open_service_log_info(world: &mut E2eWorld) {
    session(world).send("i").expect("open service info");
}

#[then("the service info shows its metadata and log locations")]
async fn service_info_shows_metadata(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "service details and paths in the info dialog",
            |screen| {
                [
                    "Service info",
                    "Service: e2e-mock",
                    "Engine:",
                    "Status:",
                    "Endpoint:",
                    "Log locations",
                    "Details file:",
                    "Log file:",
                ]
                .iter()
                .all(|label| screen.contains(label))
            },
            default_timeout(),
        )
        .await
        .expect("service metadata");
}

#[when("the user closes the service log info")]
async fn close_service_log_info(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\x1b").expect("close service info");
    tui.wait_until_gone("Service info", default_timeout())
        .await
        .expect("info dismissed");
}

fn append_managed_log_lines(world: &E2eWorld, lines: &[&str]) {
    use std::io::Write as _;
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(managed_log_path(world))
        .expect("open service log");
    for line in lines {
        writeln!(file, "{line}").expect("append service log line");
    }
}

#[when("the service writes another log line")]
async fn append_service_log(world: &mut E2eWorld) {
    append_managed_log_lines(world, &["New service line"]);
}

#[then("the new service log line appears in the dashboard")]
async fn new_service_log_is_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("New service line", default_timeout())
        .await
        .expect("live service line");
}

#[then("recent activity appears without opening a source")]
#[then("the activity snapshot and its selected source are displayed")]
async fn activity_loads_on_entry(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "the activity snapshot opens with CLI and TUI lines",
            |screen| {
                screen.contains("Recent snapshot")
                    && screen.contains("▸ ROCm activity")
                    && screen.contains("CLI  Activity")
                    && screen.contains(LOGS_OUTPUT_TAIL)
                    && !screen.contains("File locations:")
            },
            default_timeout(),
        )
        .await
        .expect("activity snapshot");
}

#[when("the user searches recent activity for needle")]
async fn search_recent_activity(world: &mut E2eWorld) {
    session(world)
        .send("/needle\r")
        .expect("search the activity snapshot");
}

#[then("only the matching activity line is displayed")]
async fn matching_activity_is_displayed(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "one matching line and the corresponding count",
            |screen| {
                screen.contains("1 match")
                    && screen.contains(LOGS_OUTPUT_TAIL)
                    && !screen.contains("CLI  Activity")
            },
            default_timeout(),
        )
        .await
        .expect("filtered activity");
}

#[when("the user opens the activity log info")]
async fn open_activity_log_info(world: &mut E2eWorld) {
    session(world).send("i").expect("open activity info");
}

#[then("activity info shows the query, sample size, and locations")]
async fn activity_info_shows_scope(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "activity search scope and real source paths",
            |screen| {
                [
                    "Activity info",
                    "Search: needle",
                    "Matches: 1 of",
                    "loaded lines",
                    "Log locations",
                    "cli-lifecycle.log",
                    "logs/cli",
                    "logs/tui",
                ]
                .iter()
                .all(|label| screen.contains(label))
            },
            default_timeout(),
        )
        .await
        .expect("activity info");
}

#[when("the user closes the activity log info and presses Escape again")]
async fn close_activity_info_and_clear_search(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\x1b").expect("close activity info");
    tui.wait_until_gone("Activity info", default_timeout())
        .await
        .expect("info closed");
    tui.send("\x1b").expect("clear filter");
}

#[then("the unfiltered activity snapshot returns")]
async fn activity_search_is_cleared(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen_where(
            "activity is unfiltered and Escape now goes to sources",
            |screen| {
                screen.contains("Recent snapshot")
                    && screen.contains("CLI  Activity")
                    && screen.contains("/ search · Esc sources")
                    && !screen.contains("Esc clear search")
            },
            default_timeout(),
        )
        .await
        .expect("search cleared");
}

#[given("the dashboard uses colored output")]
async fn dashboard_uses_colored_output(world: &mut E2eWorld) {
    world.command_env.push(("NO_COLOR", "".into()));
}

#[when("the user presses Escape again and moves down a source")]
async fn focus_activity_sources(world: &mut E2eWorld) {
    let tui = session(world);
    let source_border = |tui: &TuiSession| tui.foregrounds_in_rows_with("Sources", "╮Sources╭");
    let output_border =
        |tui: &TuiSession| tui.foregrounds_in_rows_with("Recent snapshot", "╮ROCm activity");
    let inactive = source_border(tui);
    let focused = output_border(tui);
    assert_eq!(inactive.len(), 1, "Sources is a border title");
    assert_eq!(focused.len(), 1, "activity header is a border title");
    assert_ne!(
        inactive, focused,
        "output is highlighted after clearing search"
    );
    tui.send("\x1b").expect("focus sources");
    let deadline = Instant::now() + default_timeout();
    while source_border(tui) != focused || output_border(tui) != inactive {
        assert!(
            Instant::now() < deadline,
            "second Escape must move the highlight to Sources"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tui.send("\x1b[B").expect("move selection down");
}

#[when("the user presses Down in Sources")]
async fn press_down_in_sources(world: &mut E2eWorld) {
    session(world).send("\x1b[B").expect("move down in Sources");
}

#[when("the user presses Up in Sources")]
async fn press_up_in_sources(world: &mut E2eWorld) {
    session(world).send("\x1b[A").expect("move up in Sources");
}

#[then("the managed service is selected in Sources")]
async fn next_log_source_is_selected(world: &mut E2eWorld) {
    session(world)
        .wait_for_screen("▸ e2e-mock", default_timeout())
        .await
        .expect("service selected");
}

#[when("the user opens the logs dialog")]
async fn open_logs_dialog(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("l").expect("open Logs from Observe");
    tui.wait_for_screen("Recent snapshot", default_timeout())
        .await
        .expect("automatic activity snapshot");
}

#[then("the dialog is showing the end of the output rather than its beginning")]
async fn dialog_shows_the_end_of_the_output(world: &mut E2eWorld) {
    let tui = session(world);
    // Wait for the last fixture row before checking that the first is offscreen.
    tui.wait_for_screen_where(
        "the dialog shows the last line of its job's output",
        |screen| screen.contains(LOGS_OUTPUT_TAIL),
        default_timeout(),
    )
    .await
    .unwrap_or_else(|e| {
        panic!(
            "the dialog never showed the end of its job's output, so it is \
             still parked where it opened: {e}"
        )
    });
    let screen = tui.screen_text();
    assert!(
        !screen.contains(LOGS_OUTPUT_HEAD),
        "the dialog is showing the start of the output as well as the end, so \
         it has not moved:\n{screen}"
    );
}

#[when("the user scrolls the dialog back to the beginning")]
async fn scroll_the_dialog_back(world: &mut E2eWorld) {
    // A fixed burst of PgUp, with no assertion in it. `send_until` is the
    // obvious tool and is wrong here: it returns only once its marker is on
    // screen, so driving on the marker the following `Then` reads makes that
    // assertion true by construction — `tui_driver`'s own docs call a step
    // that re-waits on an already-awaited marker "a silent no-op, not a
    // barrier". Leaving the waiting to the `Then` is what lets it fail.
    let tui = session(world);
    for _ in 0..SCROLL_PAGES {
        tui.send("\x1b[5~")
            .unwrap_or_else(|e| panic!("failed to scroll the dialog back: {e}"));
    }
}

#[then("the dialog is showing the beginning of the output")]
async fn dialog_shows_the_beginning_of_the_output(world: &mut E2eWorld) {
    // Polls rather than reading once, symmetric with its sibling below: the
    // keystrokes before it are raw writes that confirm nothing, so a single
    // synchronous read races the redraw they provoke. The failure that would
    // cause is a false alarm rather than a false pass, but a scenario that
    // goes red on a loaded runner is one people learn to re-run.
    session(world)
        .wait_for_screen(LOGS_OUTPUT_HEAD, default_timeout())
        .await
        .unwrap_or_else(|e| {
            panic!("the dialog should have stayed where the reader scrolled it: {e}")
        });
}

#[when("the user scrolls the dialog to the end")]
async fn scroll_the_dialog_to_the_end(world: &mut E2eWorld) {
    // A fixed burst of PgDn, with no assertion in the loop condition, for the
    // same reason as the scroll-back step above.
    let tui = session(world);
    for _ in 0..SCROLL_PAGES {
        tui.send("\x1b[6~")
            .unwrap_or_else(|e| panic!("failed to scroll the dialog down: {e}"));
    }
}
