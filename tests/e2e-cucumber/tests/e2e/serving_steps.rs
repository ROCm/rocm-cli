// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cucumber::{given, then, when};

use crate::E2eWorld;
use crate::e2e::tui_driver::{TuiSession, default_timeout};
use e2e_cucumber::device_memory::{
    DeviceMemory, DrainWait, MIN_PROBE_BUDGET, Pool, Probe, bounded_stdout, describe_verdict,
    judge, parse_amd_smi_vram, parse_rocm_smi_csv_pool, probe_budget, sample_device_memory,
    sample_is_truncated,
};
use e2e_cucumber::mock_server::{MockServer, ServiceRecordOptions, write_service_record_with};
use e2e_cucumber::port_block::PortBlock;
use e2e_cucumber::serve_log::{
    ServeAttempt, archive_service_log, engine_from_serve_args, reported_endpoint, reported_engine,
    serve_attempt_report, service_log_tail,
};
use e2e_cucumber::serve_plan::{ServeRun, resolved_model};

/// Model id of the live managed service the reuse scenarios plant.
///
/// Distinct from every other e2e serve model so its service records can never
/// collide with another scenario's.
const LIVE_REUSE_MODEL: &str = "e2e/reuse-model";

/// How long to wait for an interactive (PTY) serve summary to render and exit.
///
/// Routed through the suite-wide [`default_timeout`] rather than a fixed literal
/// so an operator can raise it with `E2E_TUI_TIMEOUT_SECS` on a contended
/// self-hosted lane without a code change — the same reason every other PTY wait
/// uses it.
fn interactive_summary_timeout() -> Duration {
    default_timeout()
}
/// Model id of the live managed service planted by
/// `@id:serve-unrelated-live-service-still-fails-fast`.
///
/// Must not be relatable to [`LEMONADE_SERVE_TARGET`] by the CLI's lenient
/// service-name matcher (case-insensitive equality, or either name containing
/// the other once extensions are stripped) — otherwise the pre-gate would open
/// on a legitimate match and the scenario would stop testing the model keying.
const UNRELATED_LIVE_MODEL: &str = "e2e/unrelated-live-model";
/// The GGUF model the Lemonade-pinned serve steps request. Same checkpoint
/// `serve-lemonade-preparation-recovery` uses, so no new download is implied on
/// any lane that ever does reach a real install — which is also why
/// [`REUSE_REFUSAL_MODEL`] picked it, so this aliases that constant rather than
/// repeating the literal.
const LEMONADE_SERVE_TARGET: &str = REUSE_REFUSAL_MODEL;
/// Model id for the fabricated-launch scenarios: those that serve through a
/// stand-in engine (one that exits, writes an OOM log, or answers from a mock
/// server) rather than a real model. Kept distinct from every other e2e serve
/// model so their service records can never collide with another scenario's.
const OOM_LAUNCH_MODEL: &str = "e2e/oom-launch-model";
/// How long to wait for a freshly served model's endpoint to become ready.
///
/// On real GPU hardware the first serve of a model downloads its weights and
/// loads them onto the device before `/v1/models` responds, which can far exceed
/// a minute for a multi-billion-parameter model on a cold cache (the built-in
/// catalog now resolves `qwen2.5` to a 4B GGUF). Default high; override with
/// `E2E_SERVE_TIMEOUT_SECS` for slower hardware or a warm-cache local run.
fn serve_timeout_secs() -> u64 {
    std::env::var("E2E_SERVE_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600)
}

/// Serve-readiness timeout for a scenario: a per-scenario override set by the
/// `before` hook takes precedence over the global `E2E_SERVE_TIMEOUT_SECS` /
/// default. The override is an `expectations.toml` xfail `serve_timeout_secs`
/// (shorten a known-bug serve so it fails fast), else a `@serve-timeout:<secs>`
/// tag (lengthen a genuinely slow serve, e.g. a large model).
pub(crate) fn serve_timeout_for(world: &E2eWorld) -> u64 {
    world
        .serve_timeout_override
        .unwrap_or_else(serve_timeout_secs)
}

/// Wait for `<endpoint>/models` to return 200. When `expect_model` is given,
/// wait until that model appears in the listing as loaded (see
/// [`e2e_cucumber::model_listing::listing_has_loaded_model`]) — not merely any
/// 200, and not merely a name the listing mentions. This defends against a leaked
/// serve from a prior scenario still answering on the shared serve port:
/// scenarios run in isolated data dirs, so scenario A's `rocm` has no record of
/// scenario B's managed service and can't stop it; a plain 200 check would then
/// proceed against the WRONG model. A Lemonade router also lists models it has
/// registered but not loaded, so a name match alone can pass while the router
/// still answers `model_not_loaded` for the model. Wait for the expected model
/// to be loaded, which a router's `/v1/health` confirms (see
/// [`e2e_cucumber::model_listing::health_confirms_loaded`]), so the readiness
/// signal reflects this scenario's serve.
pub(crate) async fn model_is_ready(
    models_url: &str,
    expect_model: Option<&str>,
    timeout_secs: u64,
) -> bool {
    model_is_ready_with_key(models_url, expect_model, timeout_secs, None).await
}

/// [`model_is_ready`] against an endpoint protected by `api_key`, which a
/// keyless listing would only ever see refused.
async fn model_is_ready_with_key(
    models_url: &str,
    expect_model: Option<&str>,
    timeout_secs: u64,
    api_key: Option<&str>,
) -> bool {
    let client = reqwest::Client::new();
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    while Instant::now() < deadline {
        let mut request = client.get(models_url);
        if let Some(key) = api_key {
            request = request.bearer_auth(key);
        }
        if let Ok(resp) = request.send().await
            && resp.status().is_success()
        {
            match expect_model {
                None => return true,
                Some(model) => {
                    if let Ok(body) = resp.text().await
                        && e2e_cucumber::model_listing::listing_has_loaded_model(&body, model)
                        && e2e_cucumber::model_listing::health_confirms_loaded(
                            &client, models_url, model, api_key,
                        )
                        .await
                    {
                        return true;
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    false
}

/// The OpenAI-compatible base URL every GPU serve scenario serves on (see
/// [`serve_port`]), and the model listing readiness is judged by.
static SERVE_BASE_URL: LazyLock<String> =
    LazyLock::new(|| format!("http://127.0.0.1:{}/v1", serve_port()));
static MODELS_URL: LazyLock<String> =
    LazyLock::new(|| format!("http://127.0.0.1:{}/v1/models", serve_port()));

/// The OpenAI-compatible base URL a serve printed for itself, in either
/// rendering [`reported_endpoint`] reads, or [`SERVE_BASE_URL`] when nothing
/// usable was printed.
///
/// That is the case for a launch that failed before reporting an endpoint, and
/// for any output that carries no endpoint row at all. A caller that holds a
/// serve's interactive summary screen does not take the fallback silently: see
/// [`serve_exits_and_endpoint_lists_model`].
fn served_base_url(output: &str) -> String {
    reported_endpoint(output).map_or_else(|| SERVE_BASE_URL.to_string(), str::to_owned)
}

/// The model listing under [`served_base_url`].
fn served_models_url(stdout: &str) -> String {
    format!("{}/models", served_base_url(stdout))
}

/// The one-line verdict on a `--managed` serve that launched cleanly and then
/// never produced a usable endpoint.
///
/// Says "exited 0" out loud because that is the whole difficulty of this failure:
/// nothing in the exit status, and nothing the CLI printed, distinguishes it from
/// a healthy serve — the evidence sections below it are the only account there is.
fn stall_headline(
    invocation: &str,
    models_url: &str,
    ready_substr: &str,
    timeout_secs: u64,
) -> String {
    format!(
        "{invocation} exited 0, but {models_url} never served `{ready_substr}` within \
         {timeout_secs}s — the launch reported success and the engine then failed on its own"
    )
}

/// Everything a serve attempt left behind, gathered and rendered for a panic.
///
/// The ORDER here is the load-bearing part, and it is why this is one function
/// rather than three calls at each site: the log must be read and copied out
/// while the service still owns it, because stopping the service both changes
/// what the log's last lines say and is the step most likely to fail outright.
/// For Lemonade the backend inventory is read before the stop too, and the
/// `llama-server` probes, which execute a backend binary, run only after it so
/// they cannot contend with the still-running router.
///
/// Mirrors what [`setup_gpu_model`] has always collected, so a stalled serve
/// reports the same evidence wherever it happens.
async fn serve_failure_evidence(
    world: &mut E2eWorld,
    engine: Option<&str>,
    headline: &str,
    device_state: &str,
    stdout: &str,
    stderr: &str,
) -> String {
    // First, before the stop below changes what is running: a port or device the
    // engine could not get is held by something that is gone once it is stopped.
    let host_state_at_failure = e2e_cucumber::host_state::capture_async()
        .await
        .render("at failure");
    let log_tail = service_log_tail(stdout);
    // Copy the whole log into the results directory before the scenario's
    // TempDir takes it: the tail below is enough to triage most stalls, but not
    // one whose cause is in the engine's startup banner (see `archive_service_log`).
    let archived_log = archive_service_log(
        stdout,
        &crate::results_path(),
        world.current_scenario.as_deref().unwrap_or("scenario"),
    );
    // The stop sits inside this call because its position relative to the
    // backend probes is the point: see `backend_evidence_around_stop`.
    let app_paths = world.isolated_root.is_some().then(|| world.app_paths());
    let isolated_root = world
        .isolated_root
        .as_ref()
        .map(|root| root.path().to_owned());
    let stop_env = world.isolate_env();
    let (stop_status, backend_evidence) =
        e2e_cucumber::lemonade_diagnostics::backend_evidence_around_stop(
            move || {
                app_paths
                    .map(|paths| paths.engine_install_manifest_path("lemonade"))
                    .ok_or_else(|| "the scenario has no isolated root".to_owned())
            },
            engine,
            move || stop_services_in(isolated_root.as_deref(), &stop_env),
        )
        .await;
    serve_attempt_report(&ServeAttempt {
        headline,
        device_state,
        host_state_at_failure: &host_state_at_failure,
        stdout,
        stderr,
        log_tail: &log_tail,
        archived_log: &archived_log,
        stop_status: &stop_status,
        backend_evidence: backend_evidence.as_deref(),
    })
}

/// The service log, router health and process state for a step that fails after
/// the serve was already launched (see [`crate::chat_failure_report`]), or a
/// note saying why there is none when the scenario recorded no endpoint.
async fn service_evidence(
    endpoint: Option<String>,
    (services_dir, scenario): (std::path::PathBuf, String),
) -> String {
    match endpoint {
        Some(endpoint) => crate::chat_failure_report(&services_dir, &scenario, &endpoint).await,
        None => "(no endpoint recorded, so no service evidence)".to_owned(),
    }
}

/// Launch a managed serve and wait until the endpoint really serves it, failing
/// with the full evidence bundle if it does not.
///
/// Replaces the `run_rocm_ok` + readiness-poll pair the serve preconditions used
/// to open with. That pair cannot describe the failure this exists for: with
/// `--managed`, `rocm serve` returns once the supervisor is launched, so an
/// engine that dies afterwards exits **0** and the poll times out with nothing
/// attached — the CLI's output, the engine's log and the device state were all
/// dropped before the panic, which is why #260 could not be root-caused from a
/// CI artifact. A non-zero exit is reported the same way rather than through
/// `run_rocm_ok`, since the engine log explains those launches too.
///
/// Returns the serve command's stdout, for a scenario that checks what it printed.
async fn serve_and_wait(
    world: &mut E2eWorld,
    args: &[&str],
    model: &str,
    ready_substr: &str,
) -> String {
    serve_and_wait_with_key(world, args, model, ready_substr, None).await
}

/// [`serve_and_wait`], protecting the endpoint with `api_key` when one is
/// given: `--require-api-key` is appended and the key travels in
/// `ROCM_SERVE_API_KEY`, never argv, which is recorded verbatim in the
/// uploaded `results/commands.jsonl`.
async fn serve_and_wait_with_key(
    world: &mut E2eWorld,
    args: &[&str],
    model: &str,
    ready_substr: &str,
    api_key: Option<&str>,
) -> String {
    let timeout_secs = serve_timeout_for(world);
    let device_state = ensure_serve_port_free().await;
    // The key goes through `ROCM_SERVE_API_KEY`, as `rocm serve --help`
    // advises, not `--api-key`: argv is recorded verbatim in the uploaded
    // `results/commands.jsonl`.
    let mut args = args.to_vec();
    let mut envs = Vec::new();
    if let Some(key) = api_key {
        args.push("--require-api-key");
        envs.push(("ROCM_SERVE_API_KEY", key));
    }
    let args = args.as_slice();
    // Bounded: a `rocm serve` that never returns must fail this scenario, not
    // stall the lane until the job is cancelled. The bound is the readiness
    // timeout plus a margin, so a slow cold start fails through the CLI's own
    // diagnostic rather than a harness kill; readiness polling keeps the plain
    // timeout.
    let (stdout, stderr, rc) = crate::run_rocm_bounded_with_env(
        world,
        args,
        &envs,
        e2e_cucumber::serve_log::serve_cli_budget(timeout_secs),
    );
    let models_url = served_models_url(&stdout);
    if rc == 0
        && model_is_ready_with_key(&models_url, Some(ready_substr), timeout_secs, api_key).await
    {
        world.endpoint = Some(served_base_url(&stdout));
        world.model_name = Some(model.to_string());
        world.serve_summary = Some(stdout.clone());
        return stdout;
    }
    let invocation = format!("`rocm {}`", args.join(" "));
    let headline = if rc == 0 {
        stall_headline(&invocation, &models_url, ready_substr, timeout_secs)
    } else {
        format!("{invocation} failed (rc={rc})")
    };
    panic!(
        "{}",
        serve_failure_evidence(
            world,
            engine_from_serve_args(args).or_else(|| reported_engine(&stdout)),
            &headline,
            &device_state,
            &stdout,
            &stderr,
        )
        .await
    );
}

/// The shared port every GPU serve scenario uses: the first port of this lane's
/// block (see [`PortBlock`]), 11435 when the lane has none. Because scenarios run in
/// isolated data dirs on one serial GPU box, a serve from a prior scenario can
/// still hold this port (and GPU memory) when the next starts — its managed
/// service lives in a different isolated dir, so this scenario's `rocm` can't
/// stop it. Left unchecked, servers accumulate and oversubscribe the GPU until
/// the job times out.
fn serve_port() -> u16 {
    PortBlock::current().serve_port()
}

/// The port an automatic serve takes when [`serve_port`] is held: the block's
/// second port, the one the CLI's scan reaches next (see
/// [`PortBlock::scan_range_env`], which `E2eWorld::isolate_env` hands every `rocm`).
fn adjacent_port() -> u16 {
    PortBlock::current().adjacent_port()
}

/// The ports freed before a serve (see [`PortBlock::cleanup_ports`]): every port of
/// the lane's block, or 11435 and 8001 where the lane has none.
///
/// The CLI auto-starts its built-in local assistant (lemonade Qwen3-4B)
/// independently of any scenario, as an automatic `rocm serve`, so it sits on
/// whichever port the scan gave it. On Instinct it falls back to a Vulkan
/// llama-server that pins a GPU core, starving the vLLM serves the
/// scenarios actually test until they exceed the job timeout. No scenario needs the
/// built-in assistant, so with a block it is freed wherever the scan put it, and
/// the list never leaves the block, so freeing it never kills a listener that
/// belongs to another lane on the same host. Without a block only 11435 and 8001
/// are freed, as they always were, though the scan can place the assistant anywhere
/// in 11435-11535.
fn cleanup_ports() -> Vec<u16> {
    PortBlock::current().cleanup_ports()
}

/// Wait for loopback `port` to be both unanswered and bindable, killing the
/// listeners on `kill_ports` between polls. `None` once it is usable, else a note
/// naming what was wrong and who holds the port.
///
/// Waits longer than Linux's 60 s TIME_WAIT. Observed locally with `lemond`
/// 2026.44.1 and 2026.45.3: after a request it closed first and a SIGKILL,
/// `ss -tan` showed a TIME-WAIT socket on the port with no process behind
/// it, connects were refused (so a connect-only check called the port
/// free), `bind` failed with EADDRINUSE even with SO_REUSEADDR, and
/// `fuser`/`lsof` listed nothing. The likely mechanism, not checked in
/// `lemond` itself, is that the TIME_WAIT bucket inherits the dead
/// listener's lack of SO_REUSEADDR. A refused connect alone proves only that
/// nothing listens, so require a successful bind as well.
///
/// The CLI's `rocm services restart` waits for the same state, for
/// `rocm_core::LINGERING_SOCKET_WAIT` (75 s), before it refuses the port.
async fn wait_for_port_usable_killing(port: u16, kill_ports: &[u16]) -> Option<String> {
    e2e_cucumber::serve_log::wait_for_port_usable(
        port,
        Duration::from_secs(90),
        Duration::from_secs(2),
        || async {
            // TcpStream connect succeeds only while something listens.
            let refused = tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .is_err();
            (refused, e2e_cucumber::serve_log::port_is_bindable(port))
        },
        || kill_listeners(kill_ports),
    )
    .await
}

/// Kill the listeners on each of `ports` (bounded and off the async worker, see
/// [`e2e_cucumber::serve_log::kill_listeners_on_port_async`]), printing a note
/// for any kill that could not run or had to be cut off. The kills run
/// concurrently, so the whole call stays within one kill's bound however many
/// ports a block holds; `wait_for_port_usable` checks its budget only between
/// retries, so a sequential loop over a 20-port block could overrun it.
async fn kill_listeners(ports: &[u16]) {
    futures::future::join_all(ports.iter().map(|&port| async move {
        if let Some(note) = e2e_cucumber::serve_log::kill_listeners_on_port_async(port).await {
            eprintln!("listener kill for port {port}: {note}");
        }
    }))
    .await;
}

/// Best-effort: ensure the shared serve port is free before starting a new
/// serve, so a leaked server from a prior scenario can't linger on the GPU.
/// Polls until nothing answers on the port and a loopback `bind` on it succeeds
/// (bounded), killing any listener.
///
/// Returns a description of what the next serve starts on: a line on the device
/// state (see [`wait_for_free_vram`]), a note naming the port's holder when the
/// port never became usable, and the listeners and engine processes still present
/// once the port is free ([`e2e_cucumber::host_state`]). Callers that only need
/// the reset can ignore it; a serve that then fails to become ready reports it,
/// because "the previous engine had not released the GPU yet" is otherwise
/// invisible in the log.
async fn ensure_serve_port_free() -> String {
    // Always kill any listener on the shared serve port, and on the rest of the
    // lane's block (`cleanup_ports`) — NOT just one that already
    // answers /v1/models. A prior scenario's vLLM that is still LOADING holds the
    // port and GPU memory without yet serving /v1/models; if we only checked HTTP
    // readiness we'd start a second server, overcommit GPU memory (each claims
    // vLLM's default fraction of the device), and the collision crashes a server
    // → the next chat POST fails with
    // "error sending request". Killing by port (fuser/lsof) catches the starting
    // server too. Best-effort; then wait for the socket to actually close.
    // Also kill the CLI's auto-started lemonade assistant — it hogs a GPU core on
    // Vulkan (EAI-7052) and starves the vLLM serve under test; no scenario needs it.
    let cleanup = cleanup_ports();
    kill_listeners(&cleanup).await;
    let port_note = wait_for_port_usable_killing(serve_port(), &cleanup).await;
    if let Some(note) = &port_note {
        eprintln!("{note}");
    }
    // The port closing does NOT mean the prior serve's VRAM is back: a killed
    // vLLM releases ~tens of GiB of device memory only as the process fully
    // exits, which lags the socket close. The next `rocm serve` reads free VRAM
    // at startup and demands vLLM's `gpu-memory-utilization` fraction of the
    // TOTAL (rocm-cli passes no value, so vLLM's own default applies) — after a
    // large model (e.g. 27B ~54 GiB) the residue can drop free memory below that
    // request, so the next serve dies with "Free memory ... less than desired GPU
    // memory utilization" (engine core init failed). Wait for the device to
    // actually drain before returning.
    let device_state = wait_for_free_vram().await;
    // Taken last, so it shows what is still there after the kills and the waits
    // above. A serve that fails for a port or a device it did not get reports
    // this next to the same listing taken at the failure.
    let host_state = e2e_cucumber::host_state::capture_async()
        .await
        .render("before launch");
    match port_note {
        None => format!("{device_state}\n{host_state}"),
        Some(note) => format!("{device_state}\n{note}\n{host_state}"),
    }
}

/// How long to wait for a stopped engine to hand its device memory back.
const VRAM_DRAIN_DEADLINE: Duration = Duration::from_mins(2);

/// Pause between two samples of the device.
const DRAIN_POLL_INTERVAL: Duration = Duration::from_secs(3);

/// Best-effort: wait until the pool the engine allocates from reports enough
/// free memory (see [`select_drain_target`]: VRAM on a discrete card, GTT on an
/// APU whose VRAM is only a BIOS carveout), so a just-killed serve's memory is
/// actually reclaimed before the next serve starts. Queries `amd-smi` then
/// `rocm-smi`; if neither is present (mock/local, no ROCm), returns immediately
/// so non-GPU runs are unaffected.
///
/// The wait is bounded and best-effort: on timeout the serve still starts,
/// because a stale reading must not turn a slow drain into a hard failure. The
/// returned line records what happened — an undrained device is the single most
/// likely reason the serve that follows never becomes ready, and without it the
/// failure looks identical to a genuinely broken serve. A tool that is installed
/// but never produces a reading is given up on after a few samples
/// (`UNREAD_SAMPLES_BEFORE_GIVING_UP`) and reported as unreadable, not as
/// undrained; the decisions and the wording live in `DrainWait` and
/// `describe_verdict`, where they are tested.
async fn wait_for_free_vram() -> String {
    // Started before the first probe so that probe counts against the wait.
    let started = Instant::now();
    let deadline = started + VRAM_DRAIN_DEADLINE;
    let mut wait = DrainWait::default();
    loop {
        // Every probe is held to the time left, so the wait ends at its deadline
        // rather than a few probe timeouts after it. A sample started with less
        // than a full probe timeout left is `truncated`: if it gives no reading
        // that is the deadline's doing, not the tool's, and is not counted.
        let truncated = sample_is_truncated(Instant::now(), deadline);
        let sample = judge(probe_device_memory(deadline).await);
        if let Some(verdict) = wait.observe_truncated(sample, truncated) {
            return describe_verdict(verdict, started.elapsed().as_secs());
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left < MIN_PROBE_BUDGET {
            return describe_verdict(wait.timed_out(), started.elapsed().as_secs());
        }
        tokio::time::sleep(left.min(DRAIN_POLL_INTERVAL)).await;
        if deadline.saturating_duration_since(Instant::now()) < MIN_PROBE_BUDGET {
            return describe_verdict(wait.timed_out(), started.elapsed().as_secs());
        }
    }
}

/// Device memory for GPU 0 off the async worker: VRAM via `amd-smi` (then
/// `rocm-smi`), plus the GTT pool from `rocm-smi` where the host needs it (see
/// [`sample_device_memory`] for when GTT is read and what a failed read means).
/// `amd-smi` is not asked for GTT: its output has no field this harness has been
/// checked against, whereas the preflight step already reads `rocm-smi`'s GTT
/// rows on these hosts. It runs subprocesses, each bounded by `probe_budget` (at
/// most the probe timeout, never past `deadline`), so the blocking thread it
/// occupies is released.
async fn probe_device_memory(deadline: Instant) -> Probe<DeviceMemory> {
    tokio::task::spawn_blocking(move || {
        sample_device_memory(|| vram_pool(deadline), || gtt_pool(deadline))
    })
    .await
    .unwrap_or(Probe::Unreadable)
}

/// GTT for GPU 0, via `rocm-smi`. The command is named in the report when its
/// output is not understood, so the first run on a host shows the CSV header the
/// column names were meant to match.
///
/// What is and is not checked: `gpu-preflight.sh` matches the labels
/// `GTT Total Memory` and `GTT Total Used Memory` in `rocm-smi`'s plain-text
/// `--showmeminfo vram gtt` output, so those labels are known to exist there.
/// That `--showmeminfo gtt --csv` uses the same words as its column headers is
/// not checked against real output; it is assumed by analogy with the VRAM CSV.
/// Warning lines before the header are skipped (see [`parse_rocm_smi_csv_pool`]).
fn gtt_pool(deadline: Instant) -> Probe<Pool> {
    use std::process::Command;
    let mut command = Command::new("rocm-smi");
    command.args(["--showmeminfo", "gtt", "--csv"]);
    bounded_stdout(command, probe_budget(Instant::now(), deadline))
        .parse_text("rocm-smi --showmeminfo gtt --csv", |text| {
            parse_rocm_smi_csv_pool(text, "GTT Total Memory", "GTT Total Used Memory")
        })
}

/// Device VRAM for GPU 0, via `amd-smi` (then `rocm-smi`).
fn vram_pool(deadline: Instant) -> Probe<Pool> {
    use std::process::Command;
    // amd-smi: lines like "        TOTAL_VRAM: 196592 MB" / "FREE_VRAM: 196309 MB".
    let amd_smi = || {
        let mut command = Command::new("amd-smi");
        command.args(["metric", "-m"]);
        bounded_stdout(command, probe_budget(Instant::now(), deadline))
            .parse_text("amd-smi metric -m", parse_amd_smi_vram)
    };
    // rocm-smi fallback: `--showmeminfo vram --csv` → vram total/used per card.
    let rocm_smi = || {
        let mut command = Command::new("rocm-smi");
        command.args(["--showmeminfo", "vram", "--csv"]);
        // CSV columns include "VRAM Total Memory (B)" and "VRAM Total Used Memory (B)".
        bounded_stdout(command, probe_budget(Instant::now(), deadline))
            .parse_text("rocm-smi --showmeminfo vram --csv", |text| {
                parse_rocm_smi_csv_pool(text, "Total Memory", "Total Used Memory")
            })
    };
    amd_smi().or_else(rocm_smi)
}

// ── Given ──────────────────────────────────────────────────────────

#[given("a model is being served on the default port")]
async fn setup_mock_default_port(world: &mut E2eWorld) {
    let mock = MockServer::start("TestModel/E2E-1B").await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some("TestModel/E2E-1B".to_string());
    world.mock = Some(mock);
}

#[given("a model is being served on a non-default port")]
async fn setup_mock_custom_port(world: &mut E2eWorld) {
    let mock = MockServer::start("TestModel/E2E-1B").await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some("TestModel/E2E-1B".to_string());
    world.mock = Some(mock);
}

#[given("the default serve port is occupied")]
async fn occupy_default_serve_port(world: &mut E2eWorld) {
    let _ = ensure_serve_port_free().await;
    // A stale listener from a prior scenario (not just an unrelated process)
    // is the realistic way this probe finds the next port taken; clear it the
    // same way `ensure_serve_port_free` clears the default port (kill, then wait
    // for a successful bind, which also rides out a lingering TIME_WAIT socket)
    // instead of panicking the whole run over leftover state.
    kill_listeners(&[adjacent_port()]).await;
    if let Some(note) = wait_for_port_usable_killing(adjacent_port(), &[adjacent_port()]).await {
        panic!("the next automatic port must be free before this scenario starts: {note}");
    }
    world.automatic_port_guard = Some(
        std::net::TcpListener::bind(("127.0.0.1", serve_port()))
            .expect("failed to occupy the default serve port"),
    );
}

/// Plant a live managed-service record on the default serve port, backed by a
/// real mock listener on that exact port.
///
/// `ServiceRecordOptions::default()`'s `supervisor_pid: 0` means the CLI's
/// liveness refresh finds no tracked pid to check; without a real listener
/// behind the record, the endpoint probe would then come back `Unreachable`
/// and the record gets demoted to `"stopped"` *before* the explicit-port
/// collision check ever sees it (`refresh_managed_service_runtime_liveness`
/// in `apps/rocm/src/managed_service_status.rs`). Backing the record with a `MockServer` on
/// `serve_port()` makes `/v1/models` list `other-model`, so the probe reports
/// `Listing`/`Serving` and the record is left `"ready"` instead — the
/// scenario needs the collision detected, so the port has to be reserved for
/// real, not just on paper. `supervisor_pid: 0` still keeps this safe for the
/// World's teardown, which runs `rocm services stop <id> --yes` on every
/// record left in the isolated tree: a real PID here would point that stop at
/// the test process itself (see `plant_unauthenticated_lemonade_service`'s
/// doc comment for the same hazard).
#[given("another managed service already reserves the default serve port")]
async fn reserve_default_serve_port(world: &mut E2eWorld) {
    ensure_serve_port_free().await;
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let services = root.path().join("data").join("services");
    let mock = MockServer::start_on_port("other-model", serve_port()).await;
    write_service_record_with(
        &services,
        "other-model",
        serve_port(),
        ServiceRecordOptions::default(),
    );
    world.mock = Some(mock);
}

/// The (model, engine, ready-substring) this host should serve for an
/// engine-agnostic "serve a real model" precondition.
///
/// The behaviour these preconditions set up — serve a model, then chat/infer —
/// is not vLLM-specific, so the concrete model+engine follows the host's
/// effective serve engine: a safetensors model on vLLM (Instinct), a GGUF model
/// on lemonade (Strix Halo / native Windows). This mirrors the two dedicated
/// single-engine steps (`setup_gpu_model`'s old vLLM body and
/// `setup_lemonade_model`), but lets a scenario tagged only `@requires-gpu` run
/// on whichever engine the platform actually uses.
///
/// The model-size policy is on [`e2e_cucumber::capability::serve_target`].
///
/// This is UNPINNED: it follows the host's default engine and ignores a
/// scenario's `@requires-engine` pin. It must not back a step that a scenario
/// tagged `@requires-engine` reaches, or that scenario serves the host's engine
/// instead of the one it is about; such a precondition uses
/// [`scenario_serve_target`].
fn host_serve_target() -> (&'static str, &'static str, &'static str) {
    serve_target_tuple(&e2e_cucumber::capability::host_capability().effective_serve_engine)
}

/// [`host_serve_target`] for the scenario now running: the engine it pins with
/// `@requires-engine` (resolved onto the World by the `before` hook) wins over
/// the host's default, so a vLLM scenario never serves lemonade.
fn scenario_serve_target(world: &E2eWorld) -> (&'static str, &'static str, &'static str) {
    serve_target_tuple(&world.serve_engine)
}

fn serve_target_tuple(engine: &str) -> (&'static str, &'static str, &'static str) {
    let target = e2e_cucumber::capability::serve_target(engine);
    (target.model, target.engine, target.ready_substr)
}

/// The model the default-engine (no `--engine`) serve step should request.
///
/// This is deliberately NOT `host_serve_target` — that step passes no `--engine`,
/// so the CLI resolves the engine from the model's own `preferred_engines`, and
/// the model choice therefore determines WHICH engine runs. The default-engine
/// xfail matrix depends on that resolution: on an Instinct host the request must
/// resolve to a GGUF recipe on lemonade (EAI-7052 — see expectations.toml), NOT
/// to vLLM. So this stays lemonade-preferred on every host; the smaller model
/// used by vLLM applies only to the explicit-engine path. The model hangs at load
/// on Instinct (EAI-7052, xfail) so its size is irrelevant to
/// wall-clock here — behaviour preservation is what matters.
fn default_engine_serve_target() -> &'static str {
    if e2e_cucumber::capability::host_capability().effective_serve_engine == "lemonade" {
        "Qwen3-0.6B-GGUF"
    } else {
        "Qwen/Qwen2.5-1.5B-Instruct"
    }
}

/// Stop every managed service this scenario launched, tree-killing the engine
/// processes that hold the GPU. Used between serve attempts; the World's `Drop`
/// runs the same teardown at scenario end.
///
/// Returns the stop's own account of itself (see [`crate::stop_managed_services`]),
/// which the retry quotes: a stop that found no record or failed means the next
/// attempt shares the device with this one, and that must be visible in the
/// failure rather than inferred from a serve that looks broken.
fn stop_scenario_services(world: &E2eWorld) -> String {
    stop_services_in(
        world.isolated_root.as_ref().map(tempfile::TempDir::path),
        &world.isolate_env(),
    )
}

/// [`stop_scenario_services`] on the scenario's isolated root rather than the
/// world, so a caller that must hand the stop to a `Send` closure (the world holds
/// PTY handles and is not `Sync`) can capture the path alone.
fn stop_services_in(
    isolated_root: Option<&std::path::Path>,
    env: &[(&'static str, std::ffi::OsString)],
) -> String {
    isolated_root.map_or_else(
        || "not attempted: scenario has no isolated root".to_owned(),
        |root| crate::stop_managed_services(root, env),
    )
}

/// How many stalled serves one RUN may relaunch, in total.
///
/// A relaunch costs a full cold start: the readiness budget
/// (`E2E_SERVE_TIMEOUT_SECS`, 300s on the GPU lanes) behind the port-free and
/// VRAM-drain waits ahead of it — roughly eight minutes. Those lanes cap the
/// whole job at 35 minutes, and a job killed by that cap writes no
/// `platform.json`: the entire run is lost, including the service-log
/// diagnostics this step collects. Budgeting relaunches per RUN is what bounds
/// the added wall clock — a per-scenario cap still multiplies by however many
/// scenarios stall, which is exactly the double-stall case that would blow the
/// job. One rescue matches the observed failure (a single scenario stalling in a
/// run); a run that stalls twice is not one relaunch away from healthy, and is
/// worth more as a report than as an unfinished job.
fn relaunch_budget() -> &'static AtomicUsize {
    static BUDGET: LazyLock<AtomicUsize> = LazyLock::new(|| {
        AtomicUsize::new(
            std::env::var("E2E_SERVE_RELAUNCH_BUDGET")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(1),
        )
    });
    &BUDGET
}

/// Take one relaunch from the run's budget, reporting whether one was left.
fn claim_relaunch() -> bool {
    relaunch_budget()
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
            left.checked_sub(1)
        })
        .is_ok()
}

#[when("the user serves a model on GPU under a real terminal")]
async fn user_serves_gpu_model_under_pty(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    // Same free-port precondition as `serve_gpu_model`: a leaked server from a
    // prior scenario would answer for this one.
    let _ = ensure_serve_port_free().await;
    // Summary mode (the interactive status line) is `stdout is a terminal` and
    // neither `--verbose` nor `--foreground`, so the PTY is the whole setup.
    let session = TuiSession::spawn(world, &["serve", model, "--engine", engine, "--managed"])
        .unwrap_or_else(|e| panic!("failed to spawn `rocm serve` under a pty: {e}"));
    world.tui = Some(session);
}

/// The id the wait line's `rocm logs --service <id> --follow` names.
fn followed_service_id(screen: &str) -> Option<String> {
    let rest = screen.split("rocm logs --service ").nth(1)?;
    let id = rest.split_whitespace().next()?;
    Some(id.trim_matches('\'').to_owned())
}

#[then("the terminal names the command that follows the server's log")]
async fn terminal_names_log_command(world: &mut E2eWorld) {
    let timeout = Duration::from_secs(serve_timeout_for(world));
    let session = world.tui.as_mut().expect("no pty session for `rocm serve`");
    session
        .wait_for_screen("rocm logs --service ", timeout)
        .await
        .unwrap_or_else(|e| panic!("the wait line never named a log command: {e}"));
    let screen = session.screen_text();
    assert!(
        screen.contains("Ctrl-C stops waiting"),
        "the wait line does not say Ctrl-C stops waiting, not the server:\n{screen}"
    );
    followed_service_id(&screen)
        .unwrap_or_else(|| panic!("no service id after `rocm logs --service`:\n{screen}"));
}

#[then("the named log command runs successfully")]
async fn named_log_command_runs(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no pty session for `rocm serve`")
        .screen_text();
    let id = followed_service_id(&screen)
        .unwrap_or_else(|| panic!("no service id after `rocm logs --service`:\n{screen}"));
    // Without `--follow`, which never returns. The same id and subcommand the
    // hint names, so a hint that points at nothing fails here.
    let (stdout, stderr, rc) = crate::run_rocm(world, &["logs", "--service", &id]);
    assert_eq!(
        rc, 0,
        "`rocm logs --service {id}` failed.\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[then("the serve exits cleanly and the endpoint lists the model")]
async fn serve_exits_and_endpoint_lists_model(world: &mut E2eWorld) {
    let timeout = Duration::from_secs(serve_timeout_for(world));
    let (_, _, ready_substr) = host_serve_target();
    let tui = world.tui.as_mut().expect("no pty session for `rocm serve`");
    tui.assert_exits_cleanly("the interactive serve", timeout)
        .await;
    // The port may have moved off serve_port() (#1130): read it from the summary
    // table's `endpoint` row the serve left on screen (a terminal serve prints
    // that table, not the piped `endpoint:` row; both are read by
    // `reported_endpoint`). A summary on screen without a readable row means the
    // table's format moved from the parser, so say so rather than probing the
    // default port: the summary heading is above the endpoint row, so a screen
    // that scrolled the row off has scrolled the heading off first.
    let screen = tui.screen_text();
    assert!(
        reported_endpoint(&screen).is_some() || !screen.contains("Deployment summary"),
        "the serve printed a deployment summary with no `endpoint` row \
         `reported_endpoint` can read; update it to the table's format:\n{screen}"
    );
    let base_url = served_base_url(&screen);
    let models_url = format!("{base_url}/models");
    assert!(
        model_is_ready(&models_url, Some(ready_substr), 30).await,
        "serve exited 0 but {models_url} does not list {ready_substr}\n\
         --- serve screen ---\n{screen}\n--- end screen ---"
    );
    world.endpoint = Some(base_url);
}

#[given("a managed engine will exit while it starts")]
async fn arm_startup_exit_stand_in(world: &mut E2eWorld) {
    // Consumed by `e2e_simulate_startup_exit` in
    // `apps/rocm/src/service_launch/readiness.rs`; spelled out on both sides
    // for the same reason as `ROCM_E2E_SIMULATE_OOM_LAUNCH`. A typo does not
    // arm the stand-in, the no-GPU pre-flight refuses, and the Then steps fail.
    world
        .command_env
        .push(("ROCM_E2E_SIMULATE_STARTUP_EXIT", "1".into()));
}

#[when("the user serves a model with that engine under a real terminal")]
async fn serve_with_startup_exit_stand_in(world: &mut E2eWorld) {
    // No backtrace under the error. CI sets `RUST_BACKTRACE`, and `rocm` prints
    // `Error: {e:?}`, so the failure is followed by one row per stack frame on a
    // 24-row screen: the failure's own first row scrolls off by however many
    // frames the build happens to keep (a frame inlined away or not decides it),
    // and the assertions below read that row. What they check is the message.
    let mut session = TuiSession::spawn_with_env(
        world,
        &[
            "serve",
            OOM_LAUNCH_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-startup-exit",
        ],
        &[("RUST_BACKTRACE", "0")],
    )
    .unwrap_or_else(|e| panic!("failed to spawn `rocm serve` under a pty: {e}"));
    // What this scenario reads is the LAST SCREEN, and `vt100::Parser` is built
    // with 0 lines of scrollback, so anything that scrolls past the top of the
    // default 24 rows reads as absent. The failure here is not one short line:
    // the headline, the "The server did not start" sentence and the fatal-error
    // note wrap to about nine rows at 80 columns, and `anyhow` then prints a
    // `Stack backtrace:` of a dozen more under it. That lands within one row of
    // 24 — so a backtrace one frame longer pushes `failed: the server process
    // exited` off the top and the assertion fails on a message the CLI printed
    // perfectly well. The frame count is not fixed: the backtrace grew by a
    // frame on an unrelated chat-provider change (ROCMAI-1407), turning this
    // scenario red with nothing on the serve path touched. An inlining
    // decision around `rocm::run`/`rocm::main` is the likely cause and would
    // explain it, but that was not reproduced by building both commits and
    // diffing the backtraces — what is established is that the margin is one
    // row and that an unrelated change consumed it. Grow the rows so the assertion
    // reads the whole message instead of whatever last fitted, the same fix
    // `therock_steps.rs` and `comfyui_steps.rs` already carry.
    //
    // As in those two: issued right after spawn with no synchronization point,
    // on the assumption that the child's fork/exec and first repaint take
    // longer than this resize call.
    session
        .grow_rows(60)
        .unwrap_or_else(|e| panic!("failed to grow the pty's row count: {e}"));
    let code = session
        .wait_for_exit_code(interactive_summary_timeout())
        .await
        .unwrap_or_else(|e| panic!("`rocm serve` did not exit: {e}"));
    world.tui = Some(session);
    world.cli_rc = Some(code);
}

/// The whole run with all whitespace removed: the 80-column PTY wraps the
/// failure message across rows.
///
/// `transcript_text`, not `screen_text`: the failure report quotes a slice of
/// the engine's own log, so a long excerpt scrolls the headline off the top of
/// the 24-row screen and a short one does not. Reading only the visible grid
/// made every assertion below depend on that length — which is how `serve-74`
/// passed locally and failed in CI on the same commit. The scrollback the
/// emulator retains is what makes the length stop mattering.
fn startup_exit_screen(world: &E2eWorld) -> (String, String) {
    let screen = world
        .tui
        .as_ref()
        .expect("no pty session for `rocm serve`")
        .transcript_text();
    (screen_without_whitespace(&screen), screen)
}

/// The id in the failure's "The log is `rocm logs --service <id>`".
fn failed_launch_service_id(world: &E2eWorld) -> String {
    let (flat, screen) = startup_exit_screen(world);
    let marker = "Thelogis`rocmlogs--service";
    let rest = flat
        .split(marker)
        .nth(1)
        .unwrap_or_else(|| panic!("the failure does not name `rocm logs --service`:\n{screen}"));
    let id = rest
        .split('`')
        .next()
        .unwrap_or_default()
        .trim_matches('\'');
    assert!(!id.is_empty(), "no service id in the log hint:\n{screen}");
    id.to_owned()
}

#[then("the serve fails saying the server process exited")]
async fn serve_fails_with_process_exited(world: &mut E2eWorld) {
    let (flat, screen) = startup_exit_screen(world);
    let code = world.cli_rc;
    assert!(
        code.is_some_and(|code| code != 0),
        "an engine that exited during startup must fail the serve (exit {code:?}):\n{screen}"
    );
    assert!(
        flat.contains("failed:theserverprocessexited"),
        "the failure must say the server process exited:\n{screen}"
    );
    assert!(
        flat.contains("Theserverdidnotstart"),
        "the failure must say the server did not start, not that it is still running:\n{screen}"
    );
}

#[then("the failure names the command that shows the server's log")]
async fn failure_names_log_command(world: &mut E2eWorld) {
    failed_launch_service_id(world);
}

#[then("that log command shows the engine's last line")]
async fn log_command_shows_engine_line(world: &mut E2eWorld) {
    let id = failed_launch_service_id(world);
    let (stdout, stderr, rc) = crate::run_rocm(world, &["logs", "--service", &id]);
    assert_eq!(
        rc, 0,
        "`rocm logs --service {id}` failed.\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("e2e stand-in engine: exiting during startup"),
        "`rocm logs --service {id}` does not show the engine's last line:\n{stdout}"
    );
}

#[then("the failed launch is recorded as stopped")]
async fn failed_launch_recorded_stopped(world: &mut E2eWorld) {
    let id = failed_launch_service_id(world);
    let (stdout, stderr, rc) = crate::run_rocm(world, &["services", "list", "--all", "--json"]);
    assert_eq!(rc, 0, "`rocm services list --all --json` failed:\n{stderr}");
    let records: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("services list --json did not parse: {e}\n{stdout}"));
    let status = records
        .as_array()
        .into_iter()
        .flatten()
        .find(|record| record.get("service_id").and_then(serde_json::Value::as_str) == Some(&id))
        .and_then(|record| record.get("status").and_then(serde_json::Value::as_str))
        .unwrap_or_else(|| panic!("no record for {id}:\n{stdout}"))
        .to_owned();
    // `stopped`, not `failed`: `rocmd` restarts a `failed` record with no stop
    // marker, behind the error the user just read.
    assert_eq!(status, "stopped", "{stdout}");
}

#[given("a model is being served on GPU")]
async fn setup_gpu_model(world: &mut E2eWorld) {
    serve_gpu_model(world).await;
}

/// [`setup_gpu_model`] for a scenario that sends the served model tool
/// definitions. vLLM answers HTTP 400 to those unless it was launched with a
/// tool-call parser, which `rocm serve` never picks for a model with no catalog
/// recipe, and the host's model has none (`e2e_cucumber::serve_args` says why
/// the flag is `--tool-call-parser hermes`). Lemonade needs no flag: these
/// scenarios pass on its lanes without one.
#[given("a model with tool calling enabled is being served on GPU")]
async fn setup_gpu_model_with_tool_calling(world: &mut E2eWorld) {
    serve_gpu_model_with_key(world, None, true).await;
}

/// The key the keyed-serve scenario protects its endpoint with. A fixed value:
/// what that scenario checks is whether the key is enforced, not how it is minted.
const PROTECTED_ENDPOINT_KEY: &str = "e2e-protected-endpoint-key-7f3a91c2";

#[given("a model is being served on GPU behind an API key")]
async fn setup_gpu_model_behind_key(world: &mut E2eWorld) {
    serve_gpu_model_with_key(world, Some(PROTECTED_ENDPOINT_KEY), false).await;
}

/// Server routes outside the OpenAI `/v1` API that can run the model, read its
/// tokenizer or report on it. Each must demand the key like `/v1` does; the
/// bodies are valid requests, so a refusal can only come from authentication.
fn routes_outside_the_openai_api(
    model: &str,
) -> Vec<(reqwest::Method, &'static str, serde_json::Value)> {
    vec![
        (
            reqwest::Method::POST,
            "/invocations",
            serde_json::json!({
                "model": model,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 8,
            }),
        ),
        (
            reqwest::Method::POST,
            "/tokenize",
            serde_json::json!({"model": model, "prompt": "Hello"}),
        ),
        (
            reqwest::Method::POST,
            "/detokenize",
            serde_json::json!({"model": model, "tokens": [9707]}),
        ),
        (reqwest::Method::GET, "/metrics", serde_json::Value::Null),
    ]
}

/// The liveness probe, the one route the middleware answers without the key.
const HEALTH_ROUTE: &str = "GET /health";

/// Call every route in [`routes_outside_the_openai_api`] and then `GET /health`,
/// with or without the key, recording each status in `world.route_statuses`.
async fn call_routes_outside_the_openai_api(world: &mut E2eWorld, api_key: Option<&str>) {
    let model = world.model_name.clone().expect("no model served");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_mins(2))
        .build()
        .expect("http client");
    // The root of the endpoint the serve reported, which may not be serve_port() (#1130).
    let endpoint = world.endpoint.clone().expect("no endpoint configured");
    let base = endpoint.strip_suffix("/v1").unwrap_or(&endpoint).to_owned();
    world.route_statuses.clear();
    for (method, path, body) in routes_outside_the_openai_api(&model) {
        let mut request = client.request(method.clone(), format!("{base}{path}"));
        if !body.is_null() {
            request = request.json(&body);
        }
        if let Some(key) = api_key {
            request = request.bearer_auth(key);
        }
        let status = request
            .send()
            .await
            .unwrap_or_else(|e| panic!("{method} {base}{path} failed: {e}"))
            .status()
            .as_u16();
        world
            .route_statuses
            .push((format!("{method} {path}"), status));
    }
    let mut health = client.get(format!("{base}/health"));
    if let Some(key) = api_key {
        health = health.bearer_auth(key);
    }
    let status = health
        .send()
        .await
        .unwrap_or_else(|e| panic!("GET {base}/health failed: {e}"))
        .status()
        .as_u16();
    world.route_statuses.push((HEALTH_ROUTE.to_owned(), status));
}

#[when("a client calls the server's routes without the key")]
async fn client_calls_routes_without_key(world: &mut E2eWorld) {
    call_routes_outside_the_openai_api(world, None).await;
}

#[when("the client repeats those calls with the key")]
async fn client_repeats_calls_with_key(world: &mut E2eWorld) {
    call_routes_outside_the_openai_api(world, Some(PROTECTED_ENDPOINT_KEY)).await;
}

#[then("every route outside the OpenAI API refuses the call as unauthorized")]
async fn assert_other_routes_refused(world: &mut E2eWorld) {
    let others: Vec<_> = world
        .route_statuses
        .iter()
        .filter(|(route, _)| route != HEALTH_ROUTE)
        .collect();
    assert!(!others.is_empty(), "no routes were called");
    let unrefused: Vec<_> = others
        .into_iter()
        .filter(|(_, status)| *status != 401)
        .collect();
    assert!(
        unrefused.is_empty(),
        "routes answered a client without the key instead of 401: {unrefused:?}"
    );
}

#[then("the health check answers without the key")]
async fn assert_health_answers(world: &mut E2eWorld) {
    let health = world
        .route_statuses
        .iter()
        .find(|(route, _)| route == HEALTH_ROUTE)
        .expect("the health check was not called");
    assert!(
        (200..300).contains(&health.1),
        "{HEALTH_ROUTE} answered {}; the liveness probe must stay open",
        health.1
    );
}

#[then("every one of those calls succeeds")]
async fn assert_all_routes_succeed(world: &mut E2eWorld) {
    assert!(!world.route_statuses.is_empty(), "no routes were called");
    let failed: Vec<_> = world
        .route_statuses
        .iter()
        .filter(|(_, status)| !(200..300).contains(status))
        .collect();
    assert!(
        failed.is_empty(),
        "routes refused a client presenting the key: {failed:?}"
    );
}

#[when("the user serves a model on GPU from the installed runtime")]
async fn user_serves_gpu_model_from_installed_runtime(world: &mut E2eWorld) {
    // Unlike `setup_active_runtime`, this scenario intentionally keeps the
    // runtime it just installed in its isolated World. Do not opt into the
    // persistent E2E_SHARED_RUNTIMES_DIR here: the acceptance criterion is that
    // vLLM starts from this fresh runtime-only install, not a pre-warmed SDK.
    serve_gpu_model(world).await;
}

async fn serve_gpu_model(world: &mut E2eWorld) {
    serve_gpu_model_with_key(world, None, false).await;
}

/// Serve the host's GPU model, protecting the endpoint with `api_key` when one
/// is given (`--require-api-key`, so even this loopback bind demands it), and
/// launching it so it accepts tool definitions when `tool_calling` is set.
async fn serve_gpu_model_with_key(world: &mut E2eWorld, api_key: Option<&str>, tool_calling: bool) {
    // Serve by the canonical HuggingFace ID (not the `qwen2.5` alias) with an
    // explicit engine: the one the scenario pins, else the one matching this
    // host (`scenario_serve_target`). This step is a *precondition* for
    // scenarios that test inference/chat behavior, so it must not fail for
    // reasons unrelated to what those scenarios assert. Serving the alias would
    // trip EAI-7219 (alias resolution) and sink every downstream scenario for a
    // bug they aren't testing; a fixed engine would false-fail on a host that
    // can't run it. Alias resolution and engine selection have their own
    // dedicated scenarios in model_serving.feature.
    // Free the shared serve port first so a prior scenario's leaked server can't
    // linger on the GPU and oversubscribe it (which otherwise piles up serves
    // until the job times out).
    let (model, engine, ready_substr) = scenario_serve_target(world);
    let timeout_secs = serve_timeout_for(world);
    let mut diagnostics = Vec::new();
    // A managed vLLM launch can return `status: starting` without publishing the
    // model within this scenario's readiness budget. Qwen3.5 has both timed out
    // and served successfully in the same MI300X run, so preserve that coverage
    // and allow one clean relaunch rather than replacing the model fixture.
    //
    // Only a scenario that is expected to PASS gets that relaunch. Where the
    // matrix already declares a known bug, the run's failure is the expected
    // outcome and the deliberately shortened `serve_timeout_secs` says to fail
    // fast — a second cold start there buys no signal and spends minutes of
    // serial GPU time (plus another engine load) that the scenarios which do
    // carry a result have to wait behind. The relaunch is additionally drawn
    // from a budget shared by the whole run (see `relaunch_budget`), so several
    // stalling scenarios cannot together push the job past its timeout.
    //
    // A failing launch (rc != 0) goes down the same path as a stall rather than
    // asserting out: the case worth retrying most is vLLM's own free-memory
    // check rejecting a device the previous attempt has not finished releasing,
    // and that one exits non-zero. It also gains the service-log tail below,
    // which an assert would have skipped.
    let attempts = if world.expect_xfail { 1 } else { 2 };
    let mut made = 0;
    let mut models_url = MODELS_URL.to_string();
    for attempt in 1..=attempts {
        made = attempt;
        let device_state = ensure_serve_port_free().await;
        let mut args = e2e_cucumber::serve_args::managed_serve_args(model, engine, tool_calling);
        // The key goes through `ROCM_SERVE_API_KEY`, as `rocm serve --help`
        // advises, not `--api-key`: argv is recorded verbatim in the uploaded
        // `results/commands.jsonl`.
        let mut envs = Vec::new();
        if let Some(key) = api_key {
            args.push("--require-api-key");
            envs.push(("ROCM_SERVE_API_KEY", key));
        }
        let (stdout, stderr, rc) = crate::run_rocm_bounded_with_env(
            world,
            &args,
            &envs,
            e2e_cucumber::serve_log::serve_cli_budget(timeout_secs),
        );
        models_url = served_models_url(&stdout);
        if rc == 0
            && model_is_ready_with_key(&models_url, Some(ready_substr), timeout_secs, api_key).await
        {
            world.endpoint = Some(served_base_url(&stdout));
            world.model_name = Some(model.to_string());
            world.serve_summary = Some(stdout);
            return;
        }
        // `serve_failure_evidence` reads and copies out the log BEFORE it stops
        // this attempt's stalled service, which matters twice over here. The tail
        // then reflects what the engine wrote on its own rather than anything the
        // stop provokes; and the stop itself is load-bearing for the RETRY. A vLLM
        // still in engine init has not bound the serve port yet, so the port kill
        // in `ensure_serve_port_free` cannot see it — it would survive into the
        // next attempt, hold its fraction-of-device memory reservation, and guarantee
        // the relaunch dies on vLLM's free-memory check. Going through `rocm
        // services stop` is what actually clears it: that path signals the whole
        // process tree (the EngineCore worker pins the allocation, not the parent)
        // and escalates past the grace period. Without this the retry is not a
        // retry — it is a second serve competing with the first, which is why its
        // outcome is quoted: a stop that found no record (the launch had not yet
        // written one) or failed means the next attempt did NOT get a clean
        // device, and the failure says so instead of looking like a broken serve.
        diagnostics.push(
            serve_failure_evidence(
                world,
                Some(engine),
                &format!("attempt {attempt} of {attempts} (rc={rc})"),
                &device_state,
                &stdout,
                &stderr,
            )
            .await,
        );
        if attempt == attempts {
            break;
        }
        if !claim_relaunch() {
            diagnostics.push(
                "relaunch not attempted: this run's serve-relaunch budget is spent \
                 (see E2E_SERVE_RELAUNCH_BUDGET). A second cold start here risks the \
                 job timeout, which would kill the run before it writes any report."
                    .to_owned(),
            );
            break;
        }
    }
    panic!(
        "endpoint {models_url} did not serve model {ready_substr} after {made} attempt(s) of {timeout_secs}s each:\n{}",
        diagnostics.join("\n\n")
    );
}

#[given("a GGUF model is being served on lemonade")]
async fn setup_lemonade_model(world: &mut E2eWorld) {
    // Lemonade serves GGUF models via its bundled llama.cpp backend, so use a
    // GGUF model (not the safetensors Qwen2.5) served explicitly on lemonade —
    // the parallel of setup_gpu_model's vLLM path, giving both engines their own
    // serve+inference coverage. Qwen3-0.6B-GGUF is the smallest lemonade recipe.
    let model = "Qwen3-0.6B-GGUF";
    // Wait for this lemonade model specifically (see setup_gpu_model): guards
    // against a leaked serve on the shared port. "Qwen3-0.6B" is the distinctive
    // substring (the endpoint reports it as e.g. Qwen3-0.6B-Q4_0.gguf).
    serve_and_wait(
        world,
        &["serve", model, "--engine", "lemonade", "--managed"],
        model,
        "Qwen3-0.6B",
    )
    .await;
}

/// ROCMAI-827: serve the same small GGUF model as `setup_lemonade_model`, from
/// the scenario's fresh config (every automation watcher off), keeping what the
/// serve printed so the Then can check it against the helper's runtime state.
#[when("the user serves a GGUF model on lemonade with no automation enabled")]
async fn serve_lemonade_without_automations(world: &mut E2eWorld) {
    let stdout = serve_and_wait(
        world,
        &[
            "serve",
            "Qwen3-0.6B-GGUF",
            "--engine",
            "lemonade",
            "--managed",
        ],
        "Qwen3-0.6B-GGUF",
        "Qwen3-0.6B",
    )
    .await;
    world.cli_output = Some(stdout);
}

#[then("serving started no background helper")]
async fn serving_started_no_background_helper(world: &mut E2eWorld) {
    let out = world.cli_output.clone().unwrap_or_default();
    assert!(
        !out.contains("background automation daemon"),
        "with no watcher enabled, serve must not start (or try to start) the helper, got:
{out}"
    );
    // The printed line is checked together with the state: the helper never
    // published a runtime state, and its status reports it not running.
    // A helper spawned a moment ago may not have published its runtime state
    // yet, so the state alone can pass vacuously. The spawn records its
    // autostart claim synchronously, before the CLI returns, so a claim file is
    // proof a helper was started.
    let claim = world.app_paths().automation_autostart_claim_path();
    assert!(
        !claim.exists(),
        "serve spawned a background helper (autostart claim {} exists: {:?})",
        claim.display(),
        std::fs::read_to_string(&claim)
    );
    let state = rocm_core::AutomationRuntimeState::load(&world.app_paths())
        .expect("failed to read the helper's runtime state");
    assert!(
        state.as_ref().is_none_or(|state| !state.running),
        "serve left a background helper recorded running: {state:?}"
    );
    let status = crate::run_rocm_ok(world, &["daemon", "--status"]);
    assert!(
        status.contains("Status: not running"),
        "expected `rocm daemon --status` to report no helper, got:
{status}"
    );
}

#[given("a canonical Hugging Face GGUF checkpoint is being served on lemonade")]
async fn setup_lemonade_hf_checkpoint_model(world: &mut E2eWorld) {
    // Explicit checkpoints require the selected GPU direct-server backend on
    // Linux and Windows. Named entries may also serve directly on Linux, while
    // more complex catalog metadata stays with the router. Both scenarios use
    // unsloth/Qwen3-0.6B-GGUF:Q4_0, sharing the same HF cache.
    //
    // This is the path #260 reports: on Strix Halo Windows the launch exits 0 and
    // the endpoint never answers. `serve_and_wait` is what makes that outcome
    // explain itself — the plain readiness poll this used to call reported the
    // timeout and discarded everything that could say why.
    let model = "unsloth/Qwen3-0.6B-GGUF:Q4_0";
    serve_and_wait(
        world,
        &["serve", model, "--engine", "lemonade", "--managed"],
        model,
        "Qwen3-0.6B",
    )
    .await;
}

/// The catalog's recommended small assistant, asked for by a short name with no
/// `--engine`.
///
/// The engine is deliberately left to the CLI: the model is what decides which
/// one runs, and the point of the scenario is that the catalog hands that engine
/// a model ref it can serve. The expected ref therefore differs per host, and
/// each side is an assertion in its own right: a lemonade host must be given the
/// GGUF build with its quantization variant pinned (a bare `owner/repo` is a
/// safetensors-only repo lemonade refuses, from inside the engine process), and
/// a vLLM host must still be given the safetensors repo the canonical id names.
///
/// `Qwen2.5-1.5B` is the readiness substring for both, short enough to survive
/// whichever shape the endpoint reports — lemonade's direct-serve path aliases
/// the server to the full `owner/repo:variant` ref, but a router path would name
/// the GGUF artifact instead, as `Qwen3-0.6B` allows for in the steps above.
/// That looseness is why the exact ref is asserted here from the plan the CLI
/// printed instead. Neither later check can tell the GGUF build from the
/// safetensors repo: readiness is a bare substring match, and `model_ids_match`
/// on the chat reply normalizes the variant and the `-GGUF` suffix away — so a
/// wrong variant, or an override that reached the wrong engine, would run green.
#[given("the recommended small assistant is being served by its short name")]
async fn setup_small_assistant_by_short_name(world: &mut E2eWorld) {
    let model = if e2e_cucumber::capability::host_capability().effective_serve_engine == "lemonade"
    {
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M"
    } else {
        "Qwen/Qwen2.5-1.5B-Instruct"
    };
    let stdout = serve_and_wait(
        world,
        &["serve", "qwen-small", "--managed"],
        model,
        "Qwen2.5-1.5B",
    )
    .await;
    assert_eq!(
        resolved_model(&stdout),
        Some(model),
        "`rocm serve qwen-small` on a host serving with {} must resolve to {model}:\n{stdout}",
        e2e_cucumber::capability::host_capability().effective_serve_engine,
    );
    world.cli_output = Some(stdout);
}

#[given("a model is being served on aim")]
async fn setup_aim_model(world: &mut E2eWorld) {
    serve_aim_canary(world).await;
}

#[given("a model is being served on aim behind an API key")]
async fn setup_aim_model_behind_key(world: &mut E2eWorld) {
    serve_aim_canary_with_key(world, Some(PROTECTED_ENDPOINT_KEY)).await;
}

/// Serves the same hardware-verified AIM canary [`setup_aim_model`] does.
/// Factored out so the lifecycle-parity scenario can call it a second time,
/// after stopping the service, without duplicating the image/profile pin.
async fn serve_aim_canary(world: &mut E2eWorld) {
    serve_aim_canary_with_key(world, None).await;
}

/// [`serve_aim_canary`], protecting the endpoint with `api_key` when one is
/// given (`--require-api-key`, so even this loopback bind demands it).
async fn serve_aim_canary_with_key(world: &mut E2eWorld, api_key: Option<&str>) {
    // Serves via the raw AIM Docker image reference rather than the catalog
    // recipe added in ROCMAI-555 — this is a hardware-verified serve+inference
    // canary pinned to one exact image/profile, not a catalog-discovery test.
    //
    // The `aim-meta-llama-llama-3-2-1b-instruct` image originally used here
    // bundles only Instinct-series (MI300X/MI250X/MI355X/MI325X/MI350X)
    // profiles — confirmed via its container logs to report "Found 0
    // compatible profiles" on Strix Halo/gfx1151, the only runner this
    // scenario executes on. `aim-radeon-qwen-qwen3-5-9b` is a Radeon-targeted
    // image, hardware-verified serving real inference on Strix Halo; its
    // profile still needs an explicit pick via `--engine-env` because
    // auto-selection isn't reliable for Radeon targets yet.
    let image = "amdenterpriseai/aim-radeon-qwen-qwen3-5-9b:0.12.0-preview";
    // The container bundles vLLM, which echoes the model's baked-in HF id
    // (not the Docker image reference) as `model` — confirmed live on Strix
    // Halo.
    let model = "Qwen/Qwen3.5-9B";
    serve_and_wait_with_key(
        world,
        &[
            "serve",
            image,
            "--engine",
            "aim",
            "--engine-env",
            "AIM_PROFILE_ID=vllm-w7900-bf16-tp1-latency",
            "--managed",
        ],
        model,
        "Qwen3.5-9B",
        api_key,
    )
    .await;
}

/// Stops the AIM service this scenario started and asserts the stop actually
/// took: reuses [`stop_scenario_services`] (itself `crate::stop_managed_services`,
/// the same real-record stop the serve-retry path and scenario teardown use),
/// rather than a hardcoded service id — the AIM canary's id comes from a real
/// `--managed` launch, not a planted record, so there is no fixed id to match.
#[when("the user stops the AIM service")]
async fn stop_aim_service(world: &mut E2eWorld) {
    let status = stop_scenario_services(world);
    // One line per service (`join_stop_outcomes`), each `<id>: stopped` only
    // when its stop succeeded; `every_service_stopped` says why that is checked
    // per line and why an empty status fails, and its unit tests pin both.
    assert!(
        e2e_cucumber::every_service_stopped(&status),
        "expected the AIM service to stop cleanly, got: {status}"
    );
    // A stop that leaves the container running would let the next serve reuse
    // it and still pass inference, so check the container is actually gone.
    let remaining = std::process::Command::new("docker")
        .args(["ps", "-q", "--filter", "name=rocm-aim-"])
        .output()
        .expect("docker ps should run on an AIM host");
    let remaining = String::from_utf8_lossy(&remaining.stdout);
    assert!(
        remaining.trim().is_empty(),
        "an AIM container is still running after the stop: {remaining}"
    );
}

/// Serves the same AIM canary again, proving the engine can be launched a
/// second time after a stop — the restart half of lifecycle parity.
#[when("the user serves that same model on aim again")]
async fn reserve_aim_model(world: &mut E2eWorld) {
    serve_aim_canary(world).await;
}

/// The unmodified v11.5.1 catalog entry carries a required mmproj file. Its
/// public HF checkpoint is unsloth/Qwen3.5-0.8B-GGUF:Qwen3.5-0.8B-UD-Q4_K_XL.gguf.
const COMPLEX_REGISTERED_MODEL: &str = "Qwen3.5-0.8B-GGUF";

/// Select only the real service recorded in this scenario's isolated data root.
/// Neither an endpoint found on another port nor a shared runtime grants ownership.
fn complex_model_service(world: &E2eWorld) -> rocm_core::ManagedServiceRecord {
    registered_model_service(world, COMPLEX_REGISTERED_MODEL)
}

/// The scenario-owned managed Lemonade service for `model`.
fn registered_model_service(world: &E2eWorld, model: &str) -> rocm_core::ManagedServiceRecord {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated scenario root");
    let services_dir = root.path().join("data/services");
    let mut records = Vec::new();
    for entry in std::fs::read_dir(&services_dir).expect("managed service directory missing") {
        let path = entry.expect("unreadable service entry").path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let mut record: rocm_core::ManagedServiceRecord = serde_json::from_slice(
            &std::fs::read(&path).expect("unreadable managed service record"),
        )
        .expect("invalid managed service record");
        record.normalize_paths_for_host();
        if record.engine == "lemonade"
            && record.model_ref == model
            && Some(record.endpoint_url.as_str()) == world.endpoint.as_deref()
        {
            records.push(record);
        }
    }
    assert_eq!(
        records.len(),
        1,
        "expected exactly one scenario-owned {model} service"
    );
    records.pop().expect("record count checked")
}

#[given("a registered vision GGUF is being served on lemonade on its own port")]
async fn setup_complex_registered_lemonade_model(world: &mut E2eWorld) {
    serve_registered_on_its_own_port(world, COMPLEX_REGISTERED_MODEL, "Qwen3.5-0.8B").await;
}

/// A simple registered entry: one checkpoint with a variant and no extra files,
/// so on Linux Lemonade's catalog resolves it to the direct llama-server route.
const SIMPLE_REGISTERED_MODEL: &str = "Qwen3-0.6B-GGUF";

#[given("a simple registered GGUF is being served on lemonade on its own port")]
async fn setup_simple_registered_lemonade_model(world: &mut E2eWorld) {
    serve_registered_on_its_own_port(world, SIMPLE_REGISTERED_MODEL, "Qwen3-0.6B").await;
}

async fn serve_registered_on_its_own_port(world: &mut E2eWorld, model: &str, ready_fragment: &str) {
    // Reserve an unused loopback port, then release it immediately before the
    // ordinary CLI launch. A bind race fails the scenario; never stop a listener
    // that happened to claim it, and never invoke the shared-port kill helper.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("cannot reserve serving port");
    let port = listener.local_addr().expect("no reserved address").port();
    world.endpoint = Some(format!("http://127.0.0.1:{port}/v1"));
    world.model_name = Some(model.to_owned());
    let port_arg = port.to_string();
    drop(listener);
    let (stdout, stderr, rc) = crate::run_rocm_bounded(
        world,
        &[
            "serve",
            model,
            "--engine",
            "lemonade",
            "--managed",
            "--host",
            "127.0.0.1",
            "--port",
            &port_arg,
        ],
        e2e_cucumber::serve_log::serve_cli_budget(serve_timeout_for(world)),
    );
    let models_url = format!(
        "{}/models",
        world.endpoint.as_deref().expect("endpoint set")
    );
    let ready = rc == 0
        && model_is_ready(&models_url, Some(ready_fragment), serve_timeout_for(world)).await;
    assert!(
        ready,
        "{}",
        serve_failure_evidence(
            world,
            Some("lemonade"),
            &format!("registered serve of {model} failed (rc={rc}, endpoint={models_url})"),
            "scenario-owned port; no shared listener was stopped",
            &stdout,
            &stderr,
        )
        .await
    );
    // Reject readiness from an unrelated listener even if it serves the same model.
    let record = registered_model_service(world, model);
    assert_eq!(record.port, port);
    assert_eq!(record.host, "127.0.0.1");
}

/// The service's engine state once it says `ready`, polled for up to ten seconds
/// (the state is written by the serve process, not by the CLI that returned).
async fn wait_for_ready_engine_state(
    record: &rocm_core::ManagedServiceRecord,
) -> serde_json::Value {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let state = std::fs::read(&record.engine_state_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
        if let Some(state) = state
            && state["status"] == "ready"
        {
            assert_eq!(state["engine"], "lemonade", "{state}");
            return state;
        }
        assert!(
            Instant::now() < deadline,
            "ready state missing at {}",
            record.engine_state_path.display()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[then("the managed engine state confirms the Lemonade router loaded the registered model")]
async fn assert_complex_model_router(world: &mut E2eWorld) {
    let state = wait_for_ready_engine_state(&complex_model_service(world)).await;
    assert_eq!(state["load_response"]["method"], "lemonade-cli", "{state}");
    assert_eq!(
        state["load_response"]["model_name"], COMPLEX_REGISTERED_MODEL,
        "{state}"
    );
}

#[then("the managed engine state records direct serving by the selected GPU backend")]
async fn assert_simple_model_served_directly(world: &mut E2eWorld) {
    let state =
        wait_for_ready_engine_state(&registered_model_service(world, SIMPLE_REGISTERED_MODEL))
            .await;
    // The route, not just a working endpoint: a router serve records
    // `lemonade-cli`, the direct server this method.
    assert_eq!(
        state["load_response"]["method"], "lemonade-packaged-llama-server",
        "{state}"
    );
    // Which llama-server served. The direct route only ever runs one from a GPU
    // backend directory, so "not CPU" cannot fail here; what can go wrong is a
    // crossover, a stale directory of the other backend serving in place of the
    // one Lemonade selected. The recorded directory must belong to the selected
    // backend.
    let selected = crate::e2e::runtime_steps::SelectedLemonadeBackend::read(world);
    let dirs =
        e2e_cucumber::lemonade_backend::backend_dirs(selected.backend()).unwrap_or_else(|| {
            panic!(
                "the selected backend `{}` has no GPU llama-server: {state}",
                selected.backend()
            )
        });
    let served = state["backend_requested"].as_str().unwrap_or_default();
    assert!(
        dirs.contains(&served),
        "served by `{served}`, which is not a directory of the selected backend `{}` ({dirs:?}): {state}",
        selected.backend()
    );
}

/// The managed Lemonade service of whichever registered model this scenario
/// served (`world.model_name`, set by the serve step), so the stop steps serve
/// both the router and the direct-route scenarios.
fn scenario_registered_service(world: &E2eWorld) -> rocm_core::ManagedServiceRecord {
    let model = world
        .model_name
        .as_deref()
        .expect("the scenario has not served a registered model");
    registered_model_service(world, model)
}

#[when("the user stops the scenario's managed Lemonade service")]
async fn stop_complex_model_service(world: &mut E2eWorld) {
    let record = scenario_registered_service(world);
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["services", "stop", &record.service_id, "--yes"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the managed service is stopped and its endpoint is closed")]
async fn assert_complex_model_stopped(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "stop failed: {:?}", world.cli_stderr);
    let record = scenario_registered_service(world);
    let output = world.cli_output.as_deref().expect("no stop command output");
    assert!(output.contains("stopped"), "{output}");
    assert!(output.contains(&record.service_id), "{output}");
    assert_eq!(record.status, "stopped");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let connection = tokio::time::timeout(
            Duration::from_secs(1),
            tokio::net::TcpStream::connect(("127.0.0.1", record.port)),
        )
        .await;
        if matches!(connection, Ok(Err(_))) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "stopped service still listens on {}",
            record.endpoint_url
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[given("a large model is being served on GPU")]
async fn setup_large_gpu_model(world: &mut E2eWorld) {
    // Large-model nightly coverage follows the host's serving path. vLLM hosts
    // (MI300X, MI350P) use the dense BF16 model; Lemonade hosts (Strix Halo,
    // R9700, W7900) use the UD-Q4_K_XL GGUF checkpoint, hardware-verified on
    // Strix Halo. The scenario's @serve-timeout tag widens both the readiness
    // poll and heavy-model inference timeout. For vLLM it also raises
    // ROCM_CLI_VLLM_READY_TIMEOUT_SECS (see isolate_cmd), preventing the CLI's
    // default readiness cap from terminating the server mid-load.
    let (model, engine, ready_substr) =
        if e2e_cucumber::capability::host_capability().effective_serve_engine == "lemonade" {
            // ready_substr is the base name WITHOUT the quant. lemonade serves
            // this explicit `owner/repo:variant` checkpoint under its verbatim
            // ref, so the `/v1/models` id keeps the `UD-Q4_K_XL` tag — but matching
            // only the quant-free base keeps the readiness check robust to any
            // future id-normalization on the serve path (e.g. the quant rewriting
            // lemonade applies to shorthand refs like `Qwen3-0.6B-GGUF`).
            (
                "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL",
                "lemonade",
                "Qwen3.6-35B-A3B",
            )
        } else {
            ("Qwen/Qwen3.6-27B", "vllm", "Qwen3.6-27B")
        };
    serve_and_wait(
        world,
        &["serve", model, "--engine", engine, "--managed"],
        model,
        ready_substr,
    )
    .await;
}

#[given("a model is served in the background")]
async fn setup_background_model(world: &mut E2eWorld) {
    serve_background_model(world, false).await;
}

/// [`setup_background_model`] for a scenario that sends the served model tool
/// definitions (chat-06). The mock answers them as it answers anything; a real
/// serve is launched as [`setup_gpu_model_with_tool_calling`] launches it.
#[given("a model with tool calling enabled is served in the background")]
async fn setup_background_model_with_tool_calling(world: &mut E2eWorld) {
    serve_background_model(world, true).await;
}

async fn serve_background_model(world: &mut E2eWorld, tool_calling: bool) {
    // This precondition backs behavioural chat scenarios (tool-defs accepted,
    // end-to-end reply) whose When/Then talk to the served endpoint over HTTP and
    // never assert on real generation — only that a served model answers. So it
    // doesn't need a real GPU serve: on a host WITH an AMD GPU we still exercise
    // the real `rocm serve --managed` path (extra real coverage where hardware
    // exists), but where `backs_background_model_with_mock` holds we back it with
    // the in-process MockServer + a planted managed-service record. This lets the scenarios drop
    // `@requires-gpu` and run on the GitHub-hosted mock lane every PR, with no
    // coverage loss. Real inference stays covered by the `@requires-gpu`
    // serve-*-inference scenarios.
    //
    // The same holds on a GPU lane whose pre-warm recorded the serving engine as
    // not applicable: a real serve can only fail on the missing engine, so the
    // mock backs it there too (`HostCapability::backs_background_model_with_mock`,
    // which says when). `Expectations::applicable_entries` (the one place
    // `resolve`, `is_xfail` and `serve_timeout_for` read the xfail rows through)
    // then ignores engine-keyed rows for these scenarios, since the real engine
    // never runs.
    if e2e_cucumber::capability::host_capability().backs_background_model_with_mock() {
        let mock = MockServer::start("TestModel/E2E-1B").await;
        world.endpoint = Some(mock.base_url());
        world.model_name = Some("TestModel/E2E-1B".to_string());
        world.mock = Some(mock);
        world.register_mock_service();
    } else {
        serve_gpu_model_with_key(world, None, tool_calling).await;
    }
}

#[given("a local server attempt has failed")]
async fn setup_failed_local_server(world: &mut E2eWorld) {
    // Plant the record a failed `rocm serve --managed` leaves behind, in this
    // scenario's own isolated data dir (`<data>/services/e2e-mock.json`) - the
    // World starts every scenario with an empty one, so a scenario that seeds
    // nothing asserts against nothing and cannot fail. Reproducing a real serve
    // failure would need a GPU and a deterministic way to break it; the record
    // is the only thing `services list` reads, so planting it is the black-box
    // equivalent. The mock server exists only to give the record a real
    // endpoint to name: the CLI never probes a record that is not live.
    let mock = MockServer::start("TestModel/E2E-1B").await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some("TestModel/E2E-1B".to_string());
    world.mock = Some(mock);
    world.register_mock_service_with(ServiceRecordOptions {
        status: "failed",
        ..ServiceRecordOptions::default()
    });
}

/// Plant a ready record, with the ROCm version of its backend as given.
async fn plant_ready_record_with_backend_rocm_version(
    world: &mut E2eWorld,
    backend_rocm_version: Option<&'static str>,
) {
    let mock = MockServer::start("TestModel/E2E-1B").await;
    world.endpoint = Some(mock.base_url());
    world.model_name = Some("TestModel/E2E-1B".to_string());
    world.mock = Some(mock);
    // Lemonade is the engine that publishes the version, so the record is the one
    // it would leave.
    world.register_mock_service_with(ServiceRecordOptions {
        engine: "lemonade",
        backend_rocm_version,
        ..ServiceRecordOptions::default()
    });
}

#[given("a served model whose backend was built for ROCm 7.13.0")]
async fn setup_served_model_with_backend_rocm_version(world: &mut E2eWorld) {
    plant_ready_record_with_backend_rocm_version(world, Some("7.13.0")).await;
}

#[given("a served model that has not reported a backend ROCm version")]
async fn setup_served_model_without_backend_rocm_version(world: &mut E2eWorld) {
    plant_ready_record_with_backend_rocm_version(world, None).await;
}

/// The `rocm services list` block of the planted service, so a check reads that
/// service's own lines and not another's.
fn planted_service_block(stdout: &str) -> &str {
    stdout
        .split("\n- ")
        .find(|block| block.starts_with("e2e-mock"))
        .unwrap_or_else(|| panic!("the planted service is not in the list:\n{stdout}"))
}

#[then("the list names ROCm 7.13.0 as the version of that server's backend")]
async fn assert_list_names_backend_rocm_version(world: &mut E2eWorld) {
    let stdout = world
        .cli_output
        .as_deref()
        .expect("no CLI output captured - did the When step run?");
    let block = planted_service_block(stdout);
    assert!(
        block.lines().any(|line| line == "  backend ROCm: 7.13.0"),
        "the service's block must carry the backend's ROCm version:\n{block}"
    );
}

#[then("the list names no ROCm version for that server's backend")]
async fn assert_list_names_no_backend_rocm_version(world: &mut E2eWorld) {
    let stdout = world
        .cli_output
        .as_deref()
        .expect("no CLI output captured - did the When step run?");
    let block = planted_service_block(stdout);
    // The premise: the planted record is listed, so an absent row is the record's
    // doing and not a service that fell out of the list.
    assert!(
        block.contains("  status: "),
        "the planted service must be listed with its lines:\n{block}"
    );
    assert!(
        !block.contains("backend ROCm"),
        "a server that reported no version gets no backend ROCm row:\n{block}"
    );
}

/// The two helps `serve-93` reads, kept in `cli_output` under one header line each so a
/// check can read one command's help without the other's.
const SERVE_HELP_HEADER: &str = "==== rocm serve --help ====";
const SERVICES_LIST_HELP_HEADER: &str = "==== rocm services list --help ====";

#[when("the user reads the help of the serve and services list commands")]
async fn read_serve_and_services_list_help(world: &mut E2eWorld) {
    let serve = crate::run_rocm_ok(world, &["serve", "--help"]);
    let list = crate::run_rocm_ok(world, &["services", "list", "--help"]);
    world.cli_output = Some(format!(
        "{SERVE_HELP_HEADER}\n{serve}\n{SERVICES_LIST_HELP_HEADER}\n{list}"
    ));
}

/// Each help with its whitespace collapsed, because clap wraps help at the terminal
/// width and a sentence can straddle the break.
fn flattened_serve_and_services_list_helps(world: &E2eWorld) -> [(&'static str, String); 2] {
    let both = world
        .cli_output
        .as_deref()
        .expect("no help captured - did the When step run?");
    let (serve, list) = both
        .split_once(SERVICES_LIST_HELP_HEADER)
        .expect("the captured help has no services list section");
    let flat = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
    [
        ("rocm serve --help", flat(serve)),
        ("rocm services list --help", flat(list)),
    ]
}

#[then("both helps say the backend ROCm version can differ from the active runtime's")]
async fn assert_helps_say_backend_rocm_version_can_differ(world: &mut E2eWorld) {
    for (name, help) in flattened_serve_and_services_list_helps(world) {
        assert!(
            help.contains("can differ from the active runtime's"),
            "`{name}` does not say the backend ROCm version can differ from the active runtime's:\n{help}"
        );
    }
}

#[then("both helps name the runtime list as where the active runtime is shown")]
async fn assert_helps_name_the_runtime_list(world: &mut E2eWorld) {
    for (name, help) in flattened_serve_and_services_list_helps(world) {
        assert!(
            help.contains("`rocm runtimes list` shows"),
            "`{name}` does not name `rocm runtimes list` as where the active runtime is shown:\n{help}"
        );
    }
}

#[then("the runtime list the helps name runs and says which runtime is active")]
async fn assert_runtime_list_runs_and_names_the_active_runtime(world: &mut E2eWorld) {
    // On a host with no runtime the line still has to be there, saying none is
    // active: the listing that marks a runtime active is runtime-lifecycle-27's.
    let out = crate::run_rocm_ok(world, &["runtimes", "list"]);
    assert!(
        out.contains("active_runtime_key:"),
        "`rocm runtimes list` does not say which runtime is active:\n{out}"
    );
}

#[given("the served model has been detected")]
async fn setup_model_detected(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
    let model = world.model_name.as_deref().unwrap_or("");
    assert!(
        stdout.contains(model),
        "model {model} not found in services:\n{stdout}"
    );
}

// ── When ───────────────────────────────────────────────────────────

/// The catalog alias the short-name scenarios (serve-01, serve-02) ask for, held
/// in one place so the Then step can say whether it was expanded without
/// repeating the literal.
const SHORT_NAME_UNDER_TEST: &str = "qwen2.5";

#[when("the user serves a model using its short name")]
async fn user_serves_short_name(world: &mut E2eWorld) {
    let engine = "vllm";
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["serve", SHORT_NAME_UNDER_TEST, "--engine", engine]);
    // stderr and the exit code ride along so a run that stopped on a refusal reads
    // as one in the Then step, instead of as "the name was not expanded".
    world.serve_runs = Some(vec![ServeRun {
        engine: engine.to_owned(),
        stdout,
        stderr,
        rc,
    }]);
}

#[when("the user serves the same short name with different engines")]
async fn user_serves_multiple_engines(world: &mut E2eWorld) {
    let mut runs = Vec::new();
    for engine in ["lemonade", "vllm"] {
        let (stdout, stderr, rc) =
            crate::run_rocm(world, &["serve", SHORT_NAME_UNDER_TEST, "--engine", engine]);
        runs.push(ServeRun {
            engine: engine.to_owned(),
            stdout,
            stderr,
            rc,
        });
    }
    world.serve_runs = Some(runs);
}

#[when("the user lists running services")]
async fn user_lists_services(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
    world.cli_output = Some(stdout);
}

#[when("the user lists recommended models")]
async fn user_lists_recommended_models(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(world, &["model"]);
    world.cli_output = Some(stdout);
}

#[when("the user serves a model without specifying an engine")]
async fn user_serves_default_engine(world: &mut E2eWorld) {
    // This scenario tests automatic *engine selection* — a platform-agnostic
    // behaviour. Omit `--engine` so the CLI picks the engine itself (the behaviour
    // under test), and serve by canonical ID (not the `qwen2.5` alias, which would
    // also depend on EAI-7219).
    //
    // Selection is RECIPE-driven, not platform-driven: `rocm serve <model>` with
    // no `--engine` resolves the request to the recipe's preferred model+engine,
    // which may differ from what was requested (e.g. Qwen2.5-1.5B → a GGUF recipe
    // on lemonade). So the readiness wait must key on the model the CLI ACTUALLY
    // resolved (parsed from the serve plan), not the requested one — hardcoding the
    // requested model made this time out on hosts where the recipe resolved to a
    // different model, for reasons unrelated to engine selection.
    //
    // Uses `default_engine_serve_target` (a lemonade-preferred model), NOT
    // `host_serve_target`: the model here drives engine resolution, and the xfail
    // matrix requires this to resolve to lemonade on Instinct (EAI-7052). See that
    // fn's doc comment.
    let model = default_engine_serve_target();
    let device_state = ensure_serve_port_free().await;
    let (stdout, stderr, rc) = crate::run_rocm_bounded(
        world,
        &["serve", model, "--managed"],
        e2e_cucumber::serve_log::serve_cli_budget(serve_timeout_for(world)),
    );
    // The model the CLI resolved (what actually gets served) can differ from the
    // requested id, so downstream reachability/readiness checks must look for the
    // resolved model on the shared port; fall back to the requested id.
    let served = resolved_model(&stdout).unwrap_or(model).to_string();
    let ready_substr = ready_substr_for(&served).to_string();
    let models_url = served_models_url(&stdout);
    world.endpoint = Some(served_base_url(&stdout));
    world.model_name = Some(served);
    // Both streams and the rc are carried on the World so whichever Then step
    // fires can explain itself: the scenarios behind this step assert on the
    // engine the plan named and on reachability, and each of those reports the
    // serve output when it fails.
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
    // A non-zero rc is deliberately NOT failed here. This is a `When`: the CLI
    // still printed the plan line the scenario is about, so failing on the exit
    // code would pre-empt the Then step that names the actual disagreement with a
    // blunter message. The other outcome — an exit-0 serve whose endpoint never
    // answers — has no Then step to catch it, so this step reports it, with the
    // same evidence a GPU serve collects rather than the bare timeout line that
    // left #260 undiagnosable.
    //
    // Wait for THE RESOLVED model specifically (not just any 200) — the shared serve
    // port may still answer from a prior scenario's leaked serve, and a
    // model-agnostic wait would then proceed against the wrong server.
    let timeout_secs = serve_timeout_for(world);
    if rc == 0 && !model_is_ready(&models_url, Some(&ready_substr), timeout_secs).await {
        let headline = stall_headline(
            &format!("`rocm serve {model} --managed`"),
            &models_url,
            &ready_substr,
            timeout_secs,
        );
        let stdout = world.cli_output.clone().unwrap_or_default();
        let stderr = world.cli_stderr.clone().unwrap_or_default();
        panic!(
            "{}",
            serve_failure_evidence(
                world,
                reported_engine(&stdout),
                &headline,
                &device_state,
                &stdout,
                &stderr,
            )
            .await
        );
    }
}

#[when("the user serves a vLLM-capable model without specifying an engine")]
async fn user_serves_vllm_capable_default(world: &mut E2eWorld) {
    // Use a vLLM-capable (safetensors) model so the GPU-family default can apply;
    // a GGUF-only model would legitimately fall through to lemonade regardless of
    // platform. Qwen2.5-0.5B is the smallest vLLM-preferred catalog entry. Omit
    // `--engine` so the CLI's own default selection is what's exercised.
    ensure_serve_port_free().await;
    let (stdout, stderr, rc) = crate::run_rocm_bounded(
        world,
        &["serve", "Qwen/Qwen2.5-0.5B-Instruct", "--managed"],
        e2e_cucumber::serve_log::serve_cli_budget(serve_timeout_for(world)),
    );
    world.cli_output = Some(stdout);
    // See the note in user_serves_default_engine: the rc is asserted later, so
    // stderr must be carried along to explain a non-zero one.
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[given("Lemonade preparation cannot complete")]
async fn lemonade_preparation_cannot_complete(world: &mut E2eWorld) {
    world.command_env.push((
        "ROCM_E2E_LEMONADE_BACKEND_INSTALL_FAILURE",
        "repeated".into(),
    ));
}

#[when("the user serves a model with Lemonade")]
async fn user_serves_with_failing_lemonade_preparation(world: &mut E2eWorld) {
    // Timed, because serve-88 is about *when* the refusal arrives: a backend
    // that will not run has to be reported by the test run rather than waited
    // out by a readiness poll. Scenarios that do not care ignore the reading.
    let started = Instant::now();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            "Qwen3-0.6B-GGUF",
            "--engine",
            "lemonade",
            "--managed",
        ],
    );
    world.cli_elapsed = Some(started.elapsed());
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user serves a model with automatic port selection")]
async fn user_serves_with_automatic_port(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["serve", model, "--engine", engine, "--managed"]);
    world.automatic_port_guard.take();
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// ROCMAI-863: serve a real safetensors-only `owner/repo` rather than a made-up
/// one, so the scenario covers the case users hit. There is no GGUF for Lemonade
/// to serve under any variant — the refusal is the only correct outcome, and it
/// must arrive on the terminal, not in a log nobody reads. `--managed` is what
/// `rocm serve` does by default; naming it keeps the scenario on the path the
/// report describes.
///
/// The id must be one the catalog has NO recipe for. The original report named
/// `Qwen/Qwen2.5-1.5B-Instruct`, but #1044 gave that one a per-engine recipe
/// resolving to `...-GGUF:Q4_K_M`, so the variant arrives from the catalog, the
/// refusal correctly does not fire, and the scenario silently inverted — it
/// served, exited 0, and only the GPU lane noticed. The assertion below keeps
/// that from recurring quietly if this id ever gains a recipe too.
const HF_REPO_WITHOUT_VARIANT: &str = "Qwen/Qwen2.5-3B-Instruct";

#[when("the user serves a Hugging Face repo with no quantization variant on Lemonade")]
async fn user_serves_hf_repo_without_variant(world: &mut E2eWorld) {
    assert!(
        !rocm_core::model_catalog::builtin_model_recipes()
            .iter()
            .any(|recipe| recipe.matches_ref(HF_REPO_WITHOUT_VARIANT)),
        "{HF_REPO_WITHOUT_VARIANT} now has a catalog recipe, which supplies the \
         quantization variant this scenario exists to see refused; pick an id \
         the catalog has no recipe for"
    );
    // The engine install this serve performs first now test-runs the llama.cpp
    // backend it picked, and refuses when that backend lists no GPU device
    // (ROCMAI-545). On the Strix Halo Windows runner the ROCm llama.cpp build
    // that `lemond` reports as best supported prints `Available devices:` and
    // then `(none)`, so that refusal fires and this scenario's own refusal --
    // the one about a missing GGUF variant -- never gets to. That is the same
    // class of pre-emption the `@requires-gpu` tag was added for ("a host with
    // no usable GPU is turned away earlier, for that reason instead"), except
    // the harness's capability probe sees the iGPU that llama.cpp does not.
    //
    // Turning the backend test run off here is therefore not hiding its
    // finding: this scenario asserts a refusal raised while planning the serve,
    // and nothing it checks depends on the backend being able to serve. The
    // check keeps its own scenarios (`backend_crashes_when_run` and
    // `backend_reports_no_gpu` below), which assert it on a planted stand-in.
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN", "1".into()));
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            HF_REPO_WITHOUT_VARIANT,
            "--engine",
            "lemonade",
            "--managed",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The refusal has to say what would work, not just that this did not. The
/// `owner/repo:<variant>` form is the way out, and it is what the user retypes.
#[then("the user is told the model needs an explicit GGUF variant")]
async fn assert_told_to_name_a_gguf_variant(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("`owner/repo:<variant>`"),
        "expected the refusal to name the form that would work, got:\n{output}"
    );
}

/// The discriminating assertion for the second half of ROCMAI-863. The old
/// refusal offered `<model>:Q4_K_M`, a quantization nothing had looked for — on
/// a safetensors-only repo that advice fails again, and the user is no better
/// off than before. Asserted as an absence, because a wording pin would certify
/// whatever text happened to be there rather than that it stopped guessing.
#[then("no quantization is suggested for a repo the CLI has not inspected")]
async fn assert_no_quantization_suggested(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        !output.contains("Q4_K_M") && !output.contains("Q4_0"),
        "the refusal must not name a quantization this repo was never checked for, got:\n{output}"
    );
}

#[when("the user sends a chat completion request")]
async fn user_sends_completion(world: &mut E2eWorld) {
    crate::send_chat(world).await;
}

/// Arm the debug/test VRAM hook so the *selected* GPU is reported nearly full.
/// The GPU lane's real cards are comfortably free, so the serve-plan low-VRAM
/// OOM warning is otherwise unreachable in E2E; this makes it deterministic
/// without touching the device the engine actually launches on. Consumed by the
/// following serve via `run_rocm_with_scenario_env`.
#[given("the selected GPU is reported nearly out of VRAM")]
async fn selected_gpu_nearly_out_of_vram(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_E2E_FORCE_LOW_VRAM", "0".into()));
}

/// Preview a vLLM serve plan pinned to the nearly-full GPU. `--managed`
/// backgrounds the supervisor (teardown stops it), so this returns once the plan
/// has printed and the service has launched — the plan text is what the scenario
/// inspects. The engine still launches against the real, free device.
#[when("the user previews a vLLM serve plan pinned to that GPU")]
async fn user_previews_vllm_low_vram_serve_plan(world: &mut E2eWorld) {
    let before_launch = ensure_serve_port_free().await;
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "--engine",
            "vllm",
            "--gpu",
            "0",
            "--managed",
        ],
    );
    // A launch that failed leaves the reason in the CLI's output, but not who
    // held the port the engine could not bind: read that now, while the engine
    // that failed is only just gone, and keep it for the assertion to quote.
    if rc != 0 {
        let at_failure = e2e_cucumber::host_state::capture_async()
            .await
            .render("after the failed launch");
        world.serve_host_state = Some(format!("{before_launch}\n{at_failure}"));
    } else {
        world.serve_host_state = None;
    }
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The serve must have actually launched, not just printed a plausible plan: a
/// non-zero rc after a good plan-print would otherwise go undetected since this
/// scenario only inspects the plan lines (mirrors `assert_vllm_default`).
///
/// This step states the scenario's *premise*, not its verdict: the low-VRAM
/// warning itself is long-standing behaviour, so the warning text alone proves
/// nothing about the vLLM guidance this scenario exists for — that is
/// `assert_serve_plan_names_memory_knob`'s job. What it does pin is that the
/// warning names the GPU the serve was *pinned to* (`--gpu 0`), so a warning
/// raised for some other device cannot stand in for the premise.
#[then("the serve plan warns the GPU is low on VRAM")]
async fn assert_serve_plan_low_vram_warning(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no serve output");
    let rc = world.cli_rc.expect("no serve rc recorded");
    assert!(
        rc == 0,
        "{}\n{}",
        e2e_cucumber::cli_failure_report(
            &[
                "serve",
                "<vllm model>",
                "--engine",
                "vllm",
                "--gpu",
                "0",
                "--managed",
            ],
            rc,
            output,
            world.cli_stderr.as_deref().unwrap_or(""),
        ),
        world
            .serve_host_state
            .as_deref()
            .unwrap_or("(no host state recorded)"),
    );
    assert!(
        output.contains("serving may fail on VRAM"),
        "expected a low-VRAM serve-plan warning, got:\n{output}"
    );
    assert!(
        output.contains("GPU 0 has only"),
        "the low-VRAM warning must be about the pinned GPU 0, got:\n{output}"
    );
}

/// The scenario's discriminating assertion — the behaviour added for EAI-8058.
///
/// Matching the flag name alone would be too weak to be that: `rocm serve` echoes
/// engine recipe flags in the same plan, so a `--gpu-memory-utilization` the user
/// passed themselves would satisfy it. Require the note's own explanation of *why*
/// a busy GPU OOMs (vLLM's fixed total-VRAM reservation) alongside the flag, so
/// only the pre-launch hint can satisfy this step.
#[then("the serve plan explains how to lower vLLM's memory reservation")]
async fn assert_serve_plan_names_memory_knob(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no serve output");
    assert!(
        output.contains("--gpu-memory-utilization"),
        "expected the vLLM memory-utilization note in the serve plan, got:\n{output}"
    );
    assert!(
        output.contains("vLLM reserves ~90%"),
        "the note must explain vLLM's total-VRAM reservation, not merely name the flag, got:\n{output}"
    );
}

/// Serve under the GPU-required default (no `--device`), pinning the engine to the
/// host's effective serve engine so the serve reaches GPU enforcement rather than
/// tripping on engine selection.
#[when("the user serves a model under the GPU-required default")]
async fn user_serves_gpu_required(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let (stdout, stderr, rc) = crate::run_rocm(world, &["serve", model, "--engine", engine]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve with a negative `--temperature` in the space form. The value parser
/// runs inside argument parsing, before engine selection or any GPU pre-flight,
/// so a bogus model name never gets that far — the refusal needs no GPU and no
/// engine, which is what lets this scenario gate every PR.
#[when("the user serves a model with a negative sampling temperature")]
async fn user_serves_negative_temperature(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &["serve", "sampling-check-model", "--temperature", "-1"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// A gated AIM catalog entry (`requires_hf_token`), with a profile for a Radeon
/// PRO W7900 (`gfx110X-all`). The token check runs before GPU detection and
/// Docker, so no engine or GPU is needed to reach it.
const GATED_AIM_MODEL: &str = "meta-llama/Llama-3.1-8B-Instruct";

/// An AIM image with profiles for Radeon (`gfx110X-all`, `gfx120X-all`) only.
const RADEON_AIM_MODEL: &str = "Qwen/Qwen3.5-9B";

/// An AIM image that needs 8 GPUs on an Instinct MI300X.
const EIGHT_GPU_AIM_MODEL: &str = "deepseek-ai/DeepSeek-R1";

/// Put a `docker` that always fails first on `PATH` and have it log every call to
/// a file in the scenario root, so a refused serve can be shown never to have
/// reached Docker (not even `docker info`).
#[given("Docker is watched for any call")]
async fn docker_is_watched(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .to_path_buf();
    let bin_dir = root.join("watched-docker-bin");
    crate::install_fixture_binary(
        "fake-docker",
        &bin_dir.join(e2e_cucumber::fixture_binary::fixture_target_name("docker")),
    );
    let mut path = std::ffi::OsString::from(&bin_dir);
    path.push(if cfg!(windows) { ";" } else { ":" });
    path.push(std::env::var_os("PATH").unwrap_or_default());
    world.command_env.push(("PATH", path));
    world
        .command_env
        .push(("FAKE_DOCKER_LOG", docker_call_log(world).into_os_string()));
}

fn docker_call_log(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("docker-calls.log")
}

/// Plant one GPU in the simulated kernel topology (`ROCM_CLI_TEST_HOST_ROOT`, honoured
/// by `e2e-test-hooks` builds) so the family the CLI detects does not depend on the
/// runner's hardware. `gfx_target_version` is the kernel's decimal encoding.
fn plant_single_gpu(world: &mut E2eWorld, gfx_target_version: u32) {
    let host_root = planted_host_root(world);
    let node = host_root.join("sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create the planted KFD node");
    // `cpu_cores_count 0` with a nonzero `simd_count` makes the node a GPU.
    std::fs::write(
        node.join("properties"),
        format!("cpu_cores_count 0\nsimd_count 56\ngfx_target_version {gfx_target_version}\n"),
    )
    .expect("failed to write the planted KFD node properties");
    use_planted_host_root(world);
}

/// gfx942, TheRock family `gfx94X-dcgpu`.
#[given("a host whose only GPU is an AMD Instinct MI300X")]
async fn host_with_an_mi300x(world: &mut E2eWorld) {
    plant_single_gpu(world, 90402);
}

/// gfx1100, TheRock family `gfx110X-all`.
#[given("a host whose only GPU is an AMD Radeon PRO W7900")]
async fn host_with_a_w7900(world: &mut E2eWorld) {
    plant_single_gpu(world, 110_000);
}

/// A Renoir/Cezanne laptop, planted under the simulated host root: the Vega
/// iGPU is on the PCI bus and bound to `amdgpu`, and the kernel's KFD topology
/// lists **only a CPU node** for it.
///
/// Not `plant_single_gpu`: that writes a KFD GPU node, which is precisely the
/// thing this host does not have. With no compute node the target can only be
/// named by the DRM `ip_discovery` read (GC 9.0.12 -> `gfx90c`), and the usable
/// GPU count can only come from `combine_amd_gpu_counts`' zero-KFD fallback to
/// the DRM card count. Both are driven off this one directory, which is what
/// makes the scenario a statement about one host rather than two.
fn plant_gfx90c_apu_without_a_kfd_node(world: &mut E2eWorld) {
    let host_root = planted_host_root(world);
    let device = host_root.join("sys/class/drm/card0/device");
    std::fs::create_dir_all(&device).expect("failed to create the planted DRM card");
    std::fs::write(device.join("vendor"), "0x1002\n").expect("failed to write the planted vendor");
    let gc = device.join("ip_discovery/die/0/GC/0");
    std::fs::create_dir_all(&gc).expect("failed to create the planted GC IP block");
    for (file, value) in [("major", "9"), ("minor", "0"), ("revision", "12")] {
        std::fs::write(gc.join(file), value).expect("failed to write the planted GC IP version");
    }
    let cpu_node = host_root.join("sys/class/kfd/kfd/topology/nodes/0");
    std::fs::create_dir_all(&cpu_node).expect("failed to create the planted KFD node");
    std::fs::write(
        cpu_node.join("properties"),
        "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n",
    )
    .expect("failed to write the planted KFD node properties");
    use_planted_host_root(world);
}

/// Where a scenario's simulated `/` lives, by the same convention
/// [`plant_single_gpu`] uses.
fn planted_host_root(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("host-root")
}

/// Point the *next* `rocm` invocation at the planted host.
///
/// Needed once per invocation: `run_rocm_with_scenario_env` takes
/// `world.command_env` by `mem::take`, so a step that runs two commands would
/// silently run the second one against the real machine — which for this
/// scenario would mean asserting the serve pre-flight's answer for the runner's
/// own hardware instead of for the host the refusal was printed on.
fn use_planted_host_root(world: &mut E2eWorld) {
    let host_root = planted_host_root(world);
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()));
}

#[given("a host whose only GPU is a gfx90c Vega iGPU the kernel reports no compute node for")]
async fn host_with_a_kfd_less_gfx90c(world: &mut E2eWorld) {
    plant_gfx90c_apu_without_a_kfd_node(world);
}

/// Take the route the CLI itself sends this host down: let the SDK install
/// refuse, then run the command that refusal names.
///
/// Both halves run against the same planted host, in order, so the scenario
/// cannot pass by printing the advice on one machine and testing it on another.
/// `--gpu 99` is what makes the result readable: it is validated *after* the
/// no-usable-GPU pre-flight and reports the ordinals that pre-flight resolved,
/// turning "the host was accepted" into something the output states rather than
/// something inferred from the absence of a refusal. The model ref is arbitrary
/// and nothing is launched: both bails are reached before any runtime or engine
/// work.
#[when("the user is told to serve on Lemonade because this GPU has no ROCm build")]
async fn user_follows_the_lemonade_advice(world: &mut E2eWorld) {
    let (install_stdout, install_stderr, install_rc) =
        crate::run_rocm_with_scenario_env(world, &["install", "sdk", "--dry-run"]);
    let refusal = format!("{install_stdout}\n{install_stderr}");
    assert_ne!(
        install_rc, 0,
        "a gfx90c host has no ROCm SDK build to install:\n{refusal}"
    );
    assert!(
        refusal.contains("gfx90c") && refusal.contains("rocm serve <model> --engine lemonade"),
        "the planted host must be detected as gfx90c and advised to serve on \
         Lemonade; without that this scenario is testing nothing:\n{refusal}"
    );

    use_planted_host_root(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &["serve", "some-model", "--engine", "lemonade", "--gpu", "99"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("serving got past the no-GPU pre-flight and reported this host's usable GPU")]
async fn assert_serve_accepted_the_drm_only_gpu(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        !output.contains("no usable AMD GPU"),
        "`rocm install sdk` told this host to run `rocm serve --engine lemonade`, \
         and serve's pre-flight refused it for having no GPU - advice that cannot \
         clear the condition it was printed for:\n{output}"
    );
    assert!(
        output.contains("--gpu index 99 is not present on this host")
            && output.contains("usable GPU indices: [0]"),
        "the pre-flight must have resolved exactly the iGPU's ordinal, and said \
         so where `--gpu` is validated:\n{output}"
    );
}

fn run_serve_aim(world: &mut E2eWorld, args: &[&str]) {
    let mut full = vec!["serve"];
    full.extend_from_slice(args);
    full.extend_from_slice(&["--engine", "aim"]);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &full);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user serves a gated AIM model without passing a Hugging Face token")]
async fn user_serves_gated_aim_without_token(world: &mut E2eWorld) {
    run_serve_aim(world, &[GATED_AIM_MODEL]);
}

#[when(
    "the user serves a gated AIM model with an exported Hugging Face token while every GPU is masked"
)]
async fn user_serves_gated_aim_with_token(world: &mut E2eWorld) {
    world
        .command_env
        .push(("HF_TOKEN", "hf_e2e_placeholder".into()));
    // An empty mask hides every device, so a GPU host presents as having none usable.
    world.command_env.push(("HIP_VISIBLE_DEVICES", "".into()));
    run_serve_aim(world, &[GATED_AIM_MODEL, "--engine-env", "HF_TOKEN"]);
}

#[when("the user serves a Radeon-only AIM image")]
async fn user_serves_radeon_only_aim(world: &mut E2eWorld) {
    run_serve_aim(world, &[RADEON_AIM_MODEL]);
}

#[when("the user serves an AIM image that needs eight GPUs")]
async fn user_serves_eight_gpu_aim(world: &mut E2eWorld) {
    run_serve_aim(world, &[EIGHT_GPU_AIM_MODEL]);
}

/// Serve with every GPU hidden from the CLI and engine via an empty
/// `HIP_VISIBLE_DEVICES`, so a GPU host presents as having no usable device.
#[when("the user serves a model with every GPU masked from view")]
async fn user_serves_with_masked_gpus(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &["serve", model, "--engine", engine],
        &[("HIP_VISIBLE_DEVICES", "")],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve pinned to a GPU ordinal far beyond any real device count, so the request
/// names a device that does not exist on the host.
#[when("the user serves a model pinned to a GPU index that does not exist")]
async fn user_serves_absent_gpu_index(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["serve", model, "--engine", engine, "--gpu", "99"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve bound to a public (non-loopback) interface without the public-bind
/// opt-in. The bind-host validation is the first thing `serve` does — before any
/// engine, model, or GPU work — so this refusal is observable with no GPU (mock
/// lane). The model name is arbitrary; the refusal happens before it is resolved.
#[when("the user serves a model bound to a public interface without allowing public binding")]
async fn user_serves_public_bind_no_optin(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["serve", "some-model", "--host", "0.0.0.0"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// `localhost` is loopback (`is_public_bind_host` returns false, so no
/// `--allow-public-bind` opt-in is required) but is not the canonical
/// `127.0.0.1` `validate_port_request` requires for automatic port selection.
/// This isolates the host-vs-port-explicitness check from the separate
/// public-bind-opt-in check `networking-03` already covers.
#[when("the user serves a model bound to a non-canonical host without an explicit port")]
async fn user_serves_non_canonical_host_no_port(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["serve", "some-model", "--host", "localhost"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// `--port 0` is rejected by `serve_port::parse_serve_port`'s own range check,
/// which also covers 65536 and non-numeric values via the same message.
#[when("the user serves a model with an out-of-range port")]
async fn user_serves_invalid_port(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["serve", "some-model", "--port", "0"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Run `rocm serve` for the host's own model and engine with the automatic scan
/// window set to `window`, over whatever the lane's block already says.
fn run_automatic_serve_in_window(world: &E2eWorld, window: &str) -> (String, String, i32) {
    let (model, engine, _) = host_serve_target();
    // Bounded like every real serve: if the window were ignored and the serve
    // carried on, this must fail the scenario, not stall the lane.
    crate::run_rocm_bounded_with_env(
        world,
        &["serve", model, "--engine", engine, "--managed"],
        &[(e2e_cucumber::port_block::SERVE_PORT_RANGE_ENV, window)],
        e2e_cucumber::serve_log::serve_cli_budget(serve_timeout_for(world)),
    )
}

/// A reversed window: refused by the CLI's own parse, which names the variable.
#[when("the user serves a model with automatic port selection and a malformed port window")]
async fn user_serves_with_a_malformed_window(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = run_automatic_serve_in_window(world, "12019-12000");
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// A window of only the port the occupied-port step holds: the scan has no other
/// port to move to.
#[when("the user serves a model with automatic port selection in a window of only that port")]
async fn user_serves_with_a_one_port_window(world: &mut E2eWorld) {
    let port = serve_port();
    let (stdout, stderr, rc) = run_automatic_serve_in_window(world, &format!("{port}-{port}"));
    world.automatic_port_guard.take();
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the user is told the port window must be a first and a last port")]
async fn assert_malformed_window_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains(&format!(
            "{} must be FIRST-LAST",
            e2e_cucumber::port_block::SERVE_PORT_RANGE_ENV
        )),
        "expected the window message naming the variable, got:\n{output}"
    );
}

#[then("the user is told no port in that window is free")]
async fn assert_window_exhausted_message(world: &mut E2eWorld) {
    let port = serve_port();
    let output = serve_output(world);
    assert!(
        output.contains(&format!("no free TCP port for 127.0.0.1 in {port}-{port}")),
        "expected the exhausted-window message naming {port}-{port}, got:\n{output}"
    );
}

#[when("the user serves a model explicitly on the reserved port")]
async fn user_serves_explicit_reserved_port(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let port = serve_port().to_string();
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "serve",
            model,
            "--engine",
            engine,
            "--managed",
            "--port",
            &port,
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Same CLI invocation as [`user_serves_explicit_reserved_port`]; the two
/// scenarios differ only in what is holding the port (a plain listener here,
/// vs. a live managed-service record there), which `resolve_serve_port`
/// routes to two different refusal messages.
#[when("the user serves a model explicitly on the occupied port")]
async fn user_serves_explicit_occupied_port(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let port = serve_port().to_string();
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "serve",
            model,
            "--engine",
            engine,
            "--managed",
            "--port",
            &port,
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve naming both a runtime and an environment. These are mutually exclusive
/// selectors, rejected during argument parsing before any engine or GPU work, so
/// the refusal is observable with no GPU (mock lane).
#[when("the user serves a model selecting both a runtime and an environment")]
async fn user_serves_runtime_and_env(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "serve",
            "some-model",
            "--runtime-id",
            "therock-release:gfx942",
            "--env-id",
            "some-env",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve pinned to GPU ordinal 1 while an active visibility mask
/// (`HIP_VISIBLE_DEVICES=0`) hides every device except ordinal 0. On a multi-GPU
/// host ordinal 1 exists but is masked out, so the CLI must reject it against the
/// visible set (EAI-7194). The mask names device 0, which every GPU host has, so
/// the visible set resolves on a single-GPU host as well and ordinal 1 is refused
/// against it there too — which is why this scenario needs no multi-GPU gate.
/// Either way the serve must be refused rather than remapped onto the one visible
/// device.
#[when("the user serves a model pinned to a GPU hidden by the visibility mask")]
async fn user_serves_masked_gpu_index(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &["serve", model, "--engine", engine, "--gpu", "1"],
        &[("HIP_VISIBLE_DEVICES", "0")],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve pinned to GPU ordinal 1 while `ROCR_VISIBLE_DEVICES=1` hides every
/// device except the physical ordinal 1. ROCr re-indexes that survivor to HIP
/// ordinal 0, so ordinal 1 is outside the visible HIP set and must be refused
/// (EAI-7194) — not read as the physical token and wrongly accepted.
///
/// `@requires-multi-gpu`, because on a single-GPU host the mask token names a
/// device that is not there: the visible set cannot be resolved and `--gpu`
/// validation falls back to amd-smi's best-effort count, which does not honour
/// the mask — so the outcome there depends on whether amd-smi is installed
/// rather than on the mask. See the scenario comment in
/// `features/model_serving.feature` for the full note on that gap.
#[when("the user serves a model pinned past the ROCR-reindexed visible set")]
async fn user_serves_rocr_reindexed_gpu_index(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &["serve", model, "--engine", engine, "--gpu", "1"],
        &[("ROCR_VISIBLE_DEVICES", "1")],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve with both visibility variables set: `ROCR_VISIBLE_DEVICES=` hides every
/// device at the ROCr level, and `HIP_VISIBLE_DEVICES=0` names an ordinal in the
/// (now empty) set ROCr leaves behind. The two compose in that order, so the HIP
/// mask cannot resurrect a device and the GPU-required serve must refuse
/// (EAI-7194) — not read the HIP mask as though it were the only one set.
#[when("the user serves a model with ROCR hiding every GPU a HIP mask names")]
async fn user_serves_with_rocr_hiding_hip_named_gpus(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &["serve", model, "--engine", engine],
        &[("ROCR_VISIBLE_DEVICES", ""), ("HIP_VISIBLE_DEVICES", "0")],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the user is told to allow public binding first")]
async fn assert_public_bind_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("--allow-public-bind"),
        "expected guidance to pass --allow-public-bind, got:\n{output}"
    );
}

#[then("the user is told to pass an explicit port for that host")]
async fn assert_custom_host_needs_port_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("needs an explicit `--port"),
        "expected a message asking for an explicit --port, got:\n{output}"
    );
}

#[then("the user is told the port must be between 1 and 65535")]
async fn assert_invalid_port_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("port must be a number between 1 and 65535"),
        "expected the port range message, got:\n{output}"
    );
}

#[then("the user is told to stop the service holding that port")]
async fn assert_port_reserved_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("is already reserved by managed service e2e-mock")
            && output.contains("rocm services stop e2e-mock --yes"),
        "expected the port-reserved message naming e2e-mock, got:\n{output}"
    );
}

// The advice after "Choose a free `--port`" (omit `--port` to scan from the window's
// first port, or nothing when `ROCM_CLI_SERVE_PORT_RANGE` is malformed) is proven by
// `the_occupied_explicit_port_advice_starts_at_the_window` (the start it names) and
// `the_occupied_explicit_port_advice_does_not_send_the_user_to_a_refused_automatic_serve`
// (no advice that would fail) and that the scan stays in the window by
// `automatic_scan_stays_inside_the_window_the_variable_names`
// in `apps/rocm/src/serve_port.rs`; this step pins what every lane shares.
#[then("the user is told the port is already in use by another process")]
async fn assert_port_in_use_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains(&format!(
            "127.0.0.1:{} is already in use by another process",
            serve_port()
        )) && output.contains("Choose a free `--port`"),
        "expected the port-in-use message, got:\n{output}"
    );
}

#[then("the user is told the two selectors cannot be combined")]
async fn assert_selector_conflict_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    // clap's conflict error names both flags; assert both appear so a reworded
    // message that still identifies the conflict keeps passing.
    assert!(
        output.contains("--runtime-id") && output.contains("--env-id"),
        "expected a conflict naming --runtime-id and --env-id, got:\n{output}"
    );
}

/// Plant a live managed **vLLM** service for the model the serve under test will
/// ask for.
///
/// `starting` plus this test process's pid keeps the record live through the
/// CLI's liveness overlay, so the reuse pre-gate's live-service term is
/// satisfied and only the terms each scenario is actually testing decide the
/// outcome.
#[given("a live managed vLLM serve is already running")]
async fn plant_live_managed_serve(world: &mut E2eWorld) {
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let services = root.path().join("data").join("services");
    write_service_record_with(
        &services,
        LIVE_REUSE_MODEL,
        65_534,
        ServiceRecordOptions {
            status: "starting",
            startup_phase: Some("initializing"),
            supervisor_pid: std::process::id(),
            engine_pid: Some(std::process::id()),
            ..ServiceRecordOptions::default()
        },
    );
}

/// A live managed vLLM service that was started with the memory default, as
/// `rocm serve` records it: the recipe a launch with nothing else chosen carries
/// on an APU. Reuse compares that recorded recipe with the one the request
/// produces, so this is the server a current build reuses and says so for.
#[given(
    "a live managed vLLM serve that was started with the APU memory default is already running"
)]
async fn plant_live_managed_serve_with_the_default(world: &mut E2eWorld) {
    let recipe = rocm_engine_protocol::EngineRecipeHint {
        contract_version: rocm_engine_protocol::ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
        engine: "vllm".to_owned(),
        required_flags: vec!["--gpu-memory-utilization".to_owned(), "0.3".to_owned()],
        ..rocm_engine_protocol::EngineRecipeHint::default()
    };
    let recipe: &'static str = Box::leak(
        serde_json::to_string(&recipe)
            .expect("the recipe encodes")
            .into_boxed_str(),
    );
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let services = root.path().join("data").join("services");
    write_service_record_with(
        &services,
        LIVE_REUSE_MODEL,
        65_534,
        ServiceRecordOptions {
            status: "starting",
            startup_phase: Some("initializing"),
            supervisor_pid: std::process::id(),
            engine_pid: Some(std::process::id()),
            engine_recipe_json: Some(recipe),
            ..ServiceRecordOptions::default()
        },
    );
}

#[when("the user attaches to that running serve with --verbose")]
async fn attach_to_the_running_serve(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            LIVE_REUSE_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-reuse",
            "--verbose",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then(
    "the serve reports the model is already being served and notes the reservation it runs with"
)]
async fn assert_attached_reuse_notes_the_reservation(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert_eq!(
        world.cli_rc,
        Some(0),
        "reusing a running server succeeds:\n{output}"
    );
    assert!(
        output.contains("model already being served") && output.contains("service_id: e2e-mock"),
        "the serve must report the running server it reused:\n{output}"
    );
    assert_eq!(
        output.matches(SHARED_MEMORY_DEFAULT_NOTE_LINE).count(),
        1,
        "a server started with the default is reused and the output says so:\n{output}"
    );
    // The state the note describes: the reused server's own record, unchanged,
    // holds that reservation.
    assert_eq!(
        recorded_memory_reservations(world),
        vec!["0.3".to_owned()],
        "the note names a reservation the reused server does not have"
    );
}

/// Plant a live managed **Lemonade** service for a model the serve under test
/// will not ask for.
///
/// Lemonade because it is the engine that manages its own runtime: the reuse
/// pre-gate's body calls `ensure_self_managed_engine_ready`, which prints
/// "Preparing lemonade for GPU serving..." and installs. That print is the
/// user-visible evidence that engine work ran, and it is what
/// `assert_no_engine_preparation` looks for.
///
/// The record names the same engine the serve will pass, so the ENGINE is not
/// what holds the pre-gate shut — only [`UNRELATED_LIVE_MODEL`] differing from
/// the served model is. `starting` plus this test process's pid keeps the record
/// live through the CLI's liveness overlay, exactly as the reuse scenario's
/// record does.
#[given("a live managed Lemonade serve for an unrelated model")]
async fn plant_unrelated_live_lemonade_serve(world: &mut E2eWorld) {
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let services = root.path().join("data").join("services");
    write_service_record_with(
        &services,
        UNRELATED_LIVE_MODEL,
        65_533,
        ServiceRecordOptions {
            engine: "lemonade",
            status: "starting",
            startup_phase: Some("initializing"),
            supervisor_pid: std::process::id(),
            engine_pid: Some(std::process::id()),
            ..ServiceRecordOptions::default()
        },
    );
}

/// The install tree whose manifest `recover_setup_runtime_registration` would
/// re-file into the registry, and the registry directory it would write it to.
fn setup_runtime_fixture_paths(world: &E2eWorld) -> (PathBuf, PathBuf) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path();
    (
        root.join("setup-runtime"),
        root.join("data").join("runtimes").join("registry"),
    )
}

/// Makes the refusal's *ordering* observable, which no assertion in serve-28/30/31
/// could do before.
///
/// `rocm serve` resolves its runtime selection with
/// `validate_engine_selection_runtime`, and on the default path (no `--runtime-id`
/// / `--env-id`) that reaches `recover_setup_runtime_registration`, which
/// `create_dir_all`s and writes a runtime registry manifest — and can fail with a
/// manifest error that has nothing to do with the GPU. `serve_cmd.rs`'s comment
/// says in so many words that the call must therefore stay *below* the no-GPU
/// bail. Nothing enforced it: `recover_setup_runtime_registration` returns early
/// when no setup venv is configured, the e2e roots carry none, so moving the call
/// above the bail left every refusal scenario green.
///
/// This plants the one state that makes the write reachable — a configured setup
/// venv holding its own `.rocm-cli-runtime.json` — so the paired `Then` can assert
/// the registry is still empty after the refusal. Move the call above the bail and
/// the manifest appears and that assertion fails.
#[given("setup names an unregistered runtime folder")]
async fn plant_unregistered_setup_runtime(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    let (install_root, registry) = setup_runtime_fixture_paths(world);
    std::fs::create_dir_all(&install_root).expect("failed to create setup runtime root");
    std::fs::write(install_root.join("payload.txt"), "payload")
        .expect("failed to write runtime payload");
    // Black-box: plain JSON matching the CLI's on-disk schemas, not a typed
    // import. The manifest has to pass `validate_runtime_manifest_for_activation`
    // or recovery bails before the write and the scenario proves nothing.
    let manifest = serde_json::json!({
        "runtime_key": "therock-release-gfx942-1.0.0",
        "runtime_id": "therock-release:gfx942",
        "channel": "release",
        "format": "tarball",
        "family": "gfx942",
        "family_source": "manual",
        "version": "1.0.0",
        "install_root": install_root,
        "selected_artifact_url": "https://example.invalid/release-tarball-gfx942.tar.gz",
        "installed_at_unix_ms": 1_700_000_000_000u64,
    });
    std::fs::write(
        install_root.join(".rocm-cli-runtime.json"),
        serde_json::to_string_pretty(&manifest).expect("failed to serialize runtime manifest"),
    )
    .expect("failed to write local runtime manifest");
    std::fs::write(
        root.join("config").join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "setup": { "therock_venv": install_root },
        }))
        .expect("failed to serialize config"),
    )
    .expect("failed to write config");
    // The registry starts empty, and that IS the state under test — assert it
    // rather than assume it, so a fixture that pre-populated it could not make
    // the paired `Then` vacuous in the other direction.
    assert!(
        !registry.is_dir() || std::fs::read_dir(&registry).into_iter().flatten().count() == 0,
        "the runtime registry must start empty for this scenario to mean anything"
    );
}

#[then("no runtime registry manifest was written")]
async fn assert_no_runtime_manifest_written(world: &mut E2eWorld) {
    let (_, registry) = setup_runtime_fixture_paths(world);
    let entries: Vec<String> = std::fs::read_dir(&registry)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.is_empty(),
        "a serve refused for want of a GPU must not have resolved its runtime selection \
         first: `recover_setup_runtime_registration` re-filed {entries:?} into {}. That call \
         belongs below the no-GPU bail — it writes to disk and can fail with a \
         runtime-manifest error in place of the no-GPU message.\n{}",
        registry.display(),
        serve_output(world)
    );
}

/// Serve a Lemonade model under the GPU-required default while the unrelated
/// live service planted above exists. No fault-injection env var: the scripted
/// Lemonade backend failure would waive the very GPU pre-flight this scenario
/// asserts.
#[when("the user serves a different model with Lemonade under the GPU-required default")]
async fn user_serves_other_model_with_unrelated_service_live(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &["serve", LEMONADE_SERVE_TARGET, "--engine", "lemonade"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user opens its interactive serve summary")]
async fn open_reuse_serve_summary(world: &mut E2eWorld) {
    // The synthetic env selection satisfies resolution without installing a
    // runtime. The planted live service is reused rather than launched, so
    // `rocm serve` bypasses the GPU-required pre-flight (a reuse pins no GPU) and
    // reaches the reuse short-circuit on the no-GPU mock host, allocating no GPU
    // memory.
    let mut session = TuiSession::spawn(
        world,
        &[
            "serve",
            LIVE_REUSE_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-reuse",
        ],
    )
    .unwrap_or_else(|error| panic!("failed to open interactive serve summary: {error}"));
    session
        .wait_for_exit(interactive_summary_timeout())
        .await
        .unwrap_or_else(|error| panic!("interactive serve summary failed: {error}"));
    world.tui = Some(session);
}

/// Serve the *same* model the live planted record names, but ask for an API key
/// the running service never had.
///
/// Liveness, engine and canonical model id all match, so the reuse pre-gate's
/// outer condition holds and the record is a candidate — but
/// `managed_service_reuse_refusal` answers `MissingApiKey`, so this invocation
/// cannot actually reuse it and must not be granted the bypass of the
/// no-usable-GPU refusal that a real reuse earns. `--env-id` satisfies model
/// resolution without installing a runtime, the same way the reuse scenario
/// does; captured pipe output rather than a PTY, because the expected outcome
/// is a refusal on stderr and not a deployment summary.
#[when("the user serves that same model with --require-api-key under the GPU-required default")]
async fn user_serves_live_model_requiring_a_key(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "serve",
            LIVE_REUSE_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-reuse",
            "--require-api-key",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve the *same* model the live planted record names, asking for a vLLM
/// tool-call parser the running service was not started with.
///
/// The discriminating step of serve-32. Liveness, engine and canonical model id
/// all match, so the pre-gate's outer condition holds, and `--tool-call-parser`
/// is what makes the *requested* recipe non-null: on vLLM
/// `engine_recipe_with_tool_call_override` synthesizes a hint even for a model
/// that has no catalog recipe. The planted record carries
/// `engine_recipe_json: null`, so `managed_service_reuse_refusal` answers
/// `RecipeMismatch`, this invocation cannot actually reuse the service, and it
/// must not be granted the bypass of the no-usable-GPU refusal.
///
/// Stop `serve()` passing `requested_recipe_json` and the comparison becomes
/// null against null: the bypass is granted, the run reaches
/// `spawn_managed_engine_child`, and that caller's own recipe-mismatch refusal
/// replaces the no-GPU one — which `the user is told no AMD GPU was detected`
/// sees. Every other scenario that plants its server with
/// `plant_live_managed_serve` plants a null recipe against a serve that
/// requests none, so none of them can tell the two apart (the one planted by
/// `plant_live_managed_serve_with_the_default` carries a recipe, for the attach
/// to a server that was started with the APU memory default). `--env-id` satisfies
/// model resolution without installing a runtime, the same way serve-28 and
/// serve-30 do; captured pipe output rather than a PTY, because the expected
/// outcome is a refusal on stderr.
#[when("the user serves that same model with a tool-call parser under the GPU-required default")]
async fn user_serves_live_model_with_a_tool_call_parser(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "serve",
            LIVE_REUSE_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-reuse",
            "--tool-call-parser",
            "hermes",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve the *same* model the live planted record names, pinned to a GPU ordinal
/// the host does not have.
///
/// The discriminating step of serve-31, and it only means anything on a host
/// that has a usable GPU. There the reuse pre-gate must stay shut on
/// `host_has_no_usable_gpu` alone — every other term is satisfied, since the
/// planted record matches on liveness, engine and canonical model id — so
/// `validate_pinned_gpu_index` runs first and refuses ordinal 99 before any
/// engine or registry work. Open the gate (for instance by dropping the host
/// predicate at `serve()`'s call site) and `validate_engine_selection_runtime`
/// runs first instead, re-filing the planted setup manifest into the registry on
/// the way; the paired `no runtime registry manifest was written` is what sees
/// that.
///
/// No `--env-id`, unlike serve-28/30/32: `validate_engine_selection_runtime`
/// only reaches `recover_setup_runtime_registration` when neither
/// `--runtime-id` nor `--env-id` is given, so naming one would make that
/// assertion unfalsifiable. Captured pipe output rather than a PTY, because the
/// expected outcome is a refusal on stderr and not a deployment summary.
#[when("the user serves that same model pinned to a GPU index that does not exist")]
async fn user_serves_live_model_on_absent_gpu_index(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &["serve", LIVE_REUSE_MODEL, "--engine", "vllm", "--gpu", "99"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Serve with an explicit `--engine vllm`. Only run on native Windows
/// (`@requires-os:windows`), where the platform gate refuses it before any
/// runtime resolution or launch; the model name is arbitrary because the
/// refusal comes first.
#[when("the user serves a model with the vLLM engine")]
async fn user_serves_with_vllm(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &["serve", "nonexistent-model-xyz", "--engine", "vllm"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// `rocm engines install vllm --yes`. Runs with the scenario's fixture env, so
/// the recording `uv` of serve-35 is the one an unrefused install would reach.
#[when("the user installs the vLLM engine")]
async fn user_installs_vllm(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["engines", "install", "vllm", "--yes"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the install is refused")]
async fn assert_install_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no install rc recorded");
    assert!(
        rc != 0,
        "expected the install to be refused, but it exited 0:\n{}",
        serve_output(world)
    );
}

/// The native-Windows vLLM refusal, for the action that was attempted. It must
/// be the platform reason, not the "no active ROCm runtime" error that used to
/// pre-empt it, and must name the way out for that action. The paired steps
/// (`serving is refused before any engine starts` / `the install is refused`,
/// and the no-record / no-environment checks) prove the behavior it describes.
#[then(expr = "the user is told vLLM needs WSL or Linux, or the Lemonade engine to {word}")]
async fn assert_vllm_native_windows_refusal(world: &mut E2eWorld, action: String) {
    let output = serve_output(world);
    let remedy = match action.as_str() {
        "serve" => "`--engine lemonade`",
        "install" => "`rocm engines install lemonade`",
        other => panic!("unknown action {other:?}"),
    };
    assert!(
        output.contains("vLLM is not supported on native Windows")
            && output.contains("WSL or Linux")
            && output.contains(remedy),
        "expected the native-Windows vLLM refusal naming WSL/Linux and {remedy}, got:\n{output}"
    );
    assert!(
        !output.contains("no active ROCm runtime"),
        "the platform refusal must come before runtime resolution, got:\n{output}"
    );
}

/// The refused serve left nothing behind: a launch always writes a
/// managed-service record under `<data>/services/`, and `services list --all`
/// reads exactly those records. `launch.lock` is not a record: a serve that got
/// as far as picking a GPU has taken the managed-launch lock, which creates the
/// file and never deletes it (`FileLock::drop` in `rocm-core`'s `process.rs` only
/// unlocks; `managed_launch_lock_path` in `paths.rs` names it), so it is ignored
/// by name.
#[then("no local server was recorded")]
async fn assert_no_service_recorded(world: &mut E2eWorld) {
    let services = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("services");
    let records: Vec<_> = std::fs::read_dir(&services)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.file_name().is_none_or(|name| name != "launch.lock"))
                .collect()
        })
        .unwrap_or_default();
    assert!(
        records.is_empty(),
        "a refused serve must not record a service, found: {records:?}"
    );
    let listed = crate::run_rocm_ok(world, &["services", "list", "--all"]);
    assert!(
        !listed.contains("vllm-"),
        "a refused serve must not appear in `services list --all`:\n{listed}"
    );
}

/// Give the planted runtime what a real vLLM install needs to get going, and
/// stand a recording `uv` in for the real one. The runtime then resolves as a
/// managed Python environment, so an install that is NOT refused runs
/// `uv pip install vllm`, which the stand-in records instead of fetching.
/// Without this the planted runtime is rejected by the vLLM adapter before it
/// writes anything, and "nothing was installed" could not fail.
#[given("the runtime has a Python interpreter and uv is a recording stand-in")]
async fn runtime_with_recording_uv(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    let install_root = PathBuf::from(world.model_name.clone().expect("no runtime install root"));
    let python = install_root.join("python.exe");
    std::fs::write(&python, "not a real interpreter").expect("failed to write python stand-in");

    let registry = root.join("data").join("runtimes").join("registry");
    let manifest_path = registry.join("release-tarball-gfx942.json");
    let mut manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&manifest_path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", manifest_path.display())),
    )
    .expect("runtime manifest is not JSON");
    manifest["python_executable"] = serde_json::json!(python);
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).expect("failed to serialize manifest"),
    )
    .expect("failed to rewrite runtime manifest");

    let marker = root.join(UV_MARKER);
    let uv = root.join("recording-uv.cmd");
    std::fs::write(
        &uv,
        format!(
            "@echo off
echo %* > \"{}\"
exit /b 1
",
            marker.display()
        ),
    )
    .expect("failed to write recording uv");
    world
        .command_env
        .push(("ROCM_CLI_UV_BINARY", uv.into_os_string()));
}

/// File the recording `uv` writes when it is invoked.
const UV_MARKER: &str = "uv-was-run.txt";

/// The refused install never started: the recording `uv` was not invoked and
/// nothing exists under the runtime's `<install_root>/engines`, the folder a
/// real install is rooted at (`env_root_for_runtime`). Both can fail: with the
/// platform gate removed the install runs `uv pip install vllm`.
#[then("no vLLM install was started")]
async fn assert_no_vllm_install_started(world: &mut E2eWorld) {
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let marker = root.path().join(UV_MARKER);
    assert!(
        !marker.exists(),
        "a refused vLLM install must not run uv, but it was invoked with: {}",
        std::fs::read_to_string(&marker).unwrap_or_default()
    );
    let install_root = PathBuf::from(world.model_name.clone().expect("no runtime install root"));
    let engines = install_root.join("engines");
    assert!(
        !engines.exists(),
        "a refused vLLM install must not create {}",
        engines.display()
    );
}

#[when("the CLI reports the service as ready")]
async fn when_cli_reports_ready(world: &mut E2eWorld) {
    // Read readiness from the CLI's own view (`services list`), not a direct
    // endpoint poll — this is the signal a user/automation waits on before
    // sending traffic (EAI-7333 concerns exactly this signal being trustworthy).
    let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
    assert!(
        stdout.contains("ready"),
        "CLI does not report any service ready:\n{stdout}"
    );
    world.cli_output = Some(stdout);
}

// ── Then ───────────────────────────────────────────────────────────

#[then("serving stops after one automatic retry")]
async fn assert_lemonade_preparation_retry_is_bounded(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "serve unexpectedly succeeded:\n{output}"
    );
    // The scripted failure seam also waives serve's no-GPU pre-flight, so this
    // refusal can only appear when the seam is compiled out. Name that cause:
    // otherwise a lane that pre-builds `rocm` without the feature reports a
    // baffling "no retry announcement" instead of its real misconfiguration.
    assert!(
        !output.contains("no usable AMD GPU detected"),
        "serve stopped at the no-GPU pre-flight, so the binary under test was \
         built without the `rocm/e2e-test-hooks` feature and never reached \
         Lemonade preparation. E2E lanes that pre-build `rocm` and export \
         ROCM_CLI_BINARY must pass `--features rocm/e2e-test-hooks`, matching \
         what `cargo xtask e2e` builds for itself:\n{output}"
    );
    assert_eq!(
        output.matches("retrying once").count(),
        1,
        "expected exactly one retry announcement:\n{output}"
    );
}

#[then("the user is told how to reinstall Lemonade and retry serving")]
async fn assert_lemonade_recovery_guidance(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("rocm engines install lemonade --reinstall"),
        "expected a forced-reinstall recovery command:\n{output}"
    );
    assert!(
        output.contains("retry `rocm serve`"),
        "expected guidance to retry serving:\n{output}"
    );
}

/// The Anthropic endpoint `rocm services list` shows for the first service that
/// has one, waiting for it to appear.
///
/// The serving process publishes the endpoint a moment after the engine lists its
/// model, so a service the CLI already calls ready may not show it on the first
/// listing.
async fn listed_anthropic_endpoint(world: &mut E2eWorld) -> Option<String> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
        let found = stdout.lines().find_map(|line| {
            line.trim_start()
                .strip_prefix("anthropic endpoint: ")
                .map(str::to_owned)
        });
        world.cli_output = Some(stdout);
        if found.is_some() || Instant::now() >= deadline {
            return found;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// What a missing `anthropic endpoint:` row has to be explained by: the
/// listing, and the engine state file the row is read out of.
///
/// The row is absent for two very different reasons — the serving process never
/// published, or something wrote the file whole and replaced the key — and the
/// listing alone cannot tell them apart. That cost a round trip to the Windows
/// GPU lane per guess while ROCMAI-550's regression was being chased, so the
/// file goes in the failure message. `--json` is the records verbatim, so it
/// carries `engine_state_path`; it also asks no device probe, so reading it
/// costs nothing a failing step cannot afford.
fn missing_anthropic_endpoint_evidence(world: &mut E2eWorld) -> String {
    let listing = world.cli_output.clone().unwrap_or_default();
    let (records, _, _) = crate::run_rocm(world, &["services", "list", "--json"]);
    let states = serde_json::from_str::<serde_json::Value>(&records)
        .ok()
        .and_then(|records| records.as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|record| record.get("engine_state_path")?.as_str().map(str::to_owned))
        .map(|path| {
            let body = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| format!("<unreadable: {error}>"));
            format!("{path}:\n{body}")
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("{listing}\nservices list --json:\n{records}\nengine state:\n{states}")
}

#[then("the service details include an Anthropic-compatible messages endpoint")]
async fn assert_service_lists_anthropic_endpoint(world: &mut E2eWorld) {
    let listed = listed_anthropic_endpoint(world).await;
    let Some(endpoint) = listed else {
        let evidence = missing_anthropic_endpoint_evidence(world);
        // The service log, router health and host state say whether the engine was
        // still there when the listing was read.
        let service = service_evidence(world.endpoint.clone(), world.chat_evidence_inputs()).await;
        panic!("no `anthropic endpoint:` row in `services list`:\n{evidence}\n{service}");
    };
    assert!(
        endpoint.starts_with("http://") && !endpoint.contains("/v1"),
        "the Anthropic endpoint is a base URL clients append `/v1/messages` to, got `{endpoint}`"
    );
}

#[then("the service details still include the existing OpenAI-compatible endpoint")]
async fn assert_service_still_lists_openai_endpoint(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().unwrap_or("");
    assert!(
        output
            .lines()
            .any(|line| line.trim_start().starts_with("endpoint: http") && line.ends_with("/v1")),
        "the OpenAI-compatible `endpoint:` row is missing from `services list`:\n{output}"
    );
}

/// POST `body` to the served model's Anthropic endpoint and return the JSON
/// reply, whatever its status.
async fn post_anthropic_messages(world: &mut E2eWorld, body: serde_json::Value) {
    let listed = listed_anthropic_endpoint(world).await;
    let Some(base) = listed else {
        let evidence = missing_anthropic_endpoint_evidence(world);
        let service = service_evidence(world.endpoint.clone(), world.chat_evidence_inputs()).await;
        panic!("no Anthropic endpoint is listed for the served model:\n{evidence}\n{service}");
    };
    let budget = Duration::from_secs(crate::inference_timeout_for(world));
    let reply = tokio::spawn(async move {
        reqwest::Client::builder()
            .timeout(budget)
            .build()
            .expect("failed to build HTTP client")
            .post(format!("{base}/v1/messages"))
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .unwrap_or_else(|error| panic!("POST {base}/v1/messages failed: {error}"))
            .json::<serde_json::Value>()
            .await
            .unwrap_or_else(|error| panic!("POST {base}/v1/messages returned non-JSON: {error}"))
    })
    .await
    .expect("the Anthropic request task panicked");
    world.anthropic_response = Some(reply);
}

#[when("the user sends a request to the Anthropic messages endpoint")]
async fn user_sends_anthropic_messages_request(world: &mut E2eWorld) {
    // Sent under a Claude model name on purpose: an Anthropic client names a
    // Claude model, and the endpoint answers for the model that is served.
    // The budget leaves room for a reasoning model (Qwen3) to finish thinking
    // before it answers: at 32 tokens the whole reply was spent on reasoning
    // and the text block came back empty with `stop_reason: max_tokens`.
    post_anthropic_messages(
        world,
        serde_json::json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "Hello"}],
        }),
    )
    .await;
}

/// The tool the tool-use scenario offers, and the argument it requires.
const ANTHROPIC_TOOL_NAME: &str = "get_weather";
const ANTHROPIC_TOOL_ARGUMENT: &str = "city";

#[when("the user sends a tool-use request to the Anthropic messages endpoint")]
async fn user_sends_anthropic_tool_use_request(world: &mut E2eWorld) {
    // The tool is named in `tool_choice` so the reply does not depend on the
    // model choosing to call it: what is under test is the translation of the
    // definition out and of the call back, not the model's judgement.
    post_anthropic_messages(
        world,
        serde_json::json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "tools": [{
                "name": ANTHROPIC_TOOL_NAME,
                "description": "Get the current weather for a city.",
                "input_schema": {
                    "type": "object",
                    "properties": {ANTHROPIC_TOOL_ARGUMENT: {"type": "string"}},
                    "required": [ANTHROPIC_TOOL_ARGUMENT],
                },
            }],
            "tool_choice": {"type": "tool", "name": ANTHROPIC_TOOL_NAME},
            "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
        }),
    )
    .await;
}

fn anthropic_tool_use_block(world: &E2eWorld) -> serde_json::Value {
    let reply = world
        .anthropic_response
        .as_ref()
        .expect("no Anthropic response");
    reply["content"]
        .as_array()
        .and_then(|blocks| blocks.iter().find(|block| block["type"] == "tool_use"))
        .cloned()
        .unwrap_or_else(|| panic!("no tool_use content block in the reply: {reply}"))
}

#[then("the response contains a tool_use content block")]
async fn assert_anthropic_tool_use_block(world: &mut E2eWorld) {
    let block = anthropic_tool_use_block(world);
    assert!(
        block["id"].as_str().is_some_and(|id| !id.is_empty()),
        "the tool_use block has no id: {block}"
    );
    assert_eq!(
        world.anthropic_response.as_ref().unwrap()["stop_reason"],
        "tool_use",
        "a reply with a tool call stops for tool use"
    );
}

#[then("the tool_use block names a tool and arguments from the request")]
async fn assert_anthropic_tool_use_names_request_tool(world: &mut E2eWorld) {
    let block = anthropic_tool_use_block(world);
    assert_eq!(block["name"], ANTHROPIC_TOOL_NAME, "{block}");
    assert!(
        block["input"][ANTHROPIC_TOOL_ARGUMENT]
            .as_str()
            .is_some_and(|city| !city.is_empty()),
        "the tool_use input has no `{ANTHROPIC_TOOL_ARGUMENT}` argument: {block}"
    );
}

#[then("the response is a valid Anthropic Messages API response")]
async fn assert_valid_anthropic_response(world: &mut E2eWorld) {
    let reply = world
        .anthropic_response
        .as_ref()
        .expect("no Anthropic response");
    assert_eq!(reply["type"], "message", "not a Message: {reply}");
    assert_eq!(reply["role"], "assistant", "{reply}");
    assert!(
        reply["content"]
            .as_array()
            .and_then(|blocks| blocks.first())
            .is_some_and(|block| block["type"] == "text"
                && block["text"].as_str().is_some_and(|text| !text.is_empty())),
        "no text content block in the reply: {reply}"
    );
    assert!(reply["stop_reason"].is_string(), "{reply}");
    assert!(
        reply["usage"]["input_tokens"].is_u64() && reply["usage"]["output_tokens"].is_u64(),
        "usage is missing token counts: {reply}"
    );
}

#[then("the Anthropic response identifies the correct model")]
async fn assert_anthropic_response_model_correct(world: &mut E2eWorld) {
    let reply = world
        .anthropic_response
        .as_ref()
        .expect("no Anthropic response");
    let model = reply["model"].as_str().unwrap_or("");
    let expected = world.model_name.as_deref().unwrap_or("");
    assert!(
        model_ids_match(model, expected),
        "the Anthropic response model '{model}' does not identify '{expected}'"
    );
}

#[when("the user sends a streaming request to the Anthropic messages endpoint")]
async fn user_sends_streaming_anthropic_messages_request(world: &mut E2eWorld) {
    let listed = listed_anthropic_endpoint(world).await;
    let Some(base) = listed else {
        let evidence = missing_anthropic_endpoint_evidence(world);
        let service = service_evidence(world.endpoint.clone(), world.chat_evidence_inputs()).await;
        panic!("no Anthropic endpoint is listed for the served model:\n{evidence}\n{service}");
    };
    let budget = Duration::from_secs(crate::inference_timeout_for(world));
    // Same budget and model name as the non-streaming request above.
    let body = serde_json::json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "stream": true,
        "messages": [{"role": "user", "content": "Hello"}],
    });
    let (content_type, events) = tokio::spawn(async move {
        let response = reqwest::Client::builder()
            .timeout(budget)
            .build()
            .expect("failed to build HTTP client")
            .post(format!("{base}/v1/messages"))
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .unwrap_or_else(|error| panic!("POST {base}/v1/messages failed: {error}"));
        assert!(
            response.status().is_success(),
            "streaming request answered HTTP {}",
            response.status()
        );
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        let events = response
            .text()
            .await
            .unwrap_or_else(|error| panic!("reading the event stream failed: {error}"));
        (content_type, events)
    })
    .await
    .expect("the Anthropic streaming request task panicked");
    world.anthropic_stream = Some(format!("content-type: {content_type}\n\n{events}"));
}

/// The content type and `(event name, data)` pairs of the streamed response.
fn parse_anthropic_stream(world: &E2eWorld) -> (String, Vec<(String, serde_json::Value)>) {
    let raw = world
        .anthropic_stream
        .as_deref()
        .expect("no Anthropic streaming response");
    let (header, body) = raw.split_once("\n\n").expect("stream capture is malformed");
    let events = body
        .split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let event = frame
                .lines()
                .find_map(|line| line.strip_prefix("event: "))
                .unwrap_or_else(|| panic!("an SSE frame has no `event:` line:\n{frame}"));
            let data = frame
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap_or_else(|| panic!("an SSE frame has no `data:` line:\n{frame}"));
            let data = serde_json::from_str(data)
                .unwrap_or_else(|error| panic!("SSE data is not JSON ({error}):\n{frame}"));
            (event.to_owned(), data)
        })
        .collect();
    (header.to_owned(), events)
}

#[then("the response is delivered as Anthropic-style server-sent events")]
async fn assert_anthropic_server_sent_events(world: &mut E2eWorld) {
    let (header, events) = parse_anthropic_stream(world);
    assert!(
        header.contains("text/event-stream"),
        "the streaming response is not an event stream: {header}"
    );
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"), "{names:?}");
    assert_eq!(names.last(), Some(&"message_stop"), "{names:?}");
    for required in [
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
    ] {
        assert!(
            names.contains(&required),
            "no `{required}` event: {names:?}"
        );
    }
    assert!(
        !names.contains(&"error"),
        "the stream carried an error: {events:?}"
    );
    let model = events[0].1["message"]["model"].as_str().unwrap_or("");
    let expected = world.model_name.as_deref().unwrap_or("");
    assert!(
        model_ids_match(model, expected),
        "the streamed message model '{model}' does not identify '{expected}'"
    );
}

#[then("the streamed content reassembles into a complete reply")]
async fn assert_anthropic_stream_reassembles(world: &mut E2eWorld) {
    let (_, events) = parse_anthropic_stream(world);
    let text: String = events
        .iter()
        .filter(|(name, _)| name == "content_block_delta")
        .filter_map(|(_, data)| data["delta"]["text"].as_str())
        .collect();
    assert!(
        !text.is_empty(),
        "the streamed deltas carry no text: {events:?}"
    );
    let delta = events
        .iter()
        .find(|(name, _)| name == "message_delta")
        .map(|(_, data)| data)
        .expect("no message_delta");
    assert!(
        delta["delta"]["stop_reason"].is_string(),
        "message_delta has no stop_reason: {delta}"
    );
    assert!(
        delta["usage"]["output_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "message_delta reports no output tokens: {delta}"
    );
}

#[then("both the OpenAI-compatible and Anthropic-compatible endpoints are reported healthy")]
async fn assert_both_endpoints_healthy(world: &mut E2eWorld) {
    // `services list` probes each endpoint it shows and marks one that does not
    // answer with `(not responding)`; a healthy service carries neither mark.
    let listed = listed_anthropic_endpoint(world).await;
    if listed.is_none() {
        let evidence = missing_anthropic_endpoint_evidence(world);
        let service = service_evidence(world.endpoint.clone(), world.chat_evidence_inputs()).await;
        panic!("no `anthropic endpoint:` row in `services list`:\n{evidence}\n{service}");
    }
    let output = world.cli_output.clone().unwrap_or_default();
    assert!(
        output.contains("status: ready"),
        "the OpenAI-compatible endpoint is not reported ready:\n{output}"
    );
    assert!(
        !output.contains("(not responding)"),
        "the Anthropic-compatible endpoint is reported not responding:\n{output}"
    );
}

#[then("an inference request succeeds immediately")]
async fn assert_inference_succeeds_now(world: &mut E2eWorld) {
    // No extra wait: the CLI already reported ready, so inference must work now.
    // If this fails, readiness was a false positive (the gap tracked by EAI-7333).
    crate::send_chat(world).await;
    let resp = world.chat_response.as_ref().expect("no chat response");
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(
        !content.is_empty(),
        "service reported ready but inference returned no content: {resp}"
    );
}

/// The CLI's combined stdout+stderr from the last recorded serve attempt.
fn serve_output(world: &E2eWorld) -> String {
    format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or(""),
        world.cli_stderr.as_deref().unwrap_or("")
    )
}

#[then("serving is refused before any engine starts")]
async fn assert_serve_refused(world: &mut E2eWorld) {
    // A non-zero exit is the observable "refused". The GPU-required pre-flight
    // rejects the launch before any engine is prepared or spawned, so this fails
    // fast rather than after a download or a late engine crash.
    let rc = world.cli_rc.expect("no serve rc recorded");
    assert!(
        rc != 0,
        "expected serving to be refused, but it exited 0:\n{}",
        serve_output(world)
    );
}

#[then("the user is told no AMD GPU was detected")]
async fn assert_no_gpu_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.to_lowercase().contains("no usable amd gpu"),
        "expected a no-AMD-GPU message, got:\n{output}"
    );
}

/// The discriminating assertion for the reuse pre-gate's acceptance term.
///
/// `spawn_managed_engine_child`'s reuse refusal is the only thing in `serve`
/// that prints `rocm services stop`, and it is reachable only once the no-GPU
/// bail has been bypassed. So its absence says the bypass was *not* granted —
/// which is the whole point, since that advice cannot clear a no-GPU condition
/// and stopping the service only removes the thing the re-run would have
/// reused. Matched on the command token the CLI owns rather than the sentence
/// around it. Captured pipe output, so a plain `contains` is right.
#[then("the user is not told to stop the running server")]
async fn assert_no_stop_the_running_server_advice(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        !output.contains("rocm services stop"),
        "a live service this invocation cannot reuse must refuse on the GPU, not send the \
         user to stop it and re-run into the same refusal:\n{output}"
    );
}

/// serve-32's counterpart to `the user is not told to stop the running server`.
///
/// The recipe-mismatch refusal `spawn_managed_engine_child` raises does not
/// print `rocm services stop` — it says to stop the service and run `rocm
/// serve` again "to apply the requested options" — so the other step's token
/// cannot see it. `different serve options` is the phrase that refusal owns,
/// and it is reachable only once the no-GPU bail has been bypassed, so its
/// absence says the bypass was not granted. Stopping the server would not clear
/// a no-GPU condition either: the re-run would have nothing left to reuse and
/// would hit the same refusal.
#[then("the user is not told to relaunch the server with different options")]
async fn assert_no_relaunch_with_different_options_advice(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        !output.contains("different serve options"),
        "a live service this invocation cannot reuse must refuse on the GPU, not send the \
         user to relaunch it with the requested options and back into the same refusal:\n{output}"
    );
}

#[then("no engine was prepared for GPU serving")]
async fn assert_no_engine_preparation(world: &mut E2eWorld) {
    let output = serve_output(world);
    // `ensure_self_managed_engine_ready` announces itself with exactly this line
    // (`apps/rocm/src/main.rs`) immediately before it downloads and installs, so
    // its absence is the observable "no engine work ran". Matched on the
    // "Preparing " prefix rather than the whole sentence: that is the token the
    // CLI owns, and it stays true if the rest of the sentence is reworded.
    //
    // Nothing here wraps — this is captured pipe output, not a PTY grid — so a
    // plain `contains` is the right check.
    assert!(
        !output.contains("Preparing "),
        "a live managed service for an unrelated model must not drag engine \
         preparation ahead of the no-usable-GPU refusal:\n{output}"
    );
}

#[then("the CLI explains that the model needs a Hugging Face token")]
async fn assert_hf_token_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("needs a Hugging Face token") && output.contains("--engine-env HF_TOKEN"),
        "expected the gated-model refusal naming the remedy, got:\n{output}"
    );
}

#[then("no service was started")]
async fn assert_no_service_started(world: &mut E2eWorld) {
    let services_dir = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("data")
        .join("services");
    let records = std::fs::read_dir(&services_dir).map_or(0, Iterator::count);
    assert_eq!(records, 0, "a refused serve left service records behind");
}

#[then("the refusal is that no usable GPU is visible")]
async fn assert_refusal_is_no_usable_gpu(world: &mut E2eWorld) {
    // The token gate and the GPU-family gate were both passed: the serve got as
    // far as the GPU-required pre-flight, which the empty mask fails.
    let output = serve_output(world);
    assert!(
        output.contains("no usable AMD GPU") && !output.contains("needs a Hugging Face token"),
        "expected the exported token to clear its gate and the serve to stop at the \
         GPU pre-flight, got:\n{output}"
    );
}

#[then("the CLI says the image has no profile for this GPU and names the GPUs it supports")]
async fn assert_no_profile_for_gpu(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("has no profile for this GPU (gfx94X-dcgpu)")
            && output.contains("it supports: gfx110X-all, gfx120X-all"),
        "expected the unsupported-GPU refusal naming the detected and supported families, \
         got:\n{output}"
    );
}

#[then("the CLI says the image needs eight GPUs and multi-GPU serving is not supported")]
async fn assert_needs_eight_gpus(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains("needs 8 GPUs") && output.contains("does not support multi-GPU serving"),
        "expected the multi-GPU refusal, got:\n{output}"
    );
}

#[then("Docker was never called")]
async fn assert_docker_never_called(world: &mut E2eWorld) {
    let log = docker_call_log(world);
    let calls = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        calls.is_empty(),
        "a refused serve reached Docker ({}):\n{calls}",
        log.display()
    );
}

#[then("the CLI explains that temperature cannot be negative")]
async fn assert_negative_temperature_message(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output
            .to_lowercase()
            .contains("temperature must be a finite value >= 0.0"),
        "expected a temperature range explanation, got:\n{output}"
    );
}

#[then("the user is told that GPU index is unavailable")]
async fn assert_absent_index_message(world: &mut E2eWorld) {
    let output = serve_output(world).to_lowercase();
    // The refusal itself must name ordinal 99; a bare `contains("99")` alongside a
    // loose reason would also be satisfied by a port, a model tag, or any unrelated
    // "not available" elsewhere in the output. Four whole-phrase shapes are
    // legitimate, each pinned to the component that emits it:
    //   - CLI, no mask set — the index is outside the usable visible set, so the
    //     absence is the host's, not a mask's. The normal shape for this scenario.
    //     The wording is deliberate: blaming HIP/ROCR variables the user never set
    //     sends them chasing an environment problem that does not exist.
    //   - CLI, a mask is active on the runner — refused against the visible set.
    //   - CLI, no visible set could be enumerated — falls back to the raw detected
    //     count.
    //   On native Windows the CLI's set is the AMD adapters Windows lists
    //   (ROCMAI-824), so the first two shapes are what that lane prints.
    //   - ENGINE, on a host where neither the visible set nor the count could be
    //     probed: `--gpu` validation takes its permissive fallback and the engine's
    //     own probe makes the late rejection. Accepted deliberately, unlike in the
    //     masked sibling below: the CLI-side refusal for an absent index predates
    //     EAI-7194, so excluding the engine wording here would discriminate no fix
    //     and only fail the scenario on unprobeable hosts.
    let refusals = [
        "--gpu index 99 is not present on this host",
        "--gpu index 99 is not available under the active visibility mask",
        "--gpu index 99 is out of range",
        "requested gpu 99 is not available on this host",
    ];
    assert!(
        refusals.iter().any(|phrase| output.contains(phrase)),
        "expected the absent GPU index to be reported unavailable, got:\n{}",
        serve_output(world)
    );
}

#[given("a managed vLLM launch will run out of GPU memory")]
async fn plant_oom_launch(world: &mut E2eWorld) {
    // Nothing to plant on disk: unlike the reuse case, this scenario drives a
    // real `rocm serve` launch. The launch's failed-with-OOM state (an owned log
    // carrying a real allocator signature, status "starting", nothing reused) is
    // fabricated inside the CLI by the test-only `e2e-oom-fault-injection` hook.
    //
    // Arming that hook is what this `Given` does, via the World's `command_env`
    // fixture channel — the premise belongs to the premise step, and the `When`
    // below stays a plain user action with no mechanism in it. It previously sat
    // in the `When`, which left this step a no-op whose deletion changed nothing.
    //
    // The consumer of this variable is `e2e_simulate_oom_launch` in
    // `apps/rocm/src/service_launch/readiness.rs`. Unlike `OOM_FAULT_INJECTION_ENV` (shared
    // through `e2e-report`, whose producer and consumer are both test-side), the
    // consumer here is the shipped binary's crate, which must not depend on the
    // e2e harness — so the name is spelled out on both sides. A typo fails loudly
    // rather than silently skipping: the fault injection would not arm, the real
    // GPU pre-flight would bail, and the `Then` steps would fail.
    world
        .command_env
        .push(("ROCM_E2E_SIMULATE_OOM_LAUNCH", "1".into()));
}

#[when("the user opens the interactive serve summary for that launch")]
async fn open_oom_launch_summary(world: &mut E2eWorld) {
    // A plain user action. The fault injection the premise arms (see the `Given`
    // above) rides along on the World's `command_env`, which `TuiSession::spawn`
    // applies per-child. With it armed, the GPU-required pre-flight is bypassed
    // for the simulated launch, so no GPU is touched; the launch resolves the
    // model, "spawns", writes an OOM log it owns, and reports `starting` —
    // exactly the state the memory-guidance note keys on.
    let mut session = TuiSession::spawn(
        world,
        &[
            "serve",
            OOM_LAUNCH_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-oom-launch",
        ],
    )
    .unwrap_or_else(|error| panic!("failed to open interactive serve summary: {error}"));
    session
        .wait_for_exit(interactive_summary_timeout())
        .await
        .unwrap_or_else(|error| panic!("interactive serve summary failed: {error}"));
    world.tui = Some(session);
}

#[then("the summary reflects the reused already-running service")]
async fn assert_reused_running_service(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    // Whitespace-insensitive: the heading is rendered onto an 80-column PTY
    // grid, so a soft wrap falling between "already" and "running" would break a
    // literal `contains`.
    //
    // The heading is asserted whole, and the refusal absent by name, because a
    // bare "already running" is in both: the reuse heading
    // (`serve_summary.rs`'s "Deployment summary (already running)") and the
    // refusal `service_launch/spawn.rs` raises for a recipe mismatch ("... is
    // already running for engine ... with different serve options").
    let flattened = screen_without_whitespace(&screen);
    assert!(
        flattened.contains("Deploymentsummary(alreadyrunning)"),
        "expected the summary to reflect the reused live service:\n{screen}"
    );
    assert!(
        !flattened.contains("differentserveoptions"),
        "a reused service must not be refused as running with different serve options:\n{screen}"
    );
}

#[then("the deployment summary blames this launch for GPU memory")]
async fn assert_oom_launch_memory_guidance(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    // The note is a long line the 80-column PTY wraps across grid rows, so match
    // whitespace-insensitively — otherwise a soft wrap between "GPU" and "memory"
    // would break a literal `contains` and mask a rendered note.
    assert!(
        screen_without_whitespace(&screen).contains("ranoutofGPUmemory"),
        "a managed launch that OOM'd must be blamed for GPU memory in its own \
         deployment summary:\n{screen}"
    );
}

#[then("the deployment summary names the GPU memory knobs")]
async fn assert_oom_launch_names_knobs(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    // The actionable fix: lower the reservation or move to a less-busy device.
    // Assert on the flag names (whitespace-insensitive, since an 80-column wrap
    // can split a token across rows) so a reworded preamble does not mask a
    // dropped remediation. Both knobs the step promises are checked — the step
    // passed while only `--gpu-memory-utilization` was asserted, so dropping
    // `--gpu <index>` from the guidance would not have failed anything.
    let flattened = screen_without_whitespace(&screen);
    assert!(
        flattened.contains("--gpu-memory-utilization"),
        "the OOM summary must name the memory knob `--gpu-memory-utilization`:\n{screen}"
    );
    assert!(
        flattened.contains("--gpu<index>"),
        "the OOM summary must also name the other knob it advertises, `--gpu <index>`:\n{screen}"
    );
}

#[then("the deployment summary quotes the engine's own failing line")]
async fn assert_oom_launch_quotes_the_real_line(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    // The only assertion in this scenario that can fail on the symptom
    // *selection*. The other two Then steps match text `oom_memory_note` emits
    // unconditionally, so deleting the `is_rocm_authored_log_line` filter — or
    // dropping the `rocm diagnose` sentence altogether — left serve-41 green
    // while the note silently fell back to the canonical symptom. That is the
    // bug the fixture's engine-error block was added to expose, and nothing
    // asserted it.
    //
    // `Tried to allocate 7.21 GiB.` is what discriminates: the fixture's real
    // line carries it and `VLLM_OOM_CANONICAL_SYMPTOM` does not, so a fallback
    // fails here rather than passing as a near-match. Whitespace-collapsed for
    // the same reason as its siblings — the command is long and the 80-column
    // PTY wraps it across grid rows.
    let flattened = screen_without_whitespace(&screen);
    assert!(
        flattened.contains(
            "--symptom'vllm:torch.OutOfMemoryError:HIPoutofmemory.Triedtoallocate7.21GiB.'"
        ),
        "the summary must print `rocm diagnose --symptom` quoting the engine's own failing \
         line, not rocm-cli's own hint and not the canonical fallback:\n{screen}"
    );
}

#[given("a managed vLLM launch whose engine will hit a GPU fault during startup")]
async fn plant_gpu_fault_launch(world: &mut E2eWorld) {
    // The `gpu-fault` mode of the hook `@id:serve-oom-launch-memory-guidance`
    // arms. It fabricates only what a GPU-less lane cannot produce: a launch that
    // never became ready and the raw log a GPU fault leaves. The sentence the
    // `Then` below asserts is composed by `fatal_startup_note` in
    // `apps/rocm/src/serve_summary.rs` from the engine's own line.
    //
    // Consumed by `e2e_simulate_oom_launch` in
    // `apps/rocm/src/service_launch/readiness.rs`; spelled out on both sides
    // because the shipped binary's crate must not depend on this harness.
    world
        .command_env
        .push(("ROCM_E2E_SIMULATE_OOM_LAUNCH", "gpu-fault".into()));
}

#[then("the deployment summary names the engine's fatal startup error")]
#[then("the serve failure names the engine's fatal startup error")]
async fn assert_gpu_fault_named(world: &mut E2eWorld) {
    // `transcript_text`: see `startup_exit_screen` — the engine's log excerpt
    // varies in length, so the headline's position on the visible screen is not
    // fixed and reading only that grid makes this assertion depend on it.
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .transcript_text();
    // Whitespace-insensitive: the note is long and the 80-column PTY wraps it.
    let flattened = screen_without_whitespace(&screen);
    assert!(
        flattened.contains("theenginereportedafatalerrorduringstartup"),
        "the screen must say the engine hit a fatal error:\n{screen}"
    );
    // The engine's own line is what names the cause. The planted log carries it
    // twice, once as the engine wrote it and once quoted by the supervisor's
    // bail, which a real launch writes after it. The first specific-marker line wins, so
    // this passes whether or not the bail is skipped; the skip itself is pinned
    // by `the_engines_own_bail_is_not_read_back_as_a_second_failure` in
    // `crates/rocm-core/src/vllm_fatal.rs`. What is asserted here is that the
    // note shows the engine's line, which starts with the fault and not with
    // rocm-cli's own prefix.
    assert!(
        flattened
            .contains("HSA_STATUS_ERROR_EXCEPTION:AnHSAILoperationresultedinahardwareexception"),
        "the screen must quote the engine's own fault line:\n{screen}"
    );
    assert!(
        !flattened.contains(&screen_without_whitespace(
            rocm_core::VLLM_FATAL_STARTUP_DETECTED_PREFIX
        )),
        "the screen must not quote the supervisor's own bail back:\n{screen}"
    );
}

#[then("the deployment summary does not blame GPU memory")]
#[then("the serve failure does not blame GPU memory")]
async fn assert_gpu_fault_is_not_blamed_on_memory(world: &mut E2eWorld) {
    // `transcript_text` matters more here than for a positive assertion: on the
    // visible grid alone, an out-of-memory sentence that scrolled off the top
    // reads as absent, so this would pass for the wrong reason. Against the
    // retained transcript it has to actually never have been written.
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .transcript_text();
    let flattened = screen_without_whitespace(&screen);
    assert!(
        !flattened.contains("ranoutofGPUmemory") && !flattened.contains("--gpu-memory-utilization"),
        "a GPU fault is not an out-of-memory failure:\n{screen}"
    );
}

#[then("the deployment summary reports the launch as failed to start")]
async fn assert_summary_reports_failed_to_start(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    let flattened = screen_without_whitespace(&screen);
    // The three places the summary says what state the launch is in. The note
    // is asserted by the step beside this one; here are the heading and the
    // status row, which `render_summary` derives from the same cause value as
    // the note (`EndedLaunchCause::status_label`) and which used to read
    // "not ready yet" and `starting` next to a note saying the server cannot
    // recover.
    assert!(
        flattened.contains("Deploymentsummary(failedtostart)"),
        "the heading must say the launch failed to start:\n{screen}"
    );
    assert!(
        flattened.contains("statusfailedtostart"),
        "the status row must say the launch failed to start:\n{screen}"
    );
    assert!(
        !flattened.contains("notreadyyet") && !flattened.contains("statusstarting"),
        "a launch known to have failed must not be shown as still starting:\n{screen}"
    );
}

#[given("a managed vLLM engine will die of a GPU fault while it starts")]
async fn arm_gpu_fault_startup_exit_stand_in(world: &mut E2eWorld) {
    // The `gpu-fault` value of the stand-in `a managed engine will exit while it
    // starts` arms with `1`; consumed by `e2e_simulate_startup_exit` and
    // `simulated_startup_exit_script` in
    // `apps/rocm/src/service_launch/readiness.rs`, spelled out on both sides for
    // the same reason. Unlike `ROCM_E2E_SIMULATE_OOM_LAUNCH`, this runs a real
    // child through the production launch, so the process death, the record
    // settling and the `--wait` failure are all the shipped code. What is
    // planted is the log the engine core leaves when a GPU fault kills it.
    world
        .command_env
        .push(("ROCM_E2E_SIMULATE_STARTUP_EXIT", "gpu-fault".into()));
}

#[when("the user serves a model with --wait on that engine")]
async fn serve_wait_on_gpu_fault_stand_in(world: &mut E2eWorld) {
    // Not `run_rocm_bounded`, which hands the child no `command_env`: the
    // scenario-env runners do, and this one waits on a blocking thread so the
    // seconds the `--wait` takes do not stall the scenarios running beside it.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(
        world,
        &[
            "serve",
            OOM_LAUNCH_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-wait-gpu-fault",
            "--wait",
        ],
    )
    .await;
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the --wait failure names the engine's fatal startup error")]
async fn wait_failure_names_gpu_fault(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no serve rc recorded");
    let output = serve_output(world);
    assert!(
        rc != 0,
        "a --wait whose server died must fail (exit {rc}):\n{output}"
    );
    assert!(
        output.contains("the server exited before it became ready"),
        "the failure must say the server exited:\n{output}"
    );
    assert!(
        output.contains(
            "HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception"
        ),
        "the failure must quote the engine's own fault line:\n{output}"
    );
    assert!(
        output.contains("the engine reported a fatal error during startup"),
        "the failure must carry the fatal-error note:\n{output}"
    );
}

#[then("the --wait failure does not advise a longer readiness timeout")]
async fn wait_failure_offers_no_longer_timeout(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        !output.contains("ROCM_CLI_VLLM_READY_TIMEOUT_SECS") && !output.contains("allow longer"),
        "waiting longer would not have helped a launch that died of a fault:\n{output}"
    );
    assert!(
        !output.contains("ran out of GPU memory") && !output.contains("--gpu-memory-utilization"),
        "a GPU fault is not an out-of-memory failure:\n{output}"
    );
}

/// How long the process planted for a reused server stays alive. The serve under
/// test must find it live when it starts (it decides whether to reuse), and it
/// must be gone well before the `--wait` pass it is in could run out its 45 s
/// budget (`READINESS_WAIT` in `apps/rocm/src/service_launch/readiness.rs`) —
/// the death itself is noticed within about one poll interval of it happening
/// (ROCMAI-482), not at the end of that budget. 20 s leaves room on a loaded
/// host at either end.
const REUSED_SERVER_LIFETIME_SECS: u32 = 20;

/// Start `sleep` detached from this test process and return its pid.
///
/// Started through a shell that exits at once, so the `sleep` is reparented and
/// reaped by init: no zombie of ours, and nothing for scenario teardown to wait
/// for. Its output is redirected, because `Command::output` would otherwise
/// block until the `sleep` closed the inherited pipe.
fn spawn_detached_sleeper(secs: u32) -> u32 {
    let output = Command::new("sh")
        .args([
            "-c",
            &format!("sleep {secs} </dev/null >/dev/null 2>&1 & echo $!"),
        ])
        .output()
        .expect("failed to start the stand-in server process");
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .expect("the shell did not report the stand-in server's pid")
}

#[given("a live managed vLLM serve is already running and its engine will die of a GPU fault")]
async fn plant_live_serve_that_dies_of_a_gpu_fault(world: &mut E2eWorld) {
    // The premise of `a live managed vLLM serve is already running`, with a real
    // process behind the record so the death can happen during the `--wait`, and
    // the log the earlier launch left: the engine core's GPU fault and its
    // giving up, the lines `ROCM_E2E_SIMULATE_STARTUP_EXIT=gpu-fault` writes for
    // a launch this invocation makes. `starting` plus a live pid keeps the record
    // live for the reuse decision, as for the other reuse scenarios.
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let services = root.path().join("data").join("services");
    let pid = spawn_detached_sleeper(REUSED_SERVER_LIFETIME_SECS);
    write_service_record_with(
        &services,
        LIVE_REUSE_MODEL,
        65_534,
        ServiceRecordOptions {
            status: "starting",
            startup_phase: Some("initializing"),
            supervisor_pid: pid,
            engine_pid: Some(pid),
            ..ServiceRecordOptions::default()
        },
    );
    std::fs::write(
        services.join("e2e-mock.log"),
        "loading model weights\n\
         (EngineCore pid=7) ERROR HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception\n\
         (EngineCore pid=7) ERROR EngineCore failed to start.\n",
    )
    .expect("failed to write the earlier launch's log");
}

#[when("the user serves that same model with --wait on the running server")]
async fn serve_wait_on_the_running_server(world: &mut E2eWorld) {
    // The same arguments as the reuse scenarios, plus `--wait`. The planted
    // service is reused rather than launched, so the GPU-required pre-flight is
    // bypassed and the run reaches `wait_on_existing_service`. Off the executor
    // for the same reason as `serve_wait_on_gpu_fault_stand_in`: the wait runs
    // for roughly `REUSED_SERVER_LIFETIME_SECS` before the planted process
    // exits and ROCMAI-482's liveness check notices within the next poll, not
    // an instant return like the scenarios above.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(
        world,
        &[
            "serve",
            LIVE_REUSE_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-reuse",
            "--wait",
        ],
    )
    .await;
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the --wait failure says the server exited and offers the longer readiness timeout")]
async fn wait_failure_keeps_the_timeout_advice(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no serve rc recorded");
    let output = serve_output(world);
    assert!(
        rc != 0,
        "a --wait whose server died must fail (exit {rc}):\n{output}"
    );
    assert!(
        output.contains("the server exited before it became ready"),
        "the failure must say the server exited:\n{output}"
    );
    assert!(
        output.contains("ROCM_CLI_VLLM_READY_TIMEOUT_SECS") && output.contains("allow longer"),
        "a death with no known cause keeps the readiness-timeout advice:\n{output}"
    );
}

#[then("the --wait failure names no fatal startup error from the earlier launch's log")]
async fn wait_failure_names_no_cause_for_a_reused_server(world: &mut E2eWorld) {
    // Asserted together with the outcome above: the exit and the unchanged
    // timeout wording show the failure was produced, and these show what it
    // withheld. The log does carry a fatal line, so a failure that read it would
    // quote it and print the note (serve-73's assertions, inverted).
    let output = serve_output(world);
    assert!(
        !output.contains("HSA_STATUS_ERROR_EXCEPTION")
            && !output.contains("the engine reported a fatal error during startup"),
        "a server this invocation did not launch must not be blamed from its log:\n{output}"
    );
    assert!(
        !output.contains("failed to start") && !output.contains("The server cannot recover"),
        "no launch of this invocation failed to start:\n{output}"
    );
}

#[then("the deployment summary does not say the server may still be loading")]
async fn assert_failed_launch_is_not_still_loading(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    let flattened = screen_without_whitespace(&screen);
    // The launch is known to have ended, and the note says the server cannot
    // recover, so the generic not-ready explanation (which tells the user the
    // server may recover) must not sit next to it. The note is asserted by
    // `assert_gpu_fault_named`; this is the other half of the same screen.
    assert!(
        !flattened.contains("maystillbeloading"),
        "a launch whose log names its fatal error must not also be called still loading:\n{screen}"
    );
    assert!(
        !flattened.contains("didnotreportreadybeforethestartuptimeout"),
        "the generic startup-timeout explanation contradicts the fatal-error note:\n{screen}"
    );
}

#[given("a managed vLLM launch whose compiled extension will fail to load")]
async fn plant_extension_load_launch(world: &mut E2eWorld) {
    // The `extension-load` mode of the same hook `@id:serve-oom-launch-memory-guidance`
    // arms, and the premise belongs in the premise step for the same reason.
    //
    // What the hook fabricates is only what a GPU-less lane cannot produce: that
    // the vLLM process died, and the raw startup log it had written when it did
    // (vLLM's own `Failed to import from vllm._C_stable_libtorch` warning, the
    // engine core's `AttributeError`, and enough API-server traceback to push
    // both out of the echoed tail). None of rocm-cli's own wording is planted.
    // Every sentence the `Then` steps below assert is derived from that log by
    // `startup_log_context` / `extension_load_failure_hint` in
    // `engines/vllm/src/startup_diagnostics.rs` — the engine code this scenario
    // exists to cover, which `@id:diagnose-recognises-a-vllm-extension-load-failure`
    // cannot reach because it drives `rocm diagnose` and never `rocm serve`.
    //
    // Consumed by `e2e_simulate_oom_launch` in
    // `apps/rocm/src/service_launch/readiness.rs`; spelled out on both sides
    // because the shipped binary's crate must not depend on this harness.
    world
        .command_env
        .push(("ROCM_E2E_SIMULATE_OOM_LAUNCH", "extension-load".into()));
}

#[when("the user serves a model on that launch")]
async fn user_serves_the_failing_extension_launch(world: &mut E2eWorld) {
    // `--managed` rather than the interactive summary: the surface under test is
    // the launch failure `rocm serve` reports, which is raised before any
    // summary is rendered, and plain output keeps the long `rocm diagnose`
    // command off an 80-column PTY's wrap boundaries.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            OOM_LAUNCH_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-extension-load",
            "--managed",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the startup failure names the vLLM compiled extension that did not load")]
async fn assert_extension_load_failure_named(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert_ne!(world.cli_rc, Some(0), "the launch must fail:\n{output}");
    assert!(
        output.contains("Detected a vLLM compiled extension that failed to load"),
        "the startup failure must say what it detected:\n{output}"
    );
    // The line it names is the one that carries the *cause*, which in the
    // planted log is vLLM's import warning — and that line sits far above the
    // echoed tail, so a hint that only read the tail would name the
    // `AttributeError` instead and never mention glibc at all.
    assert!(
        output.contains("Failed to import from vllm._C_stable_libtorch"),
        "the failure must name the extension whose import failed:\n{output}"
    );
    assert!(
        output.contains("GLIBC_2.38' not found"),
        "the failure must carry the loader's own reason:\n{output}"
    );
}

#[then("the startup failure points at a diagnose command that reports a cause")]
async fn assert_extension_load_diagnose_command(world: &mut E2eWorld) {
    let output = serve_output(world);
    // The real `AttributeError` quotes its namespace, so the printed command
    // falls back to the canonical symptom. Asserting the exact argument is what
    // discriminates: a hint that quoted the unquotable raw line, or that fell
    // back to another entry's canonical symptom, fails here.
    let command = format!(
        "rocm diagnose --symptom '{}'",
        rocm_core::VLLM_EXTENSION_LOAD_CANONICAL_SYMPTOM
    );
    assert!(
        output.contains(&command),
        "the startup failure must print `{command}`:\n{output}"
    );
    // ...and that command must actually report the cause, run as printed, on
    // this machine. Without this the scenario would pass on a command that finds
    // nothing, which is the failure mode the canonical symptom exists to avoid.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "diagnose",
            "--symptom",
            rocm_core::VLLM_EXTENSION_LOAD_CANONICAL_SYMPTOM,
            "--json",
        ],
    );
    assert_eq!(rc, 0, "{stdout}\n{stderr}");
    let report: serde_json::Value =
        serde_json::from_str(&stdout).expect("rocm diagnose --json must emit JSON");
    // The threshold is read out of the report rather than written here, the way
    // the diagnose scenarios read it, so this cannot drift from the CLI's own.
    let threshold = report["min_score_for_match"].as_i64().unwrap_or(i64::MAX);
    let score = report["matched"]
        .as_array()
        .and_then(|matches| {
            matches
                .iter()
                .find(|entry| entry["id"].as_str() == Some("fix-23-vllm-extension-load"))
        })
        .and_then(|entry| entry["score"].as_i64())
        .unwrap_or(0);
    assert!(
        score >= threshold,
        "the command the startup failure printed must report the extension-load \
         cause, scored {score} against a threshold of {threshold}:\n{stdout}"
    );
}

/// A managed vLLM launch that became ready, whose engine (a mock) answers
/// `/v1/models` but fails every chat request with HTTP 500. The launch is
/// fabricated by the `ready` mode of the same test-only hook that
/// `@id:serve-oom-launch-memory-guidance` arms; the
/// mock's port is passed to `rocm serve` by the `When` below, which is how the
/// fabricated record points the post-launch smoke test at it.
#[given("a managed vLLM launch that becomes ready but whose engine fails its first chat request")]
async fn plant_ready_launch_with_failing_engine(world: &mut E2eWorld) {
    // An empty chat script means this engine always fails chat: `/v1/models`
    // answers, and every chat request is "past the end of the script" and gets
    // HTTP 500.
    let mock = MockServer::start_with_chat_script(OOM_LAUNCH_MODEL, Vec::new()).await;
    world.mock = Some(mock);
    // Consumed by `e2e_simulate_oom_launch` in
    // `apps/rocm/src/service_launch/readiness.rs`; the name is spelled out on both
    // sides because the binary's crate cannot depend on this harness.
    world
        .command_env
        .push(("ROCM_E2E_SIMULATE_OOM_LAUNCH", "ready".into()));
}

#[when("the user opens the interactive serve summary against that engine")]
async fn open_summary_against_failing_engine(world: &mut E2eWorld) {
    let port = world
        .mock
        .as_ref()
        .expect("no mock engine was started")
        .port()
        .to_string();
    let mut session = TuiSession::spawn(
        world,
        &[
            "serve",
            OOM_LAUNCH_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-smoke-failure",
            "--port",
            &port,
        ],
    )
    .unwrap_or_else(|error| panic!("failed to open interactive serve summary: {error}"));
    // `wait_for_exit` requires exit code 0: a failed smoke test must not fail
    // the launch.
    session
        .wait_for_exit(interactive_summary_timeout())
        .await
        .unwrap_or_else(|error| panic!("interactive serve summary failed: {error}"));
    world.tui = Some(session);
}

/// A managed vLLM launch that becomes ready against a mock engine that answers
/// every request, so the summary is the healthy one and carries only the notes
/// the launch itself produced. The `ready` mode of the hook the smoke-failure
/// scenario arms; its consumer is `e2e_simulate_oom_launch` in
/// `apps/rocm/src/service_launch/readiness.rs`, spelled out on both sides because
/// the binary's crate cannot depend on this harness.
#[given("a managed vLLM launch that becomes ready and whose engine answers")]
async fn plant_ready_launch_with_answering_engine(world: &mut E2eWorld) {
    world.mock = Some(MockServer::start(OOM_LAUNCH_MODEL).await);
    world
        .command_env
        .push(("ROCM_E2E_SIMULATE_OOM_LAUNCH", "ready".into()));
}

/// Opens the interactive serve summary against the planted engine, with any
/// `extra` flags the user typed after the model. The step without extra flags is
/// the smoke-failure scenario's (`open_summary_against_failing_engine`), which
/// serves the same model the same way and so works against either engine.
async fn open_summary_against_answering_engine(world: &mut E2eWorld, extra: &[&str]) {
    let port = world
        .mock
        .as_ref()
        .expect("no mock engine was started")
        .port()
        .to_string();
    let mut args = vec![
        "serve",
        OOM_LAUNCH_MODEL,
        "--engine",
        "vllm",
        "--env-id",
        "e2e-memory-reservation",
        "--port",
        &port,
    ];
    args.extend_from_slice(extra);
    let mut session = TuiSession::spawn(world, &args)
        .unwrap_or_else(|error| panic!("failed to open interactive serve summary: {error}"));
    session
        .wait_for_exit(interactive_summary_timeout())
        .await
        .unwrap_or_else(|error| panic!("interactive serve summary failed: {error}"));
    world.tui = Some(session);
}

#[when(
    "the user opens the interactive serve summary against that engine asking for a 0.8 memory reservation"
)]
async fn open_summary_asking_for_a_reservation(world: &mut E2eWorld) {
    open_summary_against_answering_engine(world, &["--gpu-memory-utilization", "0.8"]).await;
}

/// The `note:` the default prints, as the plain and the attached outputs print it
/// (`print_shared_memory_default_note`), whitespace as printed: these outputs are
/// not wrapped by a terminal.
const SHARED_MEMORY_DEFAULT_NOTE_LINE: &str = "note: this GPU shares system memory, where vLLM's default reservation (most of the device's memory) can crash the engine at startup; reserving 0.3 instead (--gpu-memory-utilization 0.3).";

#[when("the user serves the model with piped output against that engine")]
async fn serve_piped_against_answering_engine(world: &mut E2eWorld) {
    let port = world
        .mock
        .as_ref()
        .expect("no mock engine was started")
        .port()
        .to_string();
    // Not a terminal on stdout, so no interactive summary: the plain output.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            OOM_LAUNCH_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-memory-reservation",
            "--port",
            &port,
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user serves the model on vLLM attached and the scripted engine crashes after startup")]
async fn serve_attached_on_vllm_with_scripted_engine(world: &mut E2eWorld) {
    let port = scripted_engine_free_port();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            OOM_LAUNCH_MODEL,
            "--engine",
            "vllm",
            "--env-id",
            "e2e-attached-reservation",
            "--port",
            &port,
            "--verbose",
        ],
    );
    world.scripted_service_id = parse_service_id_from_output(&stdout);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the serve output says vLLM was given a smaller memory reservation")]
async fn assert_serve_output_names_the_default(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert_scripted_hook_was_reached(&output);
    assert_eq!(
        output.matches(SHARED_MEMORY_DEFAULT_NOTE_LINE).count(),
        1,
        "the serve output must carry the default's note once:\n{output}"
    );
    // The note and the state it describes, together: the reservation the note
    // names is the one the recorded launch has.
    assert_eq!(
        recorded_memory_reservations(world),
        vec!["0.3".to_owned()],
        "the note names a reservation the launch was not given"
    );
}

/// The `--gpu-memory-utilization` values among the launched service's recorded
/// engine-recipe flags, in order. What the engine is started with, read from the
/// record the launch wrote rather than from anything printed.
fn recorded_memory_reservations(world: &E2eWorld) -> Vec<String> {
    let record = launched_service_record(world);
    let Some(recipe) = record["engine_recipe_json"].as_str() else {
        return Vec::new();
    };
    let recipe: serde_json::Value =
        serde_json::from_str(recipe).expect("the recorded engine recipe is JSON");
    let flags: Vec<&str> = recipe["required_flags"]
        .as_array()
        .map(|flags| flags.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default();
    flags
        .windows(2)
        .filter(|pair| pair[0] == "--gpu-memory-utilization")
        .map(|pair| pair[1].to_owned())
        .collect()
}

#[then("the deployment summary says vLLM was given a smaller memory reservation")]
async fn assert_summary_names_the_default_reservation(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    // Whitespace-free, so a soft-wrapped row cannot split the phrase. The note is
    // only this line, so a summary that merely contains the flag name elsewhere
    // would not satisfy it.
    let screen_text = screen_without_whitespace(&screen);
    assert!(
        screen_text.contains("thisGPUsharessystemmemory"),
        "the summary must say the GPU shares system memory:\n{screen}"
    );
    assert!(
        screen_text.contains("reserving0.3instead(--gpu-memory-utilization0.3)"),
        "the summary must say which reservation was used:\n{screen}"
    );
    // A modal claim about the default, not a report of a crash: the launch this
    // note is printed on has not failed.
    assert!(
        screen_text.contains("(mostofthedevice'smemory)cancrashtheengineatstartup")
            && !screen_text.contains("hascrashed"),
        "the note must say what the default can do, not that it crashed this launch:\n{screen}"
    );
}

#[then(regex = r"^the launched vLLM server was started with a (\d\.\d) memory reservation$")]
async fn assert_launch_was_given_reservation(world: &mut E2eWorld, fraction: String) {
    assert_eq!(
        recorded_memory_reservations(world),
        vec![fraction],
        "the engine must be started with exactly the one reservation the summary names"
    );
}

#[then("the launched vLLM server was left on vLLM's own memory reservation")]
async fn assert_launch_was_left_on_vllm_default(world: &mut E2eWorld) {
    assert_eq!(
        recorded_memory_reservations(world),
        Vec::<String>::new(),
        "no --gpu-memory-utilization may be passed when no default applies to this host"
    );
}

#[then("the out-of-memory advice describes vLLM's own default reservation")]
async fn assert_oom_advice_describes_the_vllm_default(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    assert!(
        screen_without_whitespace(&screen).contains("vLLMreserves~90%"),
        "a launch on vLLM's own default is told what that default is:\n{screen}"
    );
    assert_eq!(
        recorded_memory_reservations(world),
        Vec::<String>::new(),
        "this launch carried no reservation, which is what makes that advice true of it"
    );
}

#[then("the out-of-memory advice does not repeat the reservation the summary announced")]
async fn assert_oom_advice_does_not_repeat_the_announced_reservation(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    let flattened = screen_without_whitespace(&screen);
    // The announcement is on the screen (the step before this one asserts it), and
    // the post-failure hint that would say the same thing again is not.
    assert!(
        flattened.contains("ranoutofGPUmemory"),
        "the summary must still say this attempt ran out of GPU memory:\n{screen}"
    );
    assert!(
        !flattened.contains("rocm-clialreadylimitedvLLM"),
        "the out-of-memory note repeated what the summary announced before the launch:\n{screen}"
    );
}

#[then("the out-of-memory advice does not describe vLLM's own default reservation")]
async fn assert_oom_advice_omits_the_vllm_default(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    assert!(
        !screen_without_whitespace(&screen).contains("vLLMreserves~90%"),
        "a launch limited to a smaller reservation was told vLLM's default is ~90%:\n{screen}"
    );
}

#[then("the deployment summary does not mention a default memory reservation")]
async fn assert_summary_has_no_default_reservation_note(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    assert!(
        !screen_without_whitespace(&screen).contains("sharessystemmemory"),
        "no default-reservation note may appear when no default was applied:\n{screen}"
    );
}

#[then("the deployment summary says the smoke test failed and does not call the service ready")]
async fn assert_summary_reports_failed_smoke_test(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    let flattened = screen_without_whitespace(&screen);
    assert!(
        flattened.contains("Deploymentsummary(smoketestfailed)"),
        "the heading must say the smoke test failed:\n{screen}"
    );
    assert!(
        flattened.contains("started,smoketestfailed"),
        "the status row must not read `ready`:\n{screen}"
    );
    assert!(
        !flattened.contains("statusready"),
        "a failed smoke test must not leave `status ready` on screen:\n{screen}"
    );
}

/// Matches rocm's own wording of the status line (`the smoke test could not
/// complete`, `local provider returned ...`) around the engine's HTTP status, so
/// it pins that phrasing as well as the engine's reason.
#[then("the deployment summary gives the engine's own reason")]
async fn assert_summary_gives_engine_reason(world: &mut E2eWorld) {
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    let flattened = screen_without_whitespace(&screen);
    // The exact reason the provider reports for the mock's answer, not just a
    // `500` that the ephemeral port or a timestamp-based service id could also
    // contain, and not the reason of some other failed outcome (for example "no
    // ready managed service").
    assert!(
        flattened.contains("thesmoketestcouldnotcomplete")
            && flattened.contains("localproviderreturnedHTTP/1.1500InternalServerError"),
        "the note must carry the engine's HTTP 500 as the reason:\n{screen}"
    );
}

/// Passes with the fix reverted: the smoke request was sent before the fix too.
/// It proves only that the summary's request reached the mock once and was not
/// retried, so the failure the summary shows is that one request's.
#[then("the engine received exactly one chat request")]
async fn assert_engine_received_one_chat_request(world: &mut E2eWorld) {
    let received = world
        .mock
        .as_ref()
        .expect("no mock engine was started")
        .chat_requests()
        .len();
    assert_eq!(
        received, 1,
        "the smoke test must send exactly one chat request to the engine"
    );
}

#[then("the deployment summary names the logs command for that service")]
async fn assert_summary_names_logs_command(world: &mut E2eWorld) {
    let service_id = launched_service_record(world)["service_id"]
        .as_str()
        .expect("the service record has no service_id")
        .to_owned();
    let screen = world
        .tui
        .as_ref()
        .expect("no interactive serve summary")
        .screen_text();
    let flattened = screen_without_whitespace(&screen);
    assert!(
        flattened.contains(&format!("check`rocmlogs--service{service_id}`")),
        "the note must name `rocm logs --service {service_id}` in full:\n{screen}"
    );
}

/// The only assertion behind the "ROCm CLI does not stop the server" promise
/// (README and `rocm serve --help`): a failed smoke test leaves the service
/// record `ready`. It passes with the fix reverted, so it does not check the
/// summary change; the steps above do. The exit code 0 is asserted in the `When`
/// step (`wait_for_exit`).
#[then("the launch's service record is left as ready")]
async fn assert_service_record_unchanged(world: &mut E2eWorld) {
    assert_eq!(
        launched_service_record(world)["status"],
        "ready",
        "a failed smoke test must not change the service record"
    );
}

/// The one service record the fabricated launch wrote.
fn launched_service_record(world: &E2eWorld) -> serde_json::Value {
    let services = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("data")
        .join("services");
    let mut records: Vec<serde_json::Value> = std::fs::read_dir(&services)
        .expect("the launch left no services directory")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .map(|entry| {
            serde_json::from_slice(&std::fs::read(entry.path()).expect("record is readable"))
                .expect("record is JSON")
        })
        .collect();
    assert_eq!(records.len(), 1, "expected exactly the launched service");
    records.remove(0)
}

/// Collapse a rendered PTY screen to its non-whitespace characters, so an
/// assertion survives the terminal soft-wrapping a long line across grid rows
/// (which inserts row breaks mid-phrase / mid-token). Only meaningful for
/// needles that themselves contain no whitespace once collapsed.
fn screen_without_whitespace(screen: &str) -> String {
    screen.chars().filter(|c| !c.is_whitespace()).collect()
}

#[then("the user is told the pinned GPU is unavailable")]
async fn assert_masked_index_message(world: &mut E2eWorld) {
    let output = serve_output(world).to_lowercase();
    // Ordinal 1 must be named and refused by the CLI's own pre-flight: against the
    // active visibility mask ("not available under the active visibility mask") on
    // a multi-GPU host, or as out of range where no visible set could be
    // enumerated. Never a silent remap onto the one visible device (ordinal 0).
    //
    // The accepted wording is deliberately narrow. A bare "not available" would
    // also match the ENGINE's own late rejection ("requested GPU 1 is not
    // available on this host"), which predates this pre-flight — so the scenario
    // would still pass with the CLI-side fix reverted and prove nothing.
    // Requiring the `--gpu index 1` prefix pins the refusal to the CLI and to the
    // requested ordinal.
    assert!(
        output.contains("--gpu index 1")
            && (output.contains("not available under the active visibility mask")
                || output.contains("out of range")),
        "expected the masked GPU index to be reported unavailable, got:\n{}",
        serve_output(world)
    );
}

#[then("the output shows the full model name")]
async fn assert_full_model_name(world: &mut E2eWorld) {
    let runs = world.serve_runs.as_ref().expect("no serve run");
    let run = runs.first().expect("no serve run");
    let resolved = run
        .resolved_model()
        .unwrap_or_else(|| panic!("{}", run.missing_plan_message()));
    assert!(
        resolved.contains('/'),
        "expected a fully qualified model name (org/model), got '{resolved}'\n\nfull output:\n{}",
        run.stdout
    );
}

#[then("the model list output contains only ASCII characters")]
async fn assert_model_list_is_ascii(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no CLI output");
    assert!(
        output.contains("Recommended models"),
        "expected the `rocm model` header to be present, got:\n{output}"
    );
    assert!(
        output.is_ascii(),
        "rocm model output must be ASCII-only; non-ASCII punctuation renders as \
         mojibake on a Windows console using the OEM code page (ROCMAI-543): {output}"
    );
}

/// The build `SHORT_NAME_UNDER_TEST` must expand to on each engine.
///
/// The two differ on purpose: the catalog recipe behind this alias publishes a
/// quantized GGUF for lemonade and the safetensors repo for vLLM, so equality
/// across engines is the wrong check. Naming both refs is what keeps the step
/// able to fail — on a wrong variant, on a missing expansion, and on an override
/// that reached the wrong engine.
const SHORT_NAME_EXPANSIONS: [(&str, &str); 2] = [
    ("lemonade", "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M"),
    ("vllm", "Qwen/Qwen2.5-1.5B-Instruct"),
];

#[then("every engine expands it to the full name of the model it will serve")]
async fn assert_short_name_expansion_per_engine(world: &mut E2eWorld) {
    let runs = world.serve_runs.as_ref().expect("no serve runs");
    assert_eq!(
        runs.len(),
        SHORT_NAME_EXPANSIONS.len(),
        "expected one serve output per engine in {SHORT_NAME_EXPANSIONS:?}"
    );
    for (i, run) in runs.iter().enumerate() {
        // A missing `resolved model:` line means the engine never got far enough
        // to expand the name (e.g. it errored before serving). Fail loudly rather
        // than defaulting to an empty string — otherwise two engines that both
        // fail would pass this check vacuously.
        let Some(resolved) = run.resolved_model() else {
            panic!("engine #{i}: {}", run.missing_plan_message());
        };
        let (_, expected) = SHORT_NAME_EXPANSIONS
            .iter()
            .find(|(engine, _)| *engine == run.engine)
            .unwrap_or_else(|| panic!("no expected expansion recorded for engine {}", run.engine));
        assert_eq!(
            &resolved, expected,
            "engine '{}' expanded {SHORT_NAME_UNDER_TEST:?} to {resolved:?}:\n{}",
            run.engine, run.stdout
        );
    }
}

#[then("the service appears with the correct model name and connection details")]
async fn assert_service_in_list(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
    let model = world.model_name.as_deref().unwrap_or("");
    assert!(
        stdout.to_lowercase().contains(&model.to_lowercase()),
        "model name not in services list:\n{stdout}"
    );
    assert!(
        stdout.contains("127.0.0.1"),
        "endpoint not in services list:\n{stdout}"
    );
}

/// The `device:` value as `rocm serve` / `rocm services list` print it, split
/// into the backend it names and the GPU ordinal it pinned, if any.
///
/// Every engine renders it through
/// `rocm_engine_protocol::format_reported_device`, so the grammar is
/// `<backend>`, then an optional ` gpu <n>`, then an optional ` (<gpu name>)`.
/// `None` for anything else, which is what makes a hardcoded or malformed value
/// fail rather than pass.
fn parse_device_row(value: &str) -> Option<(&str, Option<u32>)> {
    // The name is the only part that may contain spaces, and it is always last
    // and parenthesised. Split on the FIRST " (" so a name with its own
    // parentheses ("AMD Radeon (TM) Graphics") still leaves the head intact.
    let head = match value.split_once(" (") {
        Some((head, name)) if name.ends_with(')') => head,
        Some(_) => return None,
        None => value,
    };
    let mut parts = head.split_whitespace();
    let backend = parts.next()?;
    let ordinal = match parts.next() {
        Some("gpu") => Some(parts.next()?.parse().ok()?),
        // A bare `gpu` with no ordinal is the shape ROCMAI-550 removed; so is
        // any other trailing word.
        Some(_) => return None,
        None => None,
    };
    parts.next().is_none().then_some((backend, ordinal))
}

/// How long the `device:` row may take to show up after the serve returned.
///
/// It is not available the instant a service is recorded `ready`:
/// `engines/lemonade` reports `"unknown"` until its own `inference_verified`
/// probe has come back, and `fetch_service_device` drops `"unknown"` rather
/// than printing it. So there is a real window in which a correct
/// implementation has no row yet, and failing on the first look would make
/// this step flake on timing rather than on behavior.
const DEVICE_ROW_DEADLINE: Duration = Duration::from_secs(90);

/// The value of the first row labelled `device` in `text`, trimmed.
///
/// Two renderers, two shapes, and this has to read both: `services_text.rs`
/// writes `device: <value>`, while `serve_summary.rs`'s `render_summary`
/// writes a column of padded labels and no colon at all
/// (`  device        <value>` — pinned by its own
/// `device_row_shown_only_when_known` test, which asserts
/// `starts_with("device")`). An earlier revision looked only for `"device:"`,
/// so it could never have matched a deployment summary even when one carried
/// the row.
///
/// The label has to end where it ends: `rocm serve`'s non-interactive plan
/// prints a `device_policy:` row, and matching that here would compare a
/// policy against a device.
fn device_row_value(text: &str) -> Option<&str> {
    text.lines().find_map(|line| {
        let rest = line.trim_start().strip_prefix("device")?;
        let rest = rest.strip_prefix(':').unwrap_or(rest);
        if !rest.starts_with(char::is_whitespace) {
            return None;
        }
        Some(rest.trim()).filter(|value| !value.is_empty())
    })
}

/// ROCMAI-550: `rocm services list` must show the backend/device the engine
/// actually selected (read live from its `Healthcheck` RPC), not just that a
/// service exists. Reuses `assert_service_in_list`'s model-name match so this
/// only checks the row for the service this scenario just started.
///
/// It asserts the VALUE, not merely the presence of the row. A row whose value
/// were empty, malformed, or nailed to a constant would satisfy "starts with
/// `device:`" while reporting nothing real, so this parses it and holds it to
/// three independent facts:
///
/// 1. it has the `<backend> [gpu <n>] [(<name>)]` shape every engine reports;
/// 2. the backend is one this engine can actually have selected - only
///    Lemonade has a Vulkan path, so `vulkan` from `vllm` or `aim` is wrong,
///    and `unknown` is wrong from any of them;
/// 3. it equals what the `rocm serve` deployment summary printed for the same
///    service — *when* that summary printed a device row at all, which is a
///    documented maybe rather than a promise (see the comment at that
///    comparison, and `serve_summary::DeploymentSummary::device`). Facts 1 and
///    2 are what discriminate on today's lanes; fact 3 does not run, because
///    the summary these scenarios capture is pipe-redirected and therefore the
///    row-less plain form. The comment at that comparison says so in full
///    rather than letting the name of this step imply coverage it has not got.
/// The row is polled rather than read once: see [`DEVICE_ROW_DEADLINE`] for
/// the window in which a correct implementation legitimately has no row yet.
/// Running out of that window is an assertion naming what was last seen, not a
/// panic on the first look.
#[then("the services list reports the engine's actual backend device")]
async fn assert_services_list_reports_device(world: &mut E2eWorld) {
    let model = world.model_name.clone().unwrap_or_default();
    let deadline = Instant::now() + DEVICE_ROW_DEADLINE;
    // The last thing looked at, so a timeout can show it rather than just
    // saying it timed out: the service's own block when there was one, else the
    // whole listing (which is the evidence for the service having gone missing).
    let mut last_seen;
    let device = loop {
        let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
        match stdout
            .split("\n- ")
            .find(|block| block.to_lowercase().contains(&model.to_lowercase()))
        {
            Some(block) => {
                last_seen = block.to_owned();
                if let Some(device) = device_row_value(&last_seen) {
                    break device.to_owned();
                }
            }
            None => last_seen = stdout,
        }
        if Instant::now() >= deadline {
            // The service log and router health say whether the engine was
            // serving while its record stayed `starting`.
            let evidence =
                service_evidence(world.endpoint.clone(), world.chat_evidence_inputs()).await;
            panic!(
                "after {}s `rocm services list` still reports no `device:` line for \
                 {model} - the engine's Healthcheck RPC should report the backend it \
                 actually selected once the service is serving:\n{last_seen}\n{evidence}",
                DEVICE_ROW_DEADLINE.as_secs()
            );
        }
        tokio::time::sleep(Duration::from_secs(3)).await;
    };
    let block = last_seen.as_str();
    let (backend, ordinal) = parse_device_row(&device).unwrap_or_else(|| {
        panic!(
            "`device: {device}` is not the `<backend> [gpu <n>] [(<name>)]` shape \
             every engine reports, so it cannot be the engine's own answer:\n{block}"
        )
    });

    let engine = block
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("engine:"))
        .map_or_else(
            || panic!("services-list entry for {model} has no engine:\n{block}"),
            str::trim,
        );
    // Only Lemonade has a Vulkan llama.cpp backend; vLLM and AIM are ROCm-only,
    // so `vulkan` from either would mean the row is not coming from the engine
    // that served. `unknown` is the engines' own "I have no state for this",
    // which `fetch_service_device` is supposed to drop rather than print.
    let allowed: &[&str] = match engine {
        "lemonade" => &["rocm", "vulkan"],
        _ => &["rocm"],
    };
    assert!(
        allowed.contains(&backend),
        "`device: {device}` names backend `{backend}`, which the `{engine}` \
         engine cannot have selected (expected one of {allowed:?}):\n{block}"
    );

    // The dynamic half of the row, which the backend check above cannot reach.
    //
    // `vllm` and `aim` hardcode their backend word (`reported_device` in each
    // engine's `state.rs` passes the literal `"rocm"`, correctly - neither has a
    // non-ROCm backend), so for those engines the allow-list above is satisfied
    // by any implementation, including a static one. What is NOT static is the
    // GPU name: it comes from the engine's own recorded `gpu_name`, so a stub
    // that reports nothing, or echoes the backend word back as the name, fails
    // here. That is what lets this step discriminate on the vLLM canary at all,
    // rather than only on Lemonade.
    //
    // Conditional on the name being present, and that is a limitation rather
    // than an oversight: `Launched::gpu_indices` is an `Option` precisely so
    // "could not tell" is distinct from "no GPU", so a correct engine may
    // legitimately report a bare backend. Asserting presence outright is the
    // same false failure this function's note below records an earlier revision
    // making.
    //
    // The ORDINAL is deliberately not asserted — a finding answered, not a gap
    // overlooked. `parse_device_row` already rejects anything that is not a
    // `u32`, and every current lane is single-GPU, so the only value a correct
    // implementation can report is `0` — exactly what a stubbed or reverted one
    // would report too. A bound like `ordinal < 64` reads as a check and
    // discriminates nothing. Making it mean something needs a second source for
    // the expected ordinal: a scenario that pins `--gpu`, or a multi-GPU lane.
    // Neither exists today, so the honest thing is to not imply otherwise.
    let _ = ordinal;
    if let Some((_, name)) = device.split_once(" (") {
        let name = name.trim_end_matches(')').trim();
        assert!(
            !name.is_empty() && !name.eq_ignore_ascii_case(backend),
            "`device: {device}` carries a GPU name that is empty or just the \
             backend word echoed back, so it cannot be the adapter the engine \
             actually reported:\n{block}"
        );
    }

    // The same fact, read from the other surface. `rocm serve` printed this row
    // at launch; nothing else in these scenarios inspects that summary, so
    // without this the summary half of ROCMAI-550 has no live assertion at all.
    //
    // Only when the summary HAS the row. Its absence is not a defect and must
    // not be asserted against, in either direction:
    //
    // * `serve` asks the engine once the launch reports `ready` and retries
    //   only within `engine_ipc::SERVE_DEVICE_PROBE_BUDGET` (~6s), because the
    //   row is informational and the alternative is holding a terminal;
    // * `engines/lemonade` answers `"unknown"` until its own
    //   `inference_verified` probe returns, which for a model still loading can
    //   be far longer than that - which is exactly why the Given step then
    //   polls `/v1/models` for up to minutes;
    // * so a correct `rocm serve` can print `status ready` with no `device:`
    //   row, while `rocm services list` - asked later, after this step has
    //   waited - has one.
    //
    // An earlier revision asserted that a `ready` summary must carry the row.
    // That is the exact false failure this note describes, and it was invisible
    // only because serve-07 is xfail'd on lemonade+linux (see the comment on
    // that scenario in model_serving.feature). What remains asserted is the
    // half that is a real invariant: the two surfaces read one engine over one
    // RPC, so where both speak they must say the same thing.
    //
    // **State plainly what this cannot do today.** On every current lane the
    // comparison below does not run at all, and not for the reason above:
    // `world.serve_summary` is `rocm serve`'s stdout captured by
    // `run_rocm_bounded`, which redirects it to a file, so
    // `serve_cmd.rs`'s `summary_mode` (`background && stdout().is_terminal()`)
    // is false and the CLI takes `print_managed_launch_plain`, which renders no
    // device row in any state. The device row is an interactive-summary
    // feature. So this is a cross-check that is *armed* — `device_row_value`
    // reads both renderers' shapes, and it fires for any Given that captures a
    // summary through a PTY — but today nothing drives these two scenarios
    // that way, and the backend assertion above is what actually discriminates
    // for serve-05 and serve-07. Making it live means driving the vLLM and
    // Lemonade per-PR serve canaries through a `TuiSession` (as serve-28/41/60
    // do for their mock launches), which is a change to the canaries' own
    // harness and is tracked separately rather than smuggled in here.
    // And only when a summary was recorded at all. The backend assertion above
    // is this step's real invariant and has already run; the cross-surface
    // comparison is an extra that needs a Given which captured `rocm serve`'s
    // own output. serve-05 and serve-07 both have one today, but panicking here
    // would fail any future scenario reusing this Then for the backend check
    // alone — a failure about the fixture rather than about the product.
    let Some(summary) = world.serve_summary.as_deref() else {
        return;
    };
    if let Some(summary_device) = device_row_value(summary) {
        assert_eq!(
            summary_device, device,
            "`rocm serve` and `rocm services list` must report the same device \
             for one service; they read it from the same Healthcheck RPC"
        );
    }
}

#[then("the list reports the attempt and how to look at it")]
async fn assert_past_attempts_reported(world: &mut E2eWorld) {
    let stdout = world
        .cli_output
        .as_deref()
        .expect("no CLI output captured - did the When step run?");
    // Guard the premise: a record really is hidden from this view. If the
    // planted record ever started showing up as a row, the assertions below
    // would be testing the wrong branch.
    assert!(
        !stdout.contains("- e2e-mock"),
        "the default view must still hide the failed record:\n{stdout}"
    );
    assert!(
        stdout.contains("Past attempts: 1 local server record(s) that are no longer running."),
        "the default view must count the record it hides:\n{stdout}"
    );
    assert!(
        stdout.contains("rocm services list --all"),
        "the user must be told how to see the hidden record:\n{stdout}"
    );
    assert!(
        stdout.contains("rocm services logs e2e-mock"),
        "the user must be given a pasteable command to read the log:\n{stdout}"
    );
    // The two lines above only let the user look. Every hidden record keeps an
    // unrotated engine log, so this is the one line that gets that space back.
    assert!(
        stdout.contains("Reclaim the space: rocm services prune"),
        "the user must be told how to reclaim the space:\n{stdout}"
    );
    assert!(
        !stdout.contains("Status: none ready"),
        "the header must not claim nothing is recorded:\n{stdout}"
    );
}

#[then("the connection details match the actual server port")]
async fn assert_endpoint_port(world: &mut E2eWorld) {
    let mock = world.mock.as_ref().expect("no mock server running");
    let port = mock.port();
    let (stdout, _, _) = crate::run_rocm(world, &["services", "list"]);
    assert!(
        stdout.contains(&port.to_string()),
        "port {port} not found in services list:\n{stdout}"
    );
}

#[then("the service uses the next automatic port")]
async fn assert_next_automatic_port(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    let rc = world.cli_rc.expect("no serve command was run");
    assert!(
        rc == 0,
        "{}",
        e2e_cucumber::cli_failure_report(
            &["serve", "<model>", "--engine", "<engine>", "--managed"],
            rc,
            stdout,
            stderr,
        )
    );
    let expected = format!("endpoint: http://127.0.0.1:{}/v1", adjacent_port());
    let disclosure_line = stdout
        .lines()
        .position(|line| line.trim() == "Port: automatic; endpoint shown after launch");
    let endpoint_line = stdout.lines().position(|line| line.trim() == expected);
    assert!(
        endpoint_line.is_some(),
        "expected `{expected}` in real serve output:\n{stdout}"
    );
    assert!(
        disclosure_line.is_some_and(|d| d < endpoint_line.unwrap()),
        "the automatic-port disclosure must print before the resolved endpoint:\n{stdout}"
    );
}

/// Extract the engine name from a serve plan's `engine: <name>` line.
fn selected_engine(output: &str) -> &str {
    let Some(engine) = reported_engine(output) else {
        panic!("no 'engine:' line in serve output:\n{output}");
    };
    engine
}

/// A distinctive substring of a model id that appears in the served endpoint's
/// `/v1/models` response, for [`model_is_ready`]'s readiness check. Strips the
/// `org/` prefix and the `-GGUF` catalog marker so a resolved catalog id
/// (`Qwen3-4B-Instruct-2507-GGUF`) matches the concrete artifact the endpoint
/// reports (`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`) — both share the base
/// `Qwen3-4B-Instruct-2507`.
pub(crate) fn ready_substr_for(model_id: &str) -> &str {
    let base = model_id.rsplit('/').next().unwrap_or(model_id);
    base.strip_suffix("-GGUF")
        .or_else(|| base.strip_suffix("-gguf"))
        .unwrap_or(base)
}

#[then("an engine is selected automatically")]
async fn assert_engine_auto_selected(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no serve output");
    // Parse the actual engine the CLI chose from the `engine: <name>` plan line,
    // not just the presence of the word — and assert it is one of the supported
    // serving engines. Since #79 the only serving backends are lemonade and
    // vllm; auto-selection landing on a removed engine (pytorch/atom/sglang/
    // llama-cpp) is a regression this must catch.
    let engine = selected_engine(output);
    assert!(
        matches!(engine, "lemonade" | "vllm"),
        "auto-selected an unsupported engine '{engine}' (expected lemonade or vllm):\n{output}"
    );
}

#[then("vLLM is selected as the default engine")]
async fn assert_vllm_default(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no serve output");
    // The serve must have actually launched, not just printed a correct plan: a
    // non-zero rc after a good plan-print (e.g. the engine fails to start) would
    // otherwise go undetected since this scenario only inspected the plan line.
    let rc = world.cli_rc.expect("no serve rc recorded");
    assert!(
        rc == 0,
        "{}",
        e2e_cucumber::cli_failure_report(
            &["serve", "<default engine>", "--managed"],
            rc,
            output,
            world.cli_stderr.as_deref().unwrap_or(""),
        )
    );
    let engine = selected_engine(output);
    assert_eq!(
        engine, "vllm",
        "expected vLLM as the default engine on an Instinct GPU, got '{engine}':\n{output}"
    );
}

#[then("the model is reachable")]
async fn assert_model_reachable(world: &mut E2eWorld) {
    let endpoint = world.endpoint.as_ref().expect("no endpoint configured");
    let expected = world.model_name.as_deref().expect("no model name set");
    let url = format!("{endpoint}/models");
    let resp: serde_json::Value = reqwest::get(&url)
        .await
        .unwrap_or_else(|e| panic!("GET {url} failed: {e}"))
        .json()
        .await
        .unwrap_or_else(|e| panic!("GET {url} returned non-JSON: {e}"));
    let ids: Vec<&str> = resp["data"]
        .as_array()
        .map(|d| d.iter().filter_map(|m| m["id"].as_str()).collect())
        .unwrap_or_default();
    // Assert THIS scenario's model is the one listed — not merely "some model" —
    // so a leaked prior serve still answering on the shared port can't satisfy it.
    assert!(
        ids.iter().any(|id| model_ids_match(id, expected)),
        "endpoint {url} does not list the served model '{expected}'; got {ids:?}"
    );
}

#[then("the model responds to inference requests")]
async fn assert_endpoint_responds(world: &mut E2eWorld) {
    crate::send_chat(world).await;
    let resp = world.chat_response.as_ref().expect("no chat response");
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(!content.is_empty(), "empty reply in chat response: {resp}");
    // Verify the reply came from THIS scenario's model, so a leaked prior serve
    // on the shared port can't answer in its place.
    let expected = world.model_name.as_deref().expect("no model name set");
    let resp_model = resp["model"].as_str().unwrap_or("");
    assert!(
        model_ids_match(resp_model, expected),
        "inference reply model '{resp_model}' does not identify the served '{expected}'"
    );
}

#[then("the response contains a model reply")]
async fn assert_response_has_reply(world: &mut E2eWorld) {
    let resp = world.chat_response.clone().expect("no chat response");
    // A server that answers with an error body returns normally from the request
    // helper, so its service log, health and the process state are read here.
    if resp["choices"].as_array().is_none_or(Vec::is_empty) {
        let evidence = service_evidence(world.endpoint.clone(), world.chat_evidence_inputs()).await;
        panic!("no choices in chat response: {resp}\n{evidence}");
    }
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(!content.is_empty(), "empty reply in chat response: {resp}");
}

#[then("the response identifies the correct model")]
async fn assert_response_model_correct(world: &mut E2eWorld) {
    let resp = world.chat_response.as_ref().expect("no chat response");
    let resp_model = resp["model"].as_str().unwrap_or("");
    let expected = world.model_name.as_deref().unwrap_or("");
    assert!(
        model_ids_match(resp_model, expected),
        "response model '{resp_model}' does not identify '{expected}'"
    );
}

/// Whether a chat response's `model` field identifies the model we served.
///
/// vLLM echoes the exact id we passed (`Qwen/Qwen3.5-0.8B`), so a plain
/// containment holds. Lemonade instead reports the concrete GGUF artifact it
/// loaded — e.g. serving `Qwen3-0.6B-GGUF` yields `Qwen3-0.6B-Q4_0.gguf` — so an
/// exact/containment check on the catalog name fails even though it IS the right
/// model. Compare on a normalized base (lowercased, `.gguf` and the `-gguf`
/// catalog suffix and quantization tokens like `-q4_0` stripped) and accept a
/// match in either direction.
fn model_ids_match(resp_model: &str, expected: &str) -> bool {
    e2e_cucumber::model_id::model_ids_match(resp_model, expected)
}

// ── `--require-api-key` reuse refusal (#604) ──────────────────────────

/// Catalog id of the built-in Lemonade smoke-test recipe (`model_catalog.json`).
/// Its `engine_recipes` list is empty, so a plain serve of this model on
/// `lemonade` with no extra flags resolves `engine_recipe: None` — the planted
/// record below omits `engine_recipe_json` (defaults to `null`) to match, so
/// the idempotency guard's recipe-mismatch check never fires and the scenario
/// reaches the `--require-api-key` check it exists to exercise.
const REUSE_REFUSAL_MODEL: &str = "Qwen3-0.6B-GGUF";
const REUSE_REFUSAL_ENGINE: &str = "lemonade";
const REUSE_REFUSAL_SERVICE_ID: &str = "lemonade-e2e-reuse";

/// Plants a live, unauthenticated managed-service record for
/// [`REUSE_REFUSAL_MODEL`]/[`REUSE_REFUSAL_ENGINE`] — matching the idempotency
/// guard's key of `(engine, canonical_model_id)` only, not a real listening
/// port or process, so no actual Lemonade load is needed. `supervisor_pid: 0`
/// is the documented placeholder for "no process recorded yet", so the
/// liveness overlay reads `status` at face value instead of checking a PID —
/// the same trick `service_stop_steps.rs` uses, and for the same reason: a
/// *real* PID here would be actively harmful, since the World's teardown runs
/// `rocm services stop <id> --yes` for every record left in the isolated tree.
#[given("an unauthenticated Lemonade service is already running for that model")]
async fn plant_unauthenticated_lemonade_service(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path();
    let services_dir = root.join("data").join("services");
    let states_dir = root
        .join("data")
        .join("engines")
        .join(REUSE_REFUSAL_ENGINE)
        .join("state");
    std::fs::create_dir_all(&services_dir).expect("failed to create services dir");
    std::fs::create_dir_all(&states_dir).expect("failed to create engine state dir");

    let manifest = services_dir.join(format!("{REUSE_REFUSAL_SERVICE_ID}.json"));
    let record = serde_json::json!({
        "service_id": REUSE_REFUSAL_SERVICE_ID,
        "engine": REUSE_REFUSAL_ENGINE,
        "model_ref": REUSE_REFUSAL_MODEL,
        "canonical_model_id": REUSE_REFUSAL_MODEL,
        "host": "127.0.0.1",
        // Discard port: nothing here depends on a real server answering on it —
        // the idempotency guard matches on engine + canonical model id only.
        "port": 9,
        "endpoint_url": "http://127.0.0.1:9/v1",
        "mode": "managed",
        "status": "starting",
        "supervisor_pid": 0,
        "engine_pid": null,
        "requires_api_key": false,
        "engine_recipe_json": null,
        "manifest_path": manifest,
        "log_path": services_dir.join(format!("{REUSE_REFUSAL_SERVICE_ID}.log")),
        "engine_state_path": states_dir.join(format!("{REUSE_REFUSAL_SERVICE_ID}.json")),
        "created_at_unix_ms": 1_700_000_000_000_u64,
    });
    std::fs::write(
        &manifest,
        serde_json::to_vec_pretty(&record).expect("failed to serialize record"),
    )
    .expect("failed to write service record");
    std::fs::write(
        states_dir.join(format!("{REUSE_REFUSAL_SERVICE_ID}.json")),
        serde_json::json!({ "status": "starting" }).to_string(),
    )
    .expect("failed to write engine state");
}

#[when("the user serves that same model again with --require-api-key")]
async fn user_serves_requiring_api_key(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "serve",
            REUSE_REFUSAL_MODEL,
            "--engine",
            REUSE_REFUSAL_ENGINE,
            "--managed",
            "--require-api-key",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user serves that same model again on an explicit port other than the running one")]
async fn user_serves_other_explicit_port(world: &mut E2eWorld) {
    let other_port = PortBlock::current().other_explicit_port().to_string();
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "serve",
            REUSE_REFUSAL_MODEL,
            "--engine",
            REUSE_REFUSAL_ENGINE,
            "--managed",
            "--port",
            &other_port,
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the CLI refuses and names the port the running service uses")]
async fn assert_refused_naming_running_port(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no serve rc recorded");
    let output = serve_output(world);
    assert!(
        rc != 0,
        "an explicit port the running service does not use must be refused:\n{output}"
    );
    assert!(
        output.contains(REUSE_REFUSAL_SERVICE_ID)
            && output.contains("on port 9,")
            && output.contains(&format!(
                "port {} would not be used",
                PortBlock::current().other_explicit_port()
            )),
        "the refusal must name the running service and both ports:\n{output}"
    );
}

#[then("the CLI names the exact command to stop the existing service")]
async fn assert_names_stop_command(world: &mut E2eWorld) {
    let output = serve_output(world);
    assert!(
        output.contains(&format!(
            "rocm services stop {REUSE_REFUSAL_SERVICE_ID} --yes"
        )),
        "the refusal must name the way out, directly runnable with --yes: {output}"
    );
}

/// A second record, `e2e-stopped`, on the default serve port: the service the
/// restart scenario tries to bring back. Cloned from the `e2e-mock` record
/// `reserve_default_serve_port` planted, so its shape is the one the CLI reads.
#[given("a stopped managed service is recorded on the default serve port")]
async fn plant_stopped_service_on_default_port(world: &mut E2eWorld) {
    let services = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("services");
    let mut record: serde_json::Value = serde_json::from_slice(
        &std::fs::read(services.join("e2e-mock.json")).expect("read e2e-mock record"),
    )
    .expect("parse e2e-mock record");
    record["service_id"] = "e2e-stopped".into();
    record["status"] = "stopped".into();
    record["manifest_path"] = services.join("e2e-stopped.json").to_string_lossy().into();
    record["log_path"] = services.join("e2e-stopped.log").to_string_lossy().into();
    record["engine_state_path"] = services
        .join("e2e-stopped.state.json")
        .to_string_lossy()
        .into();
    std::fs::write(
        services.join("e2e-stopped.json"),
        serde_json::to_vec_pretty(&record).expect("serialize record"),
    )
    .expect("write stopped record");
}

#[when("the user restarts the stopped service")]
async fn user_restarts_stopped_service(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["services", "restart", "e2e-stopped", "--yes"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the restart is refused naming the service that holds the port")]
async fn assert_restart_refused_naming_holder(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no restart rc recorded");
    let output = serve_output(world);
    assert!(
        rc != 0,
        "the restart must be refused, but exited 0:\n{output}"
    );
    assert!(
        output.contains("e2e-mock") && output.contains("recorded on that port"),
        "the refusal must name the service holding the port:\n{output}"
    );
    // Nothing was spawned: the stopped record is still stopped.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path();
    let record: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("data").join("services").join("e2e-stopped.json"))
            .expect("read stopped record"),
    )
    .expect("parse stopped record");
    assert_eq!(record["status"], "stopped", "{record}");
}

#[then("the CLI refuses and names the exact command to stop the existing service")]
async fn assert_refused_with_stop_hint(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no serve rc recorded");
    let output = serve_output(world);
    assert!(
        rc != 0,
        "reusing an unauthenticated service must not satisfy --require-api-key, but serve exited 0:\n{output}"
    );
    assert!(
        output.contains("without authentication"),
        "the refusal must say why it refused: {output}"
    );
    assert!(
        output.contains(&format!(
            "rocm services stop {REUSE_REFUSAL_SERVICE_ID} --yes"
        )),
        "the refusal must name the way out, directly runnable with --yes: {output}"
    );
}

#[then("running that command actually stops the service")]
async fn assert_stop_hint_clears_the_service(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(
        world,
        &["services", "stop", REUSE_REFUSAL_SERVICE_ID, "--yes"],
    );
    assert!(
        stdout.contains("stopped"),
        "stopping the planted service must report success:\n{stdout}"
    );
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path();
    let manifest = root
        .join("data")
        .join("services")
        .join(format!("{REUSE_REFUSAL_SERVICE_ID}.json"));
    let bytes = std::fs::read(&manifest).expect("failed to read service record");
    let record: serde_json::Value =
        serde_json::from_slice(&bytes).expect("failed to parse service record");
    assert_eq!(
        record.get("status").and_then(serde_json::Value::as_str),
        Some("stopped"),
        "the on-disk record must persist the stop, got:\n{record}"
    );
}

#[when("the user serves a model with both --wait and --verbose")]
async fn serve_wait_and_verbose(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["serve", "qwen", "--wait", "--verbose"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the CLI refuses and names the conflicting flags")]
async fn serve_wait_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    let text = format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or(""),
        world.cli_stderr.as_deref().unwrap_or("")
    );
    assert!(rc != 0, "expected refusal, got rc=0:\n{text}");
    assert!(
        text.contains("--wait") && text.contains("--verbose"),
        "expected both flags named, got:\n{text}"
    );
}

/// Hook hygiene, shared by the `@id:serve-oom-launch-memory-guidance` and
/// `@id:serve-smoke-failure-summary` scenarios: it records that no daemon was
/// started, and it does NOT discriminate the `if !e2e_simulate_oom_launch()`
/// guard in `serve_cmd.rs`. `ensure_background_helper_running_with` returns early
/// unless a watcher is enabled, and the isolated config these scenarios run in
/// enables none, so removing the guard leaves both scenarios green.
///
/// `simulate_oom_managed_launch` writes a record (`starting`, or `ready` in its
/// `ready` mode) for a process that never existed, so
/// `ensure_background_helper_running_quiet` would leave a
/// `rocm daemon` supervising a pid that will never appear — and nothing in this
/// scenario's teardown stops it. Observed in the wild as daemons outliving their
/// e2e checkout by days.
///
/// The guard would only matter in a config with a watcher enabled, which no
/// scenario here sets up; this step would catch a daemon in that case. Both
/// artefacts the autostart path can leave are checked, since the daemon
/// publishes its runtime-state only after it is up — a spawn caught in the
/// window before that shows up as a claim and nothing else.
#[then("no background automation daemon was left behind")]
async fn no_background_automation_daemon_was_left_behind(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("automations");

    let state_path = root.join("runtime-state.json");
    if let Ok(text) = std::fs::read_to_string(&state_path) {
        let state: serde_json::Value =
            serde_json::from_str(&text).expect("automation runtime-state is not valid JSON");
        assert_ne!(
            state.get("running").and_then(serde_json::Value::as_bool),
            Some(true),
            "a fabricated launch must not start the automation daemon, but \
             {} says one is running:\n{text}",
            state_path.display()
        );
    }

    let claim_path = root.join("autostart.claim");
    assert!(
        !claim_path.is_file(),
        "a fabricated launch must not even claim a daemon autostart, but {} exists: {:?}",
        claim_path.display(),
        std::fs::read_to_string(&claim_path).ok()
    );
}

/// Arms the scripted startup death. Also waives serve's no-GPU pre-flight and
/// engine preparation, so the black-box test reaches a real spawn on a host with
/// neither GPU hardware nor an installed runtime.
#[given("the managed engine dies during startup")]
async fn managed_engine_dies_during_startup(world: &mut E2eWorld) {
    world.command_env.push((
        rocm_core::MANAGED_ENGINE_STARTUP_FAILURE_TEST_ENV,
        "1".into(),
    ));
}

#[then("serving fails and names the engine's own log")]
async fn assert_startup_death_names_log(world: &mut E2eWorld) {
    let output = serve_output(world);
    // A binary built without `rocm/e2e-test-hooks` never arms the scripted death:
    // on a GPU lane it launches a real engine, which this exit-code check is the
    // first to notice — so it names the feature as the likely cause.
    assert_ne!(
        world.cli_rc,
        Some(0),
        "an engine that died at startup must fail the serve (if it did not die at \
         all, check the binary under test was built with `rocm/e2e-test-hooks`):\n{output}"
    );
    // See the note in assert_lemonade_preparation_retry_is_bounded: the seam that
    // scripts the death also waives the no-GPU pre-flight, so this refusal can
    // only appear when the binary under test was built without the feature. That
    // diagnosis is specific to a host with no usable GPU, where the pre-flight is
    // what stops such a binary.
    assert!(
        !output.contains("no usable AMD GPU detected"),
        "serve stopped at the no-GPU pre-flight, so the binary under test was \
         built without the `rocm/e2e-test-hooks` feature and never reached the \
         engine launch:\n{output}"
    );
    assert!(
        output.contains("managed engine exited immediately"),
        "expected the launch to report the engine's immediate exit:\n{output}"
    );
    // The child is detached, so its own log is the only account of why it died —
    // the user has to be told where it is. The path is read off the record the
    // launch left behind, not matched as a `.log` suffix that any incidental
    // mention of a log would satisfy; and it is the path `rocm` itself recorded,
    // so a Windows 8.3 short form cannot make the comparison disagree with itself.
    //
    // The two platforms reach this through different branches of the message.
    // On Unix the parent redirects the child's stdio into the log, so the dead
    // child's output is there and the message carries a tail. On Windows the
    // detached spawn does not redirect, and the scripted child never receives
    // `--log`, so the log stays empty and only the no-tail branch runs. Naming
    // the path is the claim both branches share, and it is the one pinned here.
    let records = lemonade_service_records(world);
    let log_paths: Vec<&str> = records
        .iter()
        .filter_map(|record| record["log_path"].as_str())
        .collect();
    assert!(
        !log_paths.is_empty(),
        "the failed launch left no lemonade service record"
    );
    assert!(
        log_paths.iter().any(|path| output.contains(path)),
        "expected the failure to name the engine's own service log {log_paths:?}:\n{output}"
    );
    assert_failed_launches_left_their_claims(&records, 1);
}

/// Every lemonade service record in the scenario's isolated data folder, read
/// raw from disk.
fn lemonade_service_records(world: &E2eWorld) -> Vec<serde_json::Value> {
    let services = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("data")
        .join("services");
    std::fs::read_dir(&services)
        .unwrap_or_else(|e| panic!("no services dir at {}: {e}", services.display()))
        .filter_map(|entry| std::fs::read_to_string(entry.ok()?.path()).ok())
        .filter_map(|json| serde_json::from_str::<serde_json::Value>(&json).ok())
        .filter(|record| record["engine"] == "lemonade")
        .collect()
}

/// `launches` failed launches of an engine that died at startup each left one
/// record: `stopped`, and still the claim as it was written.
fn assert_failed_launches_left_their_claims(records: &[serde_json::Value], launches: usize) {
    // Read raw from disk, not through `rocm services`, whose liveness refresh
    // would rewrite the very fields pinned here. `stopped`, not `failed`:
    // `rocmd`'s recovery restarts a managed `failed` record that carries no stop
    // marker, which would respawn the launch this serve just reported as failed.
    let statuses: Vec<&str> = records
        .iter()
        .filter_map(|record| record["status"].as_str())
        .collect();
    assert_eq!(
        statuses,
        vec!["stopped"; launches],
        "each failed launch must leave its record `stopped`, not claiming the engine \
         and model"
    );
    // The startup check saw the child die, so the record never names it: the
    // pid is free, and a later stop or cleanup must not signal whatever process
    // reuses it. On Windows no start-time token was captured for the dead
    // engine, so nothing else would tell that process from it. Both platforms
    // leave the claim as it was written, before any child was put on record.
    let pids: Vec<(serde_json::Value, serde_json::Value)> = records
        .iter()
        .map(|record| {
            (
                record["supervisor_pid"].clone(),
                record["engine_pid"].clone(),
            )
        })
        .collect();
    assert_eq!(
        pids,
        vec![(serde_json::json!(0), serde_json::Value::Null); launches],
        "a child the startup check saw die must not be named by the record"
    );
}

#[when("the user serves the same model again")]
async fn user_serves_the_same_model_again(world: &mut E2eWorld) {
    // Re-arm the scripted death: the runner consumes the scenario env on each
    // invocation, and the retry has to die the same way to be recognisable.
    world.command_env.push((
        rocm_core::MANAGED_ENGINE_STARTUP_FAILURE_TEST_ENV,
        "1".into(),
    ));
    user_serves_with_failing_lemonade_preparation(world).await;
}

#[then("that serve reaches the engine launch again and fails the same way")]
async fn assert_retry_reaches_the_engine_launch(world: &mut E2eWorld) {
    // The retry reaches the engine launch again and dies there the same way,
    // rather than being answered by the first launch's record as an engine already
    // starting. The `stopped` status asserted by the previous step is what frees
    // the engine and model for it.
    let output = serve_output(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the retry should fail the same way, not succeed:\n{output}"
    );
    assert!(
        output.contains("managed engine exited immediately"),
        "the retry must reach the engine launch again rather than being turned \
         away by the previous failed launch:\n{output}"
    );
    // The retry's own cleanup left its record the same way, beside the first.
    assert_failed_launches_left_their_claims(&lemonade_service_records(world), 2);
}

/// Serve this host's small model on loopback with `--require-api-key`, so the
/// CLI generates a key and stores it before the engine starts. The serve still
/// waits a fixed 45 seconds for the engine (`READINESS_WAIT` in
/// `apps/rocm/src/service_launch/readiness.rs`) and then exits 0, reporting a
/// server still loading as `starting`, but the check does not depend on
/// readiness: the key file is what the scenario checks, it exists from before
/// the spawn, and an engine still loading when the serve returns is not a
/// failure here. The World's teardown stops the service.
#[when("the user serves a model that requires an API key")]
async fn user_serves_model_requiring_api_key(world: &mut E2eWorld) {
    let (model, engine, _) = host_serve_target();
    ensure_serve_port_free().await;
    // Bounded like `serve_and_wait`: a `rocm serve --managed` that never returns
    // must fail this scenario, not stall the lane.
    let (stdout, stderr, rc) = crate::run_rocm_bounded(
        world,
        &[
            "serve",
            model,
            "--engine",
            engine,
            "--managed",
            "--require-api-key",
        ],
        e2e_cucumber::serve_log::serve_cli_budget(serve_timeout_for(world)),
    );
    assert_eq!(
        rc, 0,
        "`rocm serve {model} --engine {engine} --managed --require-api-key` failed:\n\
         stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

// ── ROCMAI-541: scripted-engine post-startup death / external stop ─────────
//
// Both scenarios below spawn a REAL managed child — the `rocm` binary itself,
// re-invoked as `__engine-serve-http` — rather than a planted record, but swap
// out the real Lemonade/vLLM dispatch for a scripted stand-in
// (`run_scripted_e2e_engine_serve_http` in `apps/rocm/src/engine_ipc.rs`, armed by
// `ROCM_E2E_SCRIPTED_ENGINE`) so the child can survive past both platforms'
// early-startup liveness checks and then either die or run until stopped,
// without any GPU. Both attach with `--verbose` under piped (non-TTY) stdio,
// so both exercise `stream_attached_logs_no_tty` and
// `run_attached_service`'s `AttachOutcome::ServerExited` arm specifically —
// the ROCMAI-541 code path, not the background-launch readiness wait. Unit
// tests cover that path instead:
// `wait_for_record_ready_ends_promptly_for_a_record_already_dead_on_disk`
// (`service_launch/readiness.rs`) for a dead engine, which ROCMAI-482 made
// fast; for one that stays alive without ever binding a port, a real HTTP
// readiness wait still runs out the full 45s timeout, which is why driving
// that case here would cost it for no extra coverage.

/// Engine the scripted-engine scenarios launch under. Lemonade because it
/// manages its own runtime, so `serve_cmd.rs`'s "no active ROCm runtime
/// configured" guard is skipped for it and reaching the scripted dispatch
/// needs only the no-GPU pre-flight and the self-managed-install call
/// bypassed — not a fake ROCm runtime too. Not the *only* engine that would
/// do: `engine_manages_own_runtime` (`engine_install_env.rs`) answers true
/// for `aim` as well. See `scripted_engine_death` in `serve_cmd.rs`.
const SCRIPTED_ENGINE: &str = "lemonade";
/// A short recipe name `resolve_lemonade_model_ref` resolves purely locally
/// (no network, no GPU) — the same model `serve-18` already relies on this
/// resolving on the no-GPU lane.
const SCRIPTED_ENGINE_MODEL: &str = "Qwen3-0.6B-GGUF";

/// A port nothing holds right now, asked of the OS rather than hardcoded.
///
/// These two scenarios used fixed 11483/11484, which a busy self-hosted lane
/// can collide on — and a collision fails the serve for a reason that has
/// nothing to do with what the scenario tests. The listener closes before this
/// returns, so it is the same inherently racy bind-then-release every other
/// port helper in this suite uses; the scenario's own serve claims the port
/// immediately afterwards.
fn scripted_engine_free_port() -> String {
    std::net::TcpListener::bind("127.0.0.1:0")
        .expect("failed to bind a loopback port for the scripted serve")
        .local_addr()
        .expect("failed to read the bound loopback address")
        .port()
        .to_string()
}

fn scripted_engine_services_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("data")
        .join("services")
}

fn read_json_file(path: &std::path::Path) -> serde_json::Value {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|error| panic!("failed to parse {}: {error}", path.display()))
}

/// The scripted engine's service record and its paired engine-state file
/// (named by the record's own `engine_state_path` field).
///
/// Reads the manifest by its known `service_id` (`<service_id>.json` — see
/// `AppPaths::service_manifest_path`) rather than scanning the services dir
/// for "the newest record" (ROCMAI-541): a concurrent recovery mechanism
/// could otherwise make that ambiguous.
fn scripted_engine_record_and_state_for(
    world: &E2eWorld,
    service_id: &str,
) -> (serde_json::Value, serde_json::Value) {
    let manifest_path = world.app_paths().service_manifest_path(service_id);
    let record = read_json_file(&manifest_path);
    record_and_state_from(record)
}

fn record_and_state_from(record: serde_json::Value) -> (serde_json::Value, serde_json::Value) {
    let engine_state_path = record
        .get("engine_state_path")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("record has no engine_state_path: {record}"));
    let engine_state = read_json_file(std::path::Path::new(engine_state_path));
    (record, engine_state)
}

/// Extract the `service_id` the CLI printed for an attached managed launch
/// (`println!("  service_id: {service_id}");` in `run_attached_service`) from
/// its captured stdout (ROCMAI-541). Deterministic and tied to this exact
/// invocation, unlike scanning the services dir afterward for "the newest
/// record".
fn parse_service_id_from_output(output: &str) -> Option<String> {
    output.lines().find_map(|line| {
        line.trim_start()
            .strip_prefix("service_id: ")
            .map(str::to_owned)
    })
}

/// Guard against a binary built without `rocm/e2e-test-hooks`: without that
/// feature `ROCM_E2E_SCRIPTED_ENGINE` does not exist, so serving falls through
/// to the ordinary no-GPU pre-flight refusal instead of reaching the scripted
/// engine. The scenarios armed by `ROCM_E2E_SIMULATE_OOM_LAUNCH` use the same
/// check for the same refusal, with `rocm/e2e-oom-fault-injection` as the
/// feature that hook needs — the same failure mode (and the same guard shape)
/// `assert_lemonade_preparation_retry_is_bounded` already checks for.
fn assert_scripted_hook_was_reached(output: &str) {
    assert!(
        !output.contains("no usable AMD GPU detected"),
        "serve stopped at the no-GPU pre-flight, so the binary under test was \
         built without the `rocm/e2e-test-hooks` feature and never reached the \
         scripted engine. E2E lanes that pre-build `rocm` and export \
         ROCM_CLI_BINARY must pass `--features rocm/e2e-test-hooks`, matching \
         what `cargo xtask e2e` builds for itself:\n{output}"
    );
}

#[given("the scripted engine is armed to die shortly after startup")]
async fn scripted_engine_armed_to_die(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_E2E_SCRIPTED_ENGINE", "1".into()));
    // Long enough to clear both platforms' early-startup liveness checks
    // (~200ms) with margin; short enough that the scenario stays fast.
    world
        .command_env
        .push(("ROCM_E2E_SCRIPTED_ENGINE_DEATH_MS", "1500".into()));
}

#[when("the user serves a model expecting the engine to crash after startup")]
async fn user_serves_expecting_scripted_crash(world: &mut E2eWorld) {
    let port = scripted_engine_free_port();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            SCRIPTED_ENGINE_MODEL,
            "--engine",
            SCRIPTED_ENGINE,
            "--port",
            &port,
            "--verbose",
        ],
    );
    // Captured from the CLI's own printed output (ROCMAI-541) — right here,
    // before any `Then` step would otherwise need to re-derive it by scanning
    // the services dir for "the newest record", which a concurrent recovery
    // mechanism could make ambiguous.
    world.scripted_service_id = parse_service_id_from_output(&stdout);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The one key file the serve wrote belongs to the service it recorded, holds
/// a key, and is mode 0600 exactly: no group or other bit, and nothing the
/// owner would need missing.
#[then("the server's API key is kept where only that user can read it")]
async fn endpoint_key_is_owner_only(world: &mut E2eWorld) {
    let services_dir = world.app_paths().data_dir.join("services");
    let key_files: Vec<PathBuf> = std::fs::read_dir(&services_dir)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", services_dir.display()))
        .map(|entry| entry.expect("services dir entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "endpoint-key"))
        .collect();
    assert_eq!(
        key_files.len(),
        1,
        "expected exactly one endpoint key file in {}, found {key_files:?}",
        services_dir.display()
    );
    let key_file = &key_files[0];
    let record = key_file.with_extension("json");
    assert!(
        record.is_file(),
        "the key file {} has no service record beside it",
        key_file.display()
    );
    let key = std::fs::read_to_string(key_file).expect("the owner can read the key back");
    assert!(
        !key.trim().is_empty(),
        "the key file {} is empty",
        key_file.display()
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(key_file)
            .expect("key file metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode,
            0o600,
            "the key file {} is mode {mode:o}, not 0600",
            key_file.display()
        );
    }
    #[cfg(not(unix))]
    panic!("this step checks a Unix file mode; its scenario is tagged @requires-os:linux");
}

#[then("serving fails with a non-zero exit and names the crash")]
async fn assert_scripted_crash_fails(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no serve rc recorded");
    let output = serve_output(world);
    assert_scripted_hook_was_reached(&output);
    assert_ne!(rc, 0, "expected a non-zero exit, got 0:\n{output}");
    assert!(
        output.contains("exited unexpectedly"),
        "expected the crash to be reported as an unexpected exit: {output}"
    );
    // That wrapper is not enough on its own. `managed_engine_exit_failure_detail`
    // prints "exited unexpectedly" even when the log tail is EMPTY, so asserting
    // only it would stay green in exactly the failure ROCMAI-541 is about: the
    // engine's reason reaching neither the log nor the user. Pin the engine's
    // OWN message in both places instead.
    //
    // What this does NOT pin, despite an earlier comment here claiming it: the
    // Windows stdio attach. The in-child backstop
    // (`record_engine_serve_http_failure`) appends the reason to this same log
    // file directly, independent of stdout/stderr, so the assertion below stays
    // green with the attach reverted — and on Linux the attach is not exercised
    // at all. What it pins is that the reason reaches the log by *some* route,
    // which is the user-visible guarantee; the attach itself is covered at the
    // unit level by `a_detached_child_writes_both_streams_into_the_log`.
    let service_id = world
        .scripted_service_id
        .clone()
        .expect("no scripted service_id captured from the serve's own output");
    let log = scripted_service_log(world, &service_id);
    assert!(
        log.contains(SCRIPTED_ENGINE_DEATH_REASON),
        "the engine's own failure reason never reached the service log — the bug \
         this scenario exists for. Log was:\n{log}"
    );
    assert!(
        output.contains(SCRIPTED_ENGINE_DEATH_REASON),
        "the engine's own failure reason never reached the user:\n{output}"
    );
}

/// The scripted engine's own death message, which must survive from the
/// detached child all the way to the service log and the user. Must match the
/// `bail!` in `run_scripted_e2e_engine_serve_http`.
const SCRIPTED_ENGINE_DEATH_REASON: &str = "scripted e2e engine death after startup";

/// Read the service log the way `rocm logs` would: off the `log_path` the
/// manifest records, rather than re-deriving it.
fn scripted_service_log(world: &E2eWorld, service_id: &str) -> String {
    let manifest_path = world.app_paths().service_manifest_path(service_id);
    let record = read_json_file(&manifest_path);
    let log_path = record
        .get("log_path")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("record has no log_path: {record}"));
    match std::fs::read(log_path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(error) => panic!("failed to read service log {log_path}: {error}"),
    }
}

#[then("the service record and its engine state both read failed")]
async fn assert_scripted_crash_marks_failed(world: &mut E2eWorld) {
    let service_id = world
        .scripted_service_id
        .clone()
        .expect("no scripted service_id captured from the serve's own output");
    let (record, engine_state) = scripted_engine_record_and_state_for(world, &service_id);
    // These two halves pin DIFFERENT writers, and only the first is parent-side.
    // The manifest is never touched by the engine child, so `failed` there can
    // only have come from `run_attached_service`'s `ServerExited` branch and its
    // `still_watching_this_supervisor` guard.
    assert_eq!(record["status"], "failed", "manifest: {record}");
    // The engine state file, by contrast, is stamped by
    // `record_engine_serve_http_failure` inside the child itself, so this half
    // would stay green even if the parent-side write were deleted. It is kept
    // deliberately: that in-child backstop is part of the same fix (it covers
    // engines that error without updating their own state file), and is worth
    // pinning — just not as evidence for the parent-side path.
    assert_eq!(
        engine_state["status"], "failed",
        "engine state: {engine_state}"
    );
}

#[given("the scripted engine is armed to run until stopped")]
async fn scripted_engine_armed_to_run(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_E2E_SCRIPTED_ENGINE", "1".into()));
}

/// Kill `child` and collect its combined stdout+stderr, best-effort. Used to
/// diagnose a hung wait before it falls through to a generic timeout panic
/// (ROCMAI-541).
fn kill_and_collect_combined_output(mut child: std::process::Child) -> String {
    let _ = child.kill();
    match child.wait_with_output() {
        Ok(output) => format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) => format!("(failed to collect output after kill: {error})"),
    }
}

#[when("the user attaches to the scripted serve in the background")]
async fn user_attaches_scripted_serve_in_background(world: &mut E2eWorld) {
    let port = scripted_engine_free_port();
    let mut cmd = Command::new(crate::rocm_binary());
    cmd.args([
        "serve",
        SCRIPTED_ENGINE_MODEL,
        "--engine",
        SCRIPTED_ENGINE,
        "--port",
        &port,
        "--verbose",
    ]);
    world.isolate_cmd(&mut cmd);
    for (key, value) in std::mem::take(&mut world.command_env) {
        cmd.env(key, value);
    }
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    let child = cmd
        .spawn()
        .expect("failed to spawn the attached scripted serve");
    world.recorded_process = Some(child);

    // Wait for the service record to name a real, running engine pid — not
    // merely for the file to exist. `spawn_managed_engine_child` writes the
    // record twice: once before the child spawns (a placeholder with pid 0,
    // which `terminate_recorded_service_pids` would silently skip), and again
    // after, with the real pid and `status: "running"`. Stopping on the first
    // write's strength would stop nothing and let the scripted engine run to
    // its own safety ceiling instead.
    let dir = scripted_engine_services_dir(world);
    let deadline = Instant::now() + Duration::from_secs(30);
    // Captured here, the moment the record is first seen `running` (ROCMAI-541
    // N5/N3) — not re-derived later by scanning the services dir for "the
    // newest record", which a concurrent recovery mechanism could make
    // ambiguous by the time `another shell stops that service` or the final
    // `Then` step runs.
    let found_service_id = loop {
        let running_service_id = std::fs::read_dir(&dir).ok().and_then(|entries| {
            entries.flatten().find_map(|entry| {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("json") {
                    return None;
                }
                let value = std::fs::read(&path)
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())?;
                if value["status"] != "running" {
                    return None;
                }
                value["service_id"].as_str().map(str::to_owned)
            })
        });
        if let Some(service_id) = running_service_id {
            break service_id;
        }
        if Instant::now() >= deadline {
            // Diagnose before the generic timeout panic (ROCMAI-541): a
            // binary under test built without the `rocm/e2e-test-hooks`
            // feature never reaches the scripted engine at all, so this loop
            // would otherwise just spin for the full 30s and panic with a
            // message that gives no hint why. Kill the attached process and
            // check its own output for that specific cause first.
            let child = world
                .recorded_process
                .take()
                .expect("scenario recorded no attached serve process");
            let output = kill_and_collect_combined_output(child);
            assert_scripted_hook_was_reached(&output);
            panic!(
                "the scripted engine's service record never reached `running` under {}:\n{output}",
                dir.display()
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    world.scripted_service_id = Some(found_service_id);
}

#[when("another shell stops that service while it is attached")]
async fn another_shell_stops_scripted_service(world: &mut E2eWorld) {
    // The id captured when `user_attaches_scripted_serve_in_background` first
    // saw this exact record `running` (ROCMAI-541) — not re-derived here by
    // scanning the services dir for "the newest record", which a concurrent
    // recovery mechanism could make ambiguous.
    let service_id = world
        .scripted_service_id
        .clone()
        .expect("no scripted service_id captured while waiting for the attach to come up");
    let stdout = crate::run_rocm_ok(world, &["services", "stop", &service_id, "--yes"]);
    assert!(
        stdout.contains("stopped"),
        "the stop must report success:\n{stdout}"
    );
}

#[then("the attached serve exits zero and reports a stop, not a crash")]
async fn assert_attached_serve_reports_stop(world: &mut E2eWorld) {
    let child = world
        .recorded_process
        .take()
        .expect("scenario recorded no attached serve process");
    let output = child
        .wait_with_output()
        .expect("failed to wait for the attached serve process");
    let rc = output.status.code().unwrap_or(-1);
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_scripted_hook_was_reached(&combined);
    assert_eq!(
        rc, 0,
        "an externally stopped attach must exit 0, got {rc}:\n{combined}"
    );
    assert!(
        combined.contains("server process exited"),
        "expected the benign-stop message: {combined}"
    );
    assert!(
        !combined.contains("exited unexpectedly"),
        "an intentional external stop must not be reported as a crash: {combined}"
    );
}

#[then("the service record does not read failed")]
async fn assert_scripted_stop_not_marked_failed(world: &mut E2eWorld) {
    // Read by the id captured at attach time (ROCMAI-541), not by scanning
    // for "the newest record" — see `another_shell_stops_scripted_service`.
    let service_id = world
        .scripted_service_id
        .clone()
        .expect("no scripted service_id captured while waiting for the attach to come up");
    let (record, engine_state) = scripted_engine_record_and_state_for(world, &service_id);
    assert_ne!(
        record["status"], "failed",
        "manifest wrongly marked failed: {record}"
    );
    assert_ne!(
        engine_state["status"], "failed",
        "engine state wrongly marked failed: {engine_state}"
    );
}

// ── Device policies the command offers ─────────────────────────────

#[when("the user serves a model under each device policy the command offers")]
async fn user_serves_under_each_device_policy(world: &mut E2eWorld) {
    let (help, _, _) = crate::run_rocm(world, &["serve", "--help"]);
    let policies = e2e_cucumber::help_text::advertised_values(&help, "device");
    // A harness guard, not the contract: `serve --help` has always advertised
    // some device policy, so an empty list means this step could not read the
    // shape it renders today, not that the command stopped offering any. It is
    // its own failure so a help-format change cannot be mistaken for the command
    // refusing a policy it advertises.
    assert!(
        !policies.is_empty(),
        "could not read any device policy out of `--device`'s block in `serve --help`, in \
         either an inline `[possible values: ...]` or a `Possible values:` list of `- name:` \
         entries. This is a harness read failure, not a verdict on the command:\n{help}"
    );
    let (model, engine, _) = host_serve_target();
    // One line per policy, so a failure names which one was refused. This runs
    // only where there is no GPU, so no serve can actually start and each of
    // these returns promptly.
    let mut transcript = Vec::new();
    for policy in &policies {
        let (stdout, stderr, rc) = crate::run_rocm(
            world,
            &["serve", model, "--engine", engine, "--device", policy],
        );
        transcript.push(format!("{policy}\t{rc}\t{stdout}{stderr}"));
    }
    world.cli_outputs = Some(transcript);
}

#[then("no policy is refused for being that policy")]
async fn assert_no_policy_refused(world: &mut E2eWorld) {
    let transcript = world
        .cli_outputs
        .as_ref()
        .expect("no serve attempts recorded");
    // On this lane every policy is refused for the same host-level reason, that
    // the machine has no GPU, and that refusal is not what this scenario is
    // about. What it must not find is a refusal aimed at the POLICY: a command
    // that offers a choice and then rejects the user for making it.
    //
    // Matched on the refusal wording rather than on "named the policy and
    // failed", because the ordinary host-level refusal names the policy too
    // (`device_policy: gpu_required; no active ROCm runtime is configured`), so a
    // name-plus-nonzero-rc rule would call every run on this lane a rejection.
    // Three wordings are recognised: the two `parse_device_policy` in
    // `apps/rocm/src/gpu_policy.rs` uses to turn a policy down for being that
    // policy ("CPU mode is not a fallback path", "unsupported device policy"),
    // and clap's own, which is what a value that is advertised but not accepted
    // as a value looks like. Matched lowercased, which is why the literals below
    // differ in case from the source. If a product wording moves, this falls back
    // to the clap branch alone, still a check but no longer the one described, so
    // a miss here means the strings need re-sourcing, not that the command
    // stopped refusing.
    let rejected: Vec<&String> = transcript
        .iter()
        .filter(|line| {
            let lower = line.to_lowercase();
            lower.contains("cpu mode is not a fallback path")
                || lower.contains("unsupported device policy")
                || (lower.contains("invalid value") && lower.contains("--device"))
        })
        .collect();
    assert!(
        rejected.is_empty(),
        "`serve --help` offers these device policies, but the command refuses one for being \
         what it is:\n{}",
        rejected
            .iter()
            .map(|line| format!("  {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

// ── A supervised engine ends with its supervisor (#1280) ───────────────────

/// A `rocmd supervise` the scenario started, with the engine host it runs and
/// the process that engine started. The supervisor is killed and reaped on
/// drop, so it never outlives the scenario.
#[derive(Debug)]
pub struct SupervisedEngine {
    supervisor: std::process::Child,
    service_id: String,
    host: rocm_core::ProcessIdentity,
    engine_process: rocm_core::ProcessIdentity,
}

impl Drop for SupervisedEngine {
    fn drop(&mut self) {
        let _ = self.supervisor.kill();
        let _ = self.supervisor.wait();
    }
}

/// `source` at `dest`: a hard link where the filesystem allows one, otherwise a
/// copy written without holding a write handle on `dest` (see
/// `rocm_core::fake_executable`), so the first run of it cannot fail with
/// `ETXTBSY`.
///
/// `source` is resolved first. A `PATH` lookup can return a symlink, and
/// `hard_link` links the symlink itself, not the file it names: a relative target
/// would then resolve against the new directory, the link would succeed, and the
/// binary beside `rocmd` would not be there.
fn place_binary(source: &std::path::Path, dest: &std::path::Path) {
    let source = std::fs::canonicalize(source)
        .unwrap_or_else(|error| panic!("failed to resolve {}: {error}", source.display()));
    let source = source.as_path();
    if std::fs::hard_link(source, dest).is_ok() {
        return;
    }
    let contents = std::fs::read(source)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", source.display()));
    rocm_core::fake_executable::write_fake_executable(dest, contents)
        .unwrap_or_else(|error| panic!("failed to place {}: {error}", dest.display()));
}

#[given("a supervised service running a scripted engine that has started a process of its own")]
async fn supervised_scripted_engine(world: &mut E2eWorld) {
    use super::automations_steps::wait_until;

    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .to_path_buf();
    // `rocmd` runs the engine through the `rocm` installed beside it, so the two
    // builds under test have to sit in one directory.
    let bin = root.join("supervised-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the supervised bin directory");
    let rocm_name = crate::rocm_binary();
    let rocm = if e2e_cucumber::binary_path::names_a_path(&rocm_name) {
        std::fs::canonicalize(&rocm_name)
            .unwrap_or_else(|error| panic!("failed to resolve {rocm_name}: {error}"))
    } else {
        super::lifecycle_steps::which_on_path(&rocm_name)
            .unwrap_or_else(|| panic!("`{rocm_name}` is not on PATH"))
    };
    place_binary(&rocm, &bin.join("rocm"));
    place_binary(&crate::rocmd_binary(), &bin.join("rocmd"));

    let service_id = "supervised-scripted-engine".to_owned();
    let port = scripted_engine_free_port();
    let child_pid_file = root.join("scripted-engine-child.pid");
    let log = |name: &str| {
        std::fs::File::create(root.join(name)).expect("failed to create a supervisor log")
    };
    let mut command = Command::new(bin.join("rocmd"));
    command.args([
        "supervise",
        service_id.as_str(),
        "--engine",
        SCRIPTED_ENGINE,
        "--model-ref",
        SCRIPTED_ENGINE_MODEL,
        "--canonical-model-id",
        SCRIPTED_ENGINE_MODEL,
        "--port",
        port.as_str(),
        "--device-policy",
        "cpu_allowed",
    ]);
    world.isolate_cmd(&mut command);
    command
        .env("ROCM_E2E_SCRIPTED_ENGINE", "1")
        .env("ROCM_E2E_SCRIPTED_ENGINE_CHILD_PID_FILE", &child_pid_file)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log("supervisor.out")))
        .stderr(Stdio::from(log("supervisor.err")));
    // Registered with the world the moment it exists, as the attached scripted
    // serve step does, so teardown ends it when the wait below panics before both
    // identities are known; it moves into `SupervisedEngine` once they are.
    world.recorded_process = Some(command.spawn().expect("failed to start `rocmd supervise`"));

    let manifest = world.app_paths().service_manifest_path(&service_id);
    let supervisor = &mut world.recorded_process;
    let mut identities = None;
    wait_until(
        "the supervised engine and its process to be recorded",
        || {
            if let Ok(Some(status)) = supervisor
                .as_mut()
                .expect("the supervisor is registered")
                .try_wait()
            {
                panic!(
                    "`rocmd supervise` exited with {status} before its engine was up:\n{}\n{}",
                    std::fs::read_to_string(root.join("supervisor.out")).unwrap_or_default(),
                    std::fs::read_to_string(root.join("supervisor.err")).unwrap_or_default()
                );
            }
            let host_pid = std::fs::read(&manifest)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|record| record["engine_pid"].as_u64())
                .and_then(|pid| u32::try_from(pid).ok())
                .filter(|pid| *pid != 0);
            let own_pid = std::fs::read_to_string(&child_pid_file)
                .ok()
                .and_then(|pid| pid.trim().parse::<u32>().ok());
            if let (Some(host_pid), Some(own_pid)) = (host_pid, own_pid) {
                // A start-time is part of the identity: with none, nothing could
                // tell the process from a stranger that later takes its PID, and
                // the teardown below ends the engine's process by this identity.
                let (host, own) = (
                    rocm_core::ProcessIdentity::capture(host_pid),
                    rocm_core::ProcessIdentity::capture(own_pid),
                );
                if host.start_ticks.is_some() && own.start_ticks.is_some() {
                    identities = Some((host, own));
                }
            }
            identities.is_some()
        },
    )
    .await;
    let (host, engine_process) = identities.expect("the wait returned without the identities");
    let supervisor = world
        .recorded_process
        .take()
        .expect("the supervisor is registered");
    // The process the engine started is not in the service manifest, so a host
    // that left it running could not be found through it: teardown ends it by the
    // identity captured here, if it is still that process.
    world.recorded_descendant = Some(engine_process);
    world.supervised_engine = Some(SupervisedEngine {
        supervisor,
        service_id,
        host,
        engine_process,
    });
}

#[when("the supervising process is killed without warning")]
async fn supervising_process_killed(world: &mut E2eWorld) {
    let engine = world
        .supervised_engine
        .as_mut()
        .expect("no supervised service was started");
    // `Child::kill` is `SIGKILL` on Unix, which runs nothing in the supervisor.
    engine
        .supervisor
        .kill()
        .expect("failed to kill the supervisor");
    let status = engine
        .supervisor
        .wait()
        .expect("failed to reap the supervisor");
    assert!(
        !status.success(),
        "the supervisor was meant to be killed, not to exit cleanly: {status}"
    );
}

#[then("the engine and the process it started both end")]
async fn engine_and_its_process_end(world: &mut E2eWorld) {
    use super::automations_steps::wait_until;

    let engine = world
        .supervised_engine
        .as_ref()
        .expect("no supervised service was started");
    let (host, engine_process) = (engine.host, engine.engine_process);
    // The host looks at its supervisor once a second and gives what it ends a
    // short grace; `wait_until` leaves room for a loaded lane.
    wait_until("the engine to end after its supervisor was killed", || {
        rocm_core::identity_state(&host) == rocm_core::IdentityState::Gone
    })
    .await;
    wait_until(
        "the process the engine started to end after its supervisor was killed",
        || rocm_core::identity_state(&engine_process) == rocm_core::IdentityState::Gone,
    )
    .await;
}

#[then("the service is recorded as failed so that it is restarted, not as a clean stop")]
async fn service_recorded_failed_not_stopped(world: &mut E2eWorld) {
    let service_id = world
        .supervised_engine
        .as_ref()
        .expect("no supervised service was started")
        .service_id
        .clone();
    // After the listing the previous step ran: a listing is what demotes a record
    // whose processes are gone to `stopped`, which the daemon's recovery skips.
    let manifest = world.app_paths().service_manifest_path(&service_id);
    let record: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&manifest)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", manifest.display())),
    )
    .expect("the service manifest is JSON");
    assert_eq!(
        record["status"], "failed",
        "a service whose supervisor was killed must read `failed` (restarted by the \
         daemon), not `stopped`: {record}"
    );
    assert!(
        record["stop_requested_unix_ms"].is_null(),
        "nobody asked for this stop: {record}"
    );
}

#[then("the service is no longer listed as running")]
async fn service_no_longer_listed_running(world: &mut E2eWorld) {
    let service_id = world
        .supervised_engine
        .as_ref()
        .expect("no supervised service was started")
        .service_id
        .clone();
    let (stdout, stderr, rc) = crate::run_rocm(world, &["services", "list"]);
    assert_eq!(rc, 0, "`rocm services list` failed:\n{stdout}\n{stderr}");
    // A live server row is `- <id>` on its own line; the "Past attempts" footer
    // also names a hidden record, so a substring search would read that as listed.
    assert!(
        !stdout
            .lines()
            .any(|line| line.trim_end().strip_prefix("- ") == Some(service_id.as_str())),
        "the killed supervisor's service is still listed as running:\n{stdout}"
    );
}

/// The directory the stand-in GPU backend is planted in, inside the scenario's
/// isolated root so nothing survives it.
///
/// Gated with its one caller below: the stand-in is a shell script, so only a
/// Unix lane plants one, and an ungated helper is dead code on Windows.
#[cfg(unix)]
fn planted_backend_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("planted-backend")
}

/// Plant a stand-in GPU backend whose `--version` and `--list-devices` answer
/// the way `script` says, and point the backend test run at it.
///
/// The run this reaches is the install-time one: `rocm serve --managed` on the
/// scenario's fresh root installs the Lemonade engine first, and that install
/// test-runs the backend. The serve-time run needs a real `llama-server` under
/// the runtime tree, which no mock lane has, so it is unit-tested instead. What
/// these scenarios hold is the half that is the same either way -- a `rocm
/// serve` refused in seconds, with the exit code and a fix.
///
/// A shell script rather than a built fixture binary: what matters is how it
/// ends, and `sh` can be made to end any way at all -- including with the signal
/// a crashing program dies of, which no Rust fixture can produce reliably.
///
/// Written through [`rocm_core::fake_executable::write_fake_executable`] rather
/// than `std::fs::write`, like every other stand-in this suite plants: up to 64
/// scenarios run as threads of this one process, so a plain write leaves a write
/// fd that a sibling thread's spawn can inherit, and the first run of the script
/// fails with `ETXTBSY`. That helper writes from a short-lived child instead, so
/// this process never holds the fd at all.
#[cfg(unix)]
fn plant_backend_behaving_like(world: &mut E2eWorld, script: &str) {
    let dir = planted_backend_dir(world);
    std::fs::create_dir_all(&dir).expect("create the planted backend directory");
    let binary = dir.join("llama-server");
    rocm_core::fake_executable::write_fake_executable(&binary, script)
        .expect("write the planted backend");
    world.command_env.push((
        "ROCM_E2E_LEMONADE_BACKEND_TEST_RUN_BINARY",
        binary.into_os_string(),
    ));
}

/// The exit code the stand-in crashing backend dies with.
///
/// 134 is what a program killed by `SIGABRT` reports through a shell, so this
/// is a plausible crash rather than an invented number. Which code it is does
/// not matter to the behaviour; that it reaches the user, in both bases, does.
const PLANTED_CRASH_EXIT_CODE: i32 = 134;

#[cfg(unix)]
#[given("the GPU backend Lemonade would serve with crashes as soon as it is run")]
async fn backend_crashes_when_run(world: &mut E2eWorld) {
    plant_backend_behaving_like(
        world,
        &format!("#!/bin/sh\nexit {PLANTED_CRASH_EXIT_CODE}\n"),
    );
}

#[cfg(unix)]
#[given("the GPU backend Lemonade would serve with starts but reports no GPU device")]
async fn backend_reports_no_gpu(world: &mut E2eWorld) {
    // It runs, answers both questions, and its device list is empty -- which is
    // exactly what a Vulkan build whose loader finds no driver prints.
    plant_backend_behaving_like(
        world,
        "#!/bin/sh\n\
         case \"$1\" in\n\
         --version) echo 'version: 0 (planted)'; exit 0 ;;\n\
         --list-devices) echo 'Available devices:'; exit 0 ;;\n\
         esac\n\
         exit 0\n",
    );
}

/// The whole-run budget a refusal has to land inside.
///
/// The readiness wait this replaces is two minutes, and the point of the
/// change is that a backend that will not run is reported long before that.
/// Thirty seconds leaves room for the CLI's own startup on a contended runner
/// while still failing loudly if the refusal ever moves back behind a wait.
const REFUSAL_BUDGET: Duration = Duration::from_secs(30);

#[then("serving is refused in seconds rather than after a readiness timeout")]
async fn serving_refused_quickly(world: &mut E2eWorld) {
    let output = lemonade_backend_refusal(world);
    let elapsed = world
        .cli_elapsed
        .expect("no command duration recorded - did the When step run?");
    assert!(
        elapsed < REFUSAL_BUDGET,
        "the refusal took {elapsed:?}, which is a wait, not a test run:\n{output}"
    );
    assert!(
        output.contains("will not run"),
        "the refusal must say the backend would not run:\n{output}"
    );
}

#[then("the refusal reports the exit code the backend crashed with, in hexadecimal")]
async fn refusal_reports_the_exit_code(world: &mut E2eWorld) {
    let output = lemonade_backend_refusal(world);
    assert!(
        output.contains(&PLANTED_CRASH_EXIT_CODE.to_string()),
        "the exit code is missing from the refusal:\n{output}"
    );
    assert!(
        output.contains(&format!("0x{PLANTED_CRASH_EXIT_CODE:08X}")),
        "the exit code must also be shown in hex, which is how a Windows crash code is \
         published:\n{output}"
    );
}

#[then("the refusal names a fix, and the CLI explains that fix when it is asked for")]
async fn refusal_names_a_fix_the_cli_explains(world: &mut E2eWorld) {
    let output = lemonade_backend_refusal(world);
    let fix_id = output
        .split("apply with: rocm fix ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap_or_else(|| panic!("the refusal names no fix to apply:\n{output}"))
        .to_owned();
    // Run exactly what the user was told to run. An id the catalog does not
    // have exits 2 with "unknown fix id", so this is what proves the line is
    // live rather than well-formed.
    let plan = crate::run_rocm_ok(world, &["fix", &fix_id]);
    assert!(
        plan.contains(&fix_id),
        "`rocm fix {fix_id}` does not answer for the id it was given:\n{plan}"
    );
    // The remedy that clears this condition is replacing the backend, so the
    // plan has to name it. Without this the fix could resolve and still tell
    // the user nothing that helps.
    assert!(
        plan.contains("rocm engines install lemonade --reinstall"),
        "the fix does not name the step that puts a working backend back:\n{plan}"
    );
}

#[then("serving is refused rather than run on the CPU")]
async fn serving_refused_rather_than_cpu(world: &mut E2eWorld) {
    let output = lemonade_backend_refusal(world);
    assert!(
        output.contains("listed no GPU device"),
        "the refusal must say the backend saw no GPU:\n{output}"
    );
    assert!(
        output.contains("run the model on the CPU"),
        "the refusal must say what it is refusing to do:\n{output}"
    );
}

#[then("the user is told to look at the GPU rather than at the backend")]
async fn told_to_look_at_the_gpu(world: &mut E2eWorld) {
    let output = lemonade_backend_refusal(world);
    assert!(
        output.contains("rocm examine"),
        "the refusal must say where to look:\n{output}"
    );
    assert!(
        !output.contains("apply with: rocm fix"),
        "a backend that runs is not the crashing-backend entry's problem, so the refusal must \
         not send the user there:\n{output}"
    );
}

/// The failed serve's output, with the harness note every assertion above would
/// otherwise repeat: without the `rocm/e2e-test-hooks` build there is no hook,
/// the serve takes its ordinary no-GPU path, and none of these Thens can pass.
fn lemonade_backend_refusal(world: &E2eWorld) -> String {
    let output = format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or_default(),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    assert_ne!(
        world.cli_rc,
        Some(0),
        "serving with a backend that cannot serve must fail:\n{output}"
    );
    assert!(
        output.contains("llama.cpp backend"),
        "no backend test run in the output: was `rocm` built with `rocm/e2e-test-hooks`, which \
         `cargo xtask e2e` enables?\n{output}"
    );
    output
}
