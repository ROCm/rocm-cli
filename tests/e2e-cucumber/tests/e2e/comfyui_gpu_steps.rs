// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `comfyui-24` in `comfyui.feature`: ComfyUI started by
//! `rocm comfyui start` on the managed ROCm runtime runs on the AMD GPU and
//! draws a picture.
//!
//! The scenario installs ComfyUI with the existing install steps, then starts
//! it the way a user does and checks, in order, what `start`, `status` and
//! `logs` print, what ComfyUI's own `/system_stats` says about its devices,
//! and that `/prompt` turns a text-to-image workflow into a PNG or JPEG file.
//! Every verdict is a function of [`e2e_cucumber::comfyui_gpu`], where its own
//! tests run without a GPU. This file only runs commands and waits.
//! It also places the workflow's checkpoint in ComfyUI's models folder (downloaded
//! through the shared downloader on a blocking thread when missing), and every long
//! wait prints a heartbeat line after eight seconds of silence.
//!
//! The ComfyUI it starts is a real detached process. Its identity is recorded
//! on the World as soon as `start` returns, so teardown ends it when a step
//! fails before the scenario's own stop. A `rocm comfyui stop` that did its
//! job leaves nothing for teardown to do.

use std::path::{Path, PathBuf};
use std::time::Duration;

use cucumber::{then, when};
use e2e_cucumber::comfyui_gpu::{
    self, CHECKPOINT_DOWNLOAD, CHECKPOINT_NAME, CHECKPOINT_SIZE_BYTES, CHECKPOINT_SUBFOLDER,
    CatWorkflow, PromptProgress,
};
use e2e_cucumber::polled_deadline::{PolledDeadline, RetryTiming};
use rocm_core::step_progress::StepProgress;
use serde_json::{Value, json};

use crate::E2eWorld;
use crate::e2e::comfyui_steps::running_state_path;

/// The address ComfyUI is started on.
const HOST: &str = "127.0.0.1";

/// How long ComfyUI may take to answer, and a picture to be drawn. A cold
/// start loads torch and the GPU libraries; the picture is 18 sampler steps.
const COMFYUI_WAIT: Duration = Duration::from_mins(6);

/// How often a wait on ComfyUI looks again.
const POLL: Duration = Duration::from_secs(2);

/// How long ComfyUI may keep answering after `rocm comfyui stop` returned.
const STOP_WAIT: Duration = Duration::from_mins(1);

/// How long `rocm comfyui start` may run before the step kills it: its five
/// minute GPU check plus its three minute wait for ComfyUI to answer, and two
/// minutes over. A `start` that never returns fails the step with a message
/// instead of holding the GPU lane.
const START_DEADLINE: Duration = Duration::from_mins(10);

/// A request to ComfyUI's HTTP API gives up after this long.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

fn client() -> reqwest::Client {
    // Loopback only: a proxy variable on the runner must not carry a request
    // for the local ComfyUI anywhere else.
    reqwest::Client::builder()
        .no_proxy()
        .timeout(REQUEST_TIMEOUT)
        .build()
        .expect("failed to build the HTTP client")
}

/// The URL of `path_and_query` on the ComfyUI serving on `port`, joined onto the
/// harness's shared loopback URL.
fn url(port: u16, path_and_query: &str) -> String {
    e2e_cucumber::http_server::loopback_url(port)
        .join(path_and_query)
        .unwrap_or_else(|e| panic!("`{path_and_query}` is not a valid API path: {e}"))
        .to_string()
}

const fn started_port(world: &E2eWorld) -> u16 {
    world
        .comfyui_gpu_port
        .expect("no step started ComfyUI, so there is no address to ask")
}

/// What `method` `target` answered, as the JSON object ComfyUI serves, or why
/// it did not: a connection that failed, a status that was not a success, or a
/// body that was not a JSON object. An empty success is an empty object.
async fn http_json(
    method: reqwest::Method,
    target: &str,
    body: Option<&Value>,
) -> Result<Value, String> {
    let mut request = client().request(method.clone(), target);
    if let Some(body) = body {
        request = request.json(body);
    }
    let response = request
        .send()
        .await
        .map_err(|error| format!("{method} {target} failed: {error}"))?;
    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|error| format!("{method} {target} body could not be read: {error}"))?;
    if !status.is_success() {
        return Err(format!("{method} {target} returned HTTP {status}: {text}"));
    }
    if text.trim().is_empty() {
        return Ok(json!({}));
    }
    match serde_json::from_str::<Value>(&text) {
        Ok(value) if value.is_object() => Ok(value),
        Ok(_) => Err(format!(
            "{method} {target} returned non-object JSON: {text}"
        )),
        Err(error) => Err(format!(
            "{method} {target} returned invalid JSON ({error}): {text}"
        )),
    }
}

/// Repeat `attempt` every [`POLL`] until it returns `Some`, counting only the
/// time this step was polled (see `polled_deadline`). `what` names the wait in
/// the failure, with the last thing `attempt` reported it was missing.
///
/// A wait of minutes prints a line after every eight seconds of silence, so the
/// nightly log shows it is waiting and for what.
async fn poll_until<T, Fut>(timeout: Duration, what: &str, mut attempt: impl FnMut() -> Fut) -> T
where
    Fut: std::future::Future<Output = Result<T, String>>,
{
    let _heartbeat = StepProgress::start(&format!("comfyui-24: waiting for {what}"));
    let mut deadline = PolledDeadline::start(RetryTiming {
        timeout,
        resend_interval: POLL,
        poll_interval: POLL,
    });
    loop {
        let last = match attempt().await {
            Ok(done) => return done,
            Err(last) => last,
        };
        if let Some(expiry) = deadline.expired() {
            panic!("gave up after {expiry} waiting for {what}; last: {last}");
        }
        let budget = deadline.budget(POLL);
        deadline.run(tokio::time::sleep(budget)).await;
    }
}

#[then("the install output reports a ready AMD GPU and names rocm comfyui start as the next step")]
async fn install_output_reports_the_gpu(world: &mut E2eWorld) {
    let output = world.cli_output.clone().unwrap_or_default();
    if let Err(why) = comfyui_gpu::check_install_output(&output) {
        panic!("{why}");
    }
}

/// The ComfyUI folder as `rocm comfyui status` names it, which is where the
/// checkpoint goes.
fn comfyui_folder(world: &E2eWorld) -> PathBuf {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["comfyui", "status"]);
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(&["comfyui", "status"], rc, &stdout, &stderr)
    );
    comfyui_gpu::folder_from_status(&stdout).unwrap_or_else(|| {
        panic!("could not find the ComfyUI folder from `rocm comfyui status`:\n{stdout}")
    })
}

#[when("the checkpoint for the picture workflow is placed in ComfyUI's models folder")]
async fn place_the_checkpoint(world: &mut E2eWorld) {
    let mut folder = comfyui_folder(world);
    for part in CHECKPOINT_SUBFOLDER {
        folder.push(part);
    }
    let path = folder.join(CHECKPOINT_NAME);
    if path.is_file() {
        let size = std::fs::metadata(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
            .len();
        if let Err(why) = comfyui_gpu::check_checkpoint_size(
            "existing checkpoint",
            &path,
            size,
            CHECKPOINT_SIZE_BYTES,
        ) {
            panic!("{why}");
        }
        return;
    }
    std::fs::create_dir_all(&folder)
        .unwrap_or_else(|e| panic!("cannot create {}: {e}", folder.display()));
    download_checkpoint(&path).await;
}

/// Download the checkpoint to `path` with the shared downloader, which writes a
/// partial file and publishes it only once the length is the expected one, so a
/// failed or short download is never mistaken for the checkpoint. The bounds are
/// [`CHECKPOINT_DOWNLOAD`]: the timeout of one attempt covers a server that
/// accepts the connection and never answers, which no connect timeout does.
///
/// The downloader blocks, so it runs on a blocking thread and does not hold the
/// one thread every concurrent scenario is polled on. It reports through a
/// `StepProgress`, which writes a progress line every few seconds while bytes
/// arrive and a heartbeat line after every eight seconds of silence, because the
/// file is about two gigabytes and an attempt that gets no answer would
/// otherwise leave the log silent for ten minutes. `rocm-core` is used here, in
/// the test target, where `cargo xtask check-crate-edges` allows it as a
/// dev-dependency; the library module `comfyui_gpu` holds the bounds as plain
/// data for that reason.
async fn download_checkpoint(path: &Path) {
    let bounds = CHECKPOINT_DOWNLOAD;
    let destination = path.to_owned();
    eprintln!(
        "comfyui-24: downloading the checkpoint ({} MiB expected)",
        bounds.expected_len / (1024 * 1024)
    );
    tokio::task::spawn_blocking(move || {
        let request = rocm_core::DownloadRequest {
            max_bytes: Some(bounds.max_bytes),
            expected_len: Some(bounds.expected_len),
            ..rocm_core::DownloadRequest::new(bounds.url, &destination, bounds.timeout)
        };
        let progress = StepProgress::start("comfyui-24: checkpoint download");
        rocm_core::download_file_streaming_with_progress(
            &request,
            &mut progress.download_callback(Some(CHECKPOINT_NAME)),
        )
    })
    .await
    .unwrap_or_else(|e| panic!("the checkpoint download thread failed: {e}"))
    .unwrap_or_else(|e| panic!("checkpoint download from {} failed: {e:#}", bounds.url));
}

/// The pid `rocm comfyui start` saved for the ComfyUI it started.
fn saved_pid(world: &E2eWorld) -> Option<u32> {
    let text = std::fs::read_to_string(running_state_path(world)).ok()?;
    let state: Value = serde_json::from_str(&text).ok()?;
    u32::try_from(state.get("pid")?.as_u64()?).ok()
}

#[when("the user starts ComfyUI on a free local port without opening a browser")]
async fn start_comfyui(world: &mut E2eWorld) {
    // Only a candidate, as the helper says: ComfyUI binds the port a moment later,
    // and a collision in between makes `start` fail and say so.
    let port = rocm_core::net::free_loopback_port().expect("a free loopback port");
    let args = comfyui_gpu::start_args(HOST, port);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    // `start` waits up to three minutes for ComfyUI to answer, with nothing to
    // print until it does.
    let heartbeat = StepProgress::start("comfyui-24: rocm comfyui start");
    let env = world.isolate_env();
    let scenario = world.current_scenario.clone();
    let owned_args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let (stdout, stderr, rc) = tokio::task::spawn_blocking(move || {
        let args: Vec<&str> = owned_args.iter().map(String::as_str).collect();
        crate::run_rocm_bounded_in(&env, scenario.as_deref(), &args, &[], START_DEADLINE)
    })
    .await
    .unwrap_or_else(|e| panic!("the thread running `rocm comfyui start` failed: {e}"));
    drop(heartbeat);
    // Recorded before anything is asserted, so a failing step below still has
    // teardown end the process `start` left running.
    world.comfyui_gpu_port = Some(port);
    let pid = saved_pid(world);
    if let Some(pid) = pid {
        world.recorded_descendant = Some(rocm_core::ProcessIdentity::capture(pid));
    }
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(&args, rc, &stdout, &stderr)
    );
    assert!(
        pid.is_some(),
        "`rocm comfyui start` succeeded but saved no record of the ComfyUI it started at {}",
        running_state_path(world).display()
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the start output reports a ready AMD GPU, the address asked for and no browser opened")]
async fn start_output_reports_the_gpu(world: &mut E2eWorld) {
    let output = world.cli_output.clone().unwrap_or_default();
    if let Err(why) = comfyui_gpu::check_start_output(&output, HOST, started_port(world)) {
        panic!("{why}");
    }
}

#[then("ComfyUI's HTTP endpoint answers and reports an AMD GPU rather than only a CPU")]
async fn endpoint_reports_the_gpu(world: &mut E2eWorld) {
    let target = url(started_port(world), "/system_stats");
    let stats = poll_until(
        COMFYUI_WAIT,
        "ComfyUI's /system_stats to answer",
        || async {
            let stats = http_json(reqwest::Method::GET, &target, None).await?;
            if comfyui_gpu::endpoint_ready(&stats) {
                Ok(stats)
            } else {
                Err("GET /system_stats returned unexpected JSON".to_owned())
            }
        },
    )
    .await;
    if let Err(why) = comfyui_gpu::device_verdict(&stats) {
        panic!("{why}");
    }
}

#[then("ComfyUI status says it is running at that address")]
async fn status_says_running(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["comfyui", "status"]);
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(&["comfyui", "status"], rc, &stdout, &stderr)
    );
    if let Err(why) = comfyui_gpu::check_status_output(&stdout, HOST, started_port(world)) {
        panic!("{why}");
    }
}

#[then("ComfyUI's logs show a saved app log")]
async fn logs_show_a_saved_log(world: &mut E2eWorld) {
    let args = ["comfyui", "logs", "--lines", "80"];
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(&args, rc, &stdout, &stderr)
    );
    if let Err(why) = comfyui_gpu::check_logs_output(&stdout) {
        panic!("{why}");
    }
}

#[then("ComfyUI lists the checkpoint the picture workflow loads")]
async fn comfyui_lists_the_checkpoint(world: &mut E2eWorld) {
    let target = url(started_port(world), "/object_info/CheckpointLoaderSimple");
    let info = http_json(reqwest::Method::GET, &target, None)
        .await
        .unwrap_or_else(|why| panic!("{why}"));
    let choices = comfyui_gpu::checkpoint_choices(&info);
    assert!(
        choices.iter().any(|name| name == CHECKPOINT_NAME),
        "ComfyUI does not list checkpoint `{CHECKPOINT_NAME}`. If it was just downloaded, \
         restart ComfyUI and run this test again.\nAvailable checkpoints: {choices:?}"
    );
}

#[when("the user has ComfyUI draw the picture through its HTTP API")]
async fn draw_the_picture(world: &mut E2eWorld) {
    let port = started_port(world);
    let nodes = CatWorkflow::standard(CHECKPOINT_NAME)
        .nodes()
        .unwrap_or_else(|why| panic!("{why}"));
    let queued = http_json(
        reqwest::Method::POST,
        &url(port, "/prompt"),
        Some(&json!({"prompt": nodes, "client_id": "rocm-cli-e2e"})),
    )
    .await
    .unwrap_or_else(|why| panic!("{why}"));
    let prompt_id = comfyui_gpu::queued_prompt_id(&queued).unwrap_or_else(|why| panic!("{why}"));

    let history_url = url(port, &format!("/history/{prompt_id}"));
    let entry = poll_until(
        COMFYUI_WAIT,
        &format!("ComfyUI prompt {prompt_id} to finish"),
        || async {
            let history = http_json(reqwest::Method::GET, &history_url, None).await?;
            let entry = comfyui_gpu::history_entry(&history, &prompt_id);
            match comfyui_gpu::prompt_progress(entry) {
                PromptProgress::Finished => Ok(entry.cloned().unwrap_or_default()),
                PromptProgress::Failed => panic!(
                    "ComfyUI prompt {prompt_id} failed:\n{}",
                    serde_json::to_string_pretty(&entry).unwrap_or_default()
                ),
                PromptProgress::Pending => Err("no outputs in the history yet".to_owned()),
            }
        },
    )
    .await;
    let image = comfyui_gpu::saved_image(&entry).unwrap_or_else(|| {
        panic!(
            "ComfyUI finished prompt {prompt_id}, but reported no saved image (type `output`):\n{}",
            serde_json::to_string_pretty(&entry).unwrap_or_default()
        )
    });

    let response = client()
        .get(url(
            port,
            &format!("/view?{}", comfyui_gpu::view_query(&image)),
        ))
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .unwrap_or_else(|e| panic!("GET /view for {} failed: {e}", image.filename));
    let bytes = response
        .bytes()
        .await
        .unwrap_or_else(|e| panic!("the picture {} could not be read: {e}", image.filename));
    // The name ComfyUI gave, without any folder it may have put in front.
    let name = Path::new(&image.filename)
        .file_name()
        .unwrap_or_else(|| panic!("ComfyUI named its picture {:?}", image.filename));
    let folder = crate::results_path().join("comfyui");
    std::fs::create_dir_all(&folder)
        .unwrap_or_else(|e| panic!("cannot create {}: {e}", folder.display()));
    let saved = folder.join(name);
    std::fs::write(&saved, &bytes)
        .unwrap_or_else(|e| panic!("cannot write {}: {e}", saved.display()));
    eprintln!("comfyui-24: the picture is saved as {}", saved.display());
    world.comfyui_generated_image = Some(saved);
}

#[then("ComfyUI returned a picture")]
async fn the_picture_is_an_image(world: &mut E2eWorld) {
    let path = world
        .comfyui_generated_image
        .clone()
        .expect("no step had ComfyUI draw a picture");
    let bytes =
        std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    assert!(
        comfyui_gpu::looks_like_image(&bytes),
        "downloaded output does not look like an image: {} ({} bytes)",
        path.display(),
        bytes.len()
    );
}

#[then("ComfyUI no longer answers and rocm-cli reports it stopped")]
async fn comfyui_is_stopped(world: &mut E2eWorld) {
    let stop_output = world.cli_output.clone().unwrap_or_default();
    assert!(
        stop_output.contains("status: stopped"),
        "`rocm comfyui stop` did not report ComfyUI stopped:\n{stop_output}"
    );
    assert!(
        !running_state_path(world).exists(),
        "`rocm comfyui stop` left its record of the ComfyUI it stopped at {}",
        running_state_path(world).display()
    );
    let target = url(started_port(world), "/system_stats");
    // Only a refused connection shows nothing is listening: an HTTP error
    // status, or a timeout, is still something holding the port.
    poll_until(STOP_WAIT, "ComfyUI to stop answering", || async {
        match client().get(&target).send().await {
            Err(error) if error.is_connect() => Ok(()),
            Err(error) => Err(format!(
                "GET {target} failed, but not by a refused connection: {error}"
            )),
            Ok(response) => Err(format!(
                "GET {target} still answers HTTP {}",
                response.status()
            )),
        }
    })
    .await;
}
