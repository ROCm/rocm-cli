// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What the nightly ComfyUI scenario (`comfyui-24` in `comfyui.feature`) judges,
//! as plain functions over text and JSON so each rule has a test that runs
//! without a GPU.
//!
//! The scenario installs ComfyUI into a managed ROCm runtime, starts it with
//! `rocm comfyui start`, asks its own HTTP API which device it runs on, and
//! has it draw one picture. The steps do the running and waiting; this module
//! holds the verdicts: whether the install, start, status and log text say the
//! AMD GPU is ready and never speak of a CPU fallback, whether the devices
//! ComfyUI reports include an AMD GPU rather than only a CPU, and how a
//! workflow's progress and output images are read from ComfyUI's JSON.
//!
//! Every verdict returns the reason as text for the step to panic with. None
//! reads the environment, so a failure shows what was judged.
//!
//! Also here: the text-to-image workflow the scenario submits, the bounds of the
//! checkpoint download (`CHECKPOINT_DOWNLOAD`, handed to the shared downloader by the
//! steps because `rocm-core` is only a dev-dependency of this crate), `run_logs_in`
//! (the `start-*.log` files a `start` saved, which `comfyui-25` expects to be none
//! after a GPU check that never finishes) and `check_examine_result`, which requires
//! one of the product's two `rocm examine` result lines.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};

/// Checkpoint the picture workflow loads: a small Stable Diffusion 1.5 model.
pub const CHECKPOINT_NAME: &str = "sd-v1-5-tiny.safetensors";
/// Where the checkpoint is downloaded from when it is not in the models folder.
pub const CHECKPOINT_URL: &str = "https://huggingface.co/ehristoforu/stable-diffusion-v1-5-tiny/resolve/main/sd-v1-5-tiny.safetensors";
/// Size the downloaded checkpoint must have, in bytes.
pub const CHECKPOINT_SIZE_BYTES: u64 = 2_132_625_894;
/// Subfolder of ComfyUI's folder the checkpoint belongs in.
pub const CHECKPOINT_SUBFOLDER: [&str; 2] = ["models", "checkpoints"];

/// What bounds the checkpoint download, as plain data for the shared downloader.
///
/// The step hands it to `rocm_core::download_file_streaming_with_progress`. The
/// e2e library cannot call that function itself: `rocm-core` is a dev-dependency
/// of this crate, which `cargo xtask check-crate-edges` allows because the
/// steps and the unit tests use it, while a normal dependency would be a new
/// edge to review.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointDownload {
    pub url: &'static str,
    /// The most one attempt may take, from connecting to the last byte. It also
    /// ends a server that accepts the connection and never sends headers. An
    /// attempt that times out is retried and resumes from the bytes already
    /// written, and the downloader makes three attempts, so a server that never
    /// answers holds the step for up to three times this.
    pub timeout: Duration,
    /// The exact size of the file. The downloader refuses any other length
    /// before it publishes the file.
    pub expected_len: u64,
    /// Refuse a body larger than this, so an unexpected response cannot fill the
    /// disk.
    pub max_bytes: u64,
}

/// The bounds of the checkpoint download.
pub const CHECKPOINT_DOWNLOAD: CheckpointDownload = CheckpointDownload {
    url: CHECKPOINT_URL,
    timeout: Duration::from_mins(10),
    expected_len: CHECKPOINT_SIZE_BYTES,
    max_bytes: CHECKPOINT_SIZE_BYTES,
};

/// Words that mean a command's output describes running without the GPU. The
/// product's GPU-required policy never prints them; any output that does is a
/// failure.
const FORBIDDEN_CPU_WORDING: [&str; 5] = [
    "CPU fallback",
    "cpu fallback",
    "falling back to CPU",
    "Running on CPU",
    "cpu_only",
];

/// The first word of [`FORBIDDEN_CPU_WORDING`] that `output` contains.
#[must_use]
pub fn forbidden_cpu_wording(output: &str) -> Option<&'static str> {
    FORBIDDEN_CPU_WORDING
        .iter()
        .copied()
        .find(|needle| output.contains(needle))
}

/// The lines of `output`, each with its indentation and trailing space removed.
/// The verdicts below compare whole lines, so a value that merely starts with
/// the one asked for (port `18188` against `1818`) is not taken for it.
fn lines(output: &str) -> impl Iterator<Item = &str> {
    output.lines().map(str::trim)
}

fn has_line(output: &str, wanted: &str) -> bool {
    lines(output).any(|line| line == wanted)
}

fn require_line(output: &str, wanted: &str, label: &str) -> Result<(), String> {
    if has_line(output, wanted) {
        Ok(())
    } else {
        Err(format!("{label} had no line `{wanted}`:\n{output}"))
    }
}

fn reject_cpu_fallback(output: &str, label: &str) -> Result<(), String> {
    match forbidden_cpu_wording(output) {
        Some(needle) => Err(format!("{label} contained forbidden `{needle}`:\n{output}")),
        None => Ok(()),
    }
}

/// The lines of `output` that start with one of `prefixes`.
fn lines_starting<'a>(output: &'a str, prefixes: &[&str]) -> Vec<&'a str> {
    lines(output)
        .filter(|line| prefixes.iter().any(|prefix| line.starts_with(prefix)))
        .collect()
}

/// The device count of one line that says the AMD GPU is ready:
/// `AMD GPU: ready (1 device)` in the install output, `AMD GPU check: ready
/// (2 devices)` in the start output. The count is digits and the unit is
/// `device` or `devices`; anything else on the line is not a ready line.
fn ready_gpu_line_devices(line: &str) -> Option<u32> {
    let rest = ["AMD GPU check: ready", "AMD GPU: ready"]
        .iter()
        .find_map(|prefix| line.strip_prefix(prefix))?;
    let counted = rest.trim_start().strip_prefix('(')?.strip_suffix(')')?;
    let (count, unit) = counted.split_once(' ')?;
    if !matches!(unit, "device" | "devices") || !count.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    count.parse().ok()
}

/// Passes if and only if there is an `AMD GPU` line and every one says the GPU
/// is ready with at least one device, so a ready line beside a failed one does
/// not pass.
fn require_ready_gpu(output: &str, label: &str) -> Result<(), String> {
    let gpu_lines = lines_starting(output, &["AMD GPU"]);
    if gpu_lines.is_empty() {
        return Err(format!(
            "{label} had no ready AMD GPU line with a device count:\n{output}"
        ));
    }
    for line in gpu_lines {
        match ready_gpu_line_devices(line) {
            Some(0) => {
                return Err(format!(
                    "{label} says the AMD GPU is ready with no device:\n{output}"
                ));
            }
            Some(_) => {}
            None => {
                return Err(format!(
                    "{label} has an AMD GPU line that is not a ready line with a device count, `{line}`:\n{output}"
                ));
            }
        }
    }
    Ok(())
}

/// Passes if and only if there is a `status:` line and every one is one of
/// `allowed`, so a running line beside a stopped one does not pass.
fn require_status_lines(output: &str, allowed: &[&str], label: &str) -> Result<(), String> {
    let status_lines = lines_starting(output, &["status:"]);
    if status_lines.is_empty() {
        return Err(format!("{label} had no status line:\n{output}"));
    }
    match status_lines.iter().find(|line| !allowed.contains(line)) {
        Some(other) => Err(format!(
            "{label} has the status line `{other}`; only `{}` is accepted:\n{output}",
            allowed.join("`, `")
        )),
        None => Ok(()),
    }
}

/// Passes if and only if there is a `url:` line and every one is exactly the
/// address asked for, so a second address beside it does not pass.
fn require_address_lines(output: &str, address: &str, label: &str) -> Result<(), String> {
    let url_lines = lines_starting(output, &["url:", "URL:"]);
    if url_lines.is_empty() {
        return Err(format!("{label} had no URL line:\n{output}"));
    }
    let (lower, upper) = (format!("url: {address}"), format!("URL: {address}"));
    match url_lines
        .iter()
        .find(|line| **line != lower && **line != upper)
    {
        Some(other) => Err(format!(
            "{label} has the URL line `{other}`, not `URL: {address}`:\n{output}"
        )),
        None => Ok(()),
    }
}

/// `rocm comfyui install` ended on a ready AMD GPU with at least one device,
/// and named the start command.
///
/// Passes if and only if every `AMD GPU` line is a ready line with a device
/// count of at least one (and there is one), a line is exactly `next step:
/// rocm comfyui start`, and the output holds no forbidden wording. The install
/// prints its GPU line as `AMD GPU: ready (1 device)`; the start text uses `AMD
/// GPU check: ready (1 device)`, and either is accepted.
///
/// # Errors
/// What the output lacked, or the forbidden wording it held.
pub fn check_install_output(output: &str) -> Result<(), String> {
    require_ready_gpu(output, "install output")?;
    require_line(output, "next step: rocm comfyui start", "install output")?;
    reject_cpu_fallback(output, "install output")
}

/// `rocm comfyui start` reported ComfyUI running (or still loading) with a
/// ready AMD GPU, at the address it was given, with no browser opened.
///
/// Passes if and only if every `status:` line says running or starting (and
/// there is one), every `AMD GPU` line is a ready line with a device, every
/// `URL:` line is the address asked for (and there is one), a line starts
/// `browser: not opened`, and the output holds no forbidden wording.
///
/// # Errors
/// What the output lacked, or the forbidden wording it held.
pub fn check_start_output(output: &str, host: &str, port: u16) -> Result<(), String> {
    require_status_lines(
        output,
        &["status: running", "status: starting"],
        "start output",
    )?;
    require_ready_gpu(output, "start output")?;
    require_address_lines(output, &format!("http://{host}:{port}"), "start output")?;
    if !lines(output).any(|line| line.starts_with("browser: not opened")) {
        return Err(format!(
            "start output had no line `browser: not opened`:\n{output}"
        ));
    }
    reject_cpu_fallback(output, "start output")
}

/// `rocm comfyui status` reported ComfyUI running at the address it was
/// started on, and not stopped.
///
/// Passes if and only if every `status:` line says running (and there is one),
/// every `url:` line is the address asked for (and there is one), no text says
/// stopped, and the output holds no forbidden wording.
///
/// # Errors
/// What the output lacked, or the forbidden wording it held.
pub fn check_status_output(output: &str, host: &str, port: u16) -> Result<(), String> {
    if output.contains("status: stopped") {
        return Err(format!("ComfyUI status reports stopped:\n{output}"));
    }
    require_status_lines(output, &["status: running"], "status output")?;
    require_address_lines(output, &format!("http://{host}:{port}"), "status output")?;
    reject_cpu_fallback(output, "status output")
}

/// `rocm comfyui logs` showed the log of the run it started.
///
/// Passes if and only if a line is `ComfyUI logs`, a line is `Run log`, and the
/// output holds no forbidden wording. A run log with nothing in it passes: a
/// Python process writing to a file may not have flushed its first lines, so
/// an empty log does not show the run went wrong.
///
/// The script accepted the install's log too. The scenario has started
/// ComfyUI by then, and `start` creates its run log before it launches, so
/// output with no `Run log` heading shows the run was not logged.
///
/// # Errors
/// What the output lacked, or the forbidden wording it held.
pub fn check_logs_output(output: &str) -> Result<(), String> {
    require_line(output, "ComfyUI logs", "logs output")?;
    if !has_line(output, "Run log") {
        return Err(format!(
            "ComfyUI logs had no `Run log` for the run that was started:\n{output}"
        ));
    }
    reject_cpu_fallback(output, "logs output")
}

/// The arguments of the `rocm` command that starts ComfyUI on `host:port`
/// without opening a browser.
#[must_use]
pub fn start_args(host: &str, port: u16) -> Vec<String> {
    ["comfyui", "start", "--host", host, "--port"]
        .iter()
        .map(ToString::to_string)
        .chain([port.to_string(), "--no-open-browser".to_owned()])
        .collect()
}

/// The ComfyUI folder a `rocm comfyui status` text names on its `folder:` line.
#[must_use]
pub fn folder_from_status(output: &str) -> Option<PathBuf> {
    output.lines().find_map(|line| {
        let value = line.trim().strip_prefix("folder:")?.trim();
        (!value.is_empty()).then(|| PathBuf::from(value))
    })
}

/// Whether `/system_stats` answered with the document ComfyUI serves there,
/// as opposed to some other server on the port.
#[must_use]
pub fn endpoint_ready(stats: &Value) -> bool {
    stats.get("system").is_some() || stats.get("devices").is_some()
}

/// What one reported device is, from three independent questions.
#[derive(Debug, Clone, Copy)]
struct DeviceKind {
    /// Its name, type or device text says `cpu`.
    is_cpu: bool,
    /// A word of that text is `nvidia`.
    names_nvidia: bool,
    /// A word of that text names AMD (`amd`, `radeon`, `instinct`, `rocm`,
    /// `hip` or a `gfx` target such as `gfx1201`), or it is a `cuda` device and
    /// the system report says the torch build is ROCm.
    shows_amd: bool,
}

impl DeviceKind {
    /// The one thing the verdict looks for: a device that runs the work on an AMD
    /// GPU. A CPU does not, whatever its name says (`AMD EPYC` is a CPU); a device
    /// that names NVIDIA does not, whatever else the report says; and the device
    /// type alone shows nothing, because ROCm torch reports its AMD GPU as a
    /// `cuda` device and an NVIDIA GPU is one too.
    const fn is_amd_gpu(self) -> bool {
        !self.is_cpu && !self.names_nvidia && self.shows_amd
    }
}

fn classify(device: &Value, rocm_torch: bool) -> DeviceKind {
    let label = ["name", "type", "device"]
        .iter()
        .map(|key| text_of(device.get(*key), ""))
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let words = words(&label);
    DeviceKind {
        is_cpu: label.contains("cpu"),
        names_nvidia: words.contains(&"nvidia"),
        shows_amd: words.iter().any(|word| {
            AMD_WORDS.contains(word)
                || word
                    .strip_prefix("gfx")
                    .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        }) || (rocm_torch && words.contains(&"cuda")),
    }
}

/// ComfyUI runs on an AMD GPU.
///
/// The report passes if and only if at least one device is not a CPU, shows AMD
/// evidence, and does not name NVIDIA. Evidence is a word of the device's name,
/// type or device text that names AMD or its ROCm stack, or a `cuda`-type device
/// when the system report's torch version says ROCm. See [`DeviceKind`] for what
/// each question means. A report that fails says why: devices that are all CPUs
/// (the CPU fallback), an NVIDIA GPU and no AMD one (the wrong torch build), or
/// no AMD evidence at all.
///
/// # Errors
/// The devices ComfyUI reported, and which rule they broke.
pub fn device_verdict(stats: &Value) -> Result<(), String> {
    let Some(devices) = stats
        .get("devices")
        .and_then(Value::as_array)
        .filter(|devices| !devices.is_empty())
    else {
        return Err(format!(
            "ComfyUI did not report any devices:\n{}",
            pretty(stats)
        ));
    };
    let rocm_torch = stats
        .pointer("/system/pytorch_version")
        .and_then(Value::as_str)
        .is_some_and(|version| {
            words(&version.to_lowercase())
                .iter()
                .any(|word| word.starts_with("rocm") || word.starts_with("hip"))
        });
    let kinds: Vec<DeviceKind> = devices
        .iter()
        .filter(|device| device.is_object())
        .map(|device| classify(device, rocm_torch))
        .collect();
    if kinds.iter().any(|kind| kind.is_amd_gpu()) {
        return Ok(());
    }
    let reported = pretty(&Value::Array(devices.clone()));
    let all_cpu = kinds.len() == devices.len() && kinds.iter().all(|kind| kind.is_cpu);
    let why = if all_cpu {
        "ComfyUI reported only CPU devices; CPU fallback is not allowed"
    } else if kinds.iter().any(|kind| kind.names_nvidia && !kind.is_cpu) {
        "ComfyUI reported an NVIDIA GPU and no AMD/ROCm one, so it runs on the wrong torch build"
    } else {
        "ComfyUI did not report an AMD/ROCm GPU device; CPU fallback is not allowed"
    };
    Err(format!("{why}:\n{reported}"))
}

/// Words in a device report that name AMD hardware or its ROCm stack.
const AMD_WORDS: [&str; 5] = ["amd", "radeon", "instinct", "rocm", "hip"];

/// The alphanumeric words of `text`, so `chipset` is not read as `hip`.
fn words(text: &str) -> Vec<&str> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect()
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

/// A JSON value as the text a user sees: a string as it is, a missing value as
/// `default`, anything else as its JSON.
fn text_of(value: Option<&Value>, default: &str) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => default.to_owned(),
    }
}

/// A downloaded or existing checkpoint is exactly the size the model has.
///
/// Passes if and only if the expected size is known (not zero) and equals the
/// actual one, so an empty file is not taken for an empty model.
///
/// # Errors
/// The path and both sizes.
pub fn check_checkpoint_size(
    label: &str,
    path: &Path,
    actual: u64,
    expected: u64,
) -> Result<(), String> {
    if expected == 0 {
        return Err(format!(
            "{label} has no expected size to judge {} by",
            path.display()
        ));
    }
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "{label} size mismatch for {}: expected {expected} bytes, got {actual} bytes",
            path.display()
        ))
    }
}

/// The parameters of the text-to-image workflow the scenario submits.
#[derive(Debug, Clone, PartialEq)]
pub struct CatWorkflow<'a> {
    pub checkpoint_name: &'a str,
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f64,
    pub sampler: &'a str,
    pub scheduler: &'a str,
}

impl<'a> CatWorkflow<'a> {
    /// The workflow the scenario submits: one cat, 512 by 512, 18 steps.
    #[must_use]
    pub const fn standard(checkpoint_name: &'a str) -> Self {
        Self {
            checkpoint_name,
            prompt: "a cute orange tabby cat sitting on a sunny windowsill",
            negative_prompt: "blurry, distorted, low quality, extra limbs, text, watermark",
            seed: 20_260_605,
            width: 512,
            height: 512,
            steps: 18,
            cfg: 7.0,
            sampler: "euler",
            scheduler: "normal",
        }
    }

    /// The node graph ComfyUI's `/prompt` takes: load the checkpoint, encode
    /// both prompts, sample, decode and save.
    ///
    /// # Errors
    /// A width or height that is not a multiple of 8, which ComfyUI's latent
    /// image cannot take.
    pub fn nodes(&self) -> Result<Value, String> {
        if !self.width.is_multiple_of(8) || !self.height.is_multiple_of(8) {
            return Err("ComfyUI latent image width and height must be divisible by 8".to_owned());
        }
        Ok(json!({
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": self.seed,
                    "steps": self.steps,
                    "cfg": self.cfg,
                    "sampler_name": self.sampler,
                    "scheduler": self.scheduler,
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": self.checkpoint_name},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": self.width, "height": self.height, "batch_size": 1},
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": self.prompt, "clip": ["4", 1]},
            },
            "7": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": self.negative_prompt, "clip": ["4", 1]},
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "rocm_cli_cat", "images": ["8", 0]},
            },
        }))
    }
}

/// The checkpoint names `/object_info/CheckpointLoaderSimple` lists, in the
/// order ComfyUI gives them. A document of any other shape lists none.
#[must_use]
pub fn checkpoint_choices(info: &Value) -> Vec<String> {
    info.pointer("/CheckpointLoaderSimple/input/required/ckpt_name/0")
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .map(|name| text_of(Some(name), ""))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

/// The prompt id a `/prompt` answer carries, or why the workflow was not
/// queued: ComfyUI lists a node it rejected under `node_errors`.
///
/// # Errors
/// The answer, when it names node errors or no prompt id.
pub fn queued_prompt_id(response: &Value) -> Result<String, String> {
    let has_node_errors = match response.get("node_errors") {
        Some(Value::Object(errors)) => !errors.is_empty(),
        Some(Value::Array(errors)) => !errors.is_empty(),
        Some(Value::Null) | None => false,
        Some(_) => true,
    };
    let has_error = response.get("error").is_some_and(|error| !error.is_null());
    if has_node_errors || has_error {
        return Err(format!(
            "ComfyUI rejected the workflow:\n{}",
            pretty(response)
        ));
    }
    match response.get("prompt_id").and_then(Value::as_str) {
        Some(id) if !id.is_empty() => Ok(id.to_owned()),
        _ => Err(format!(
            "ComfyUI /prompt did not return a prompt_id:\n{response}"
        )),
    }
}

/// Where a queued workflow stands in ComfyUI's history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptProgress {
    /// No entry yet, or one with no outputs and no failure.
    Pending,
    /// The entry holds outputs and no failure.
    Finished,
    /// The entry says the run failed, with or without outputs.
    Failed,
}

/// The history entry of `prompt_id`, or `None` while ComfyUI has none.
#[must_use]
pub fn history_entry<'a>(history: &'a Value, prompt_id: &str) -> Option<&'a Value> {
    history.get(prompt_id).filter(|entry| entry.is_object())
}

/// Where the workflow stands, from its history entry (or none).
///
/// Finished if and only if no status says it failed, outputs are listed, and
/// the status does not say the run is incomplete.
#[must_use]
pub fn prompt_progress(entry: Option<&Value>) -> PromptProgress {
    let Some(entry) = entry else {
        return PromptProgress::Pending;
    };
    let failed = entry.get("status").is_some_and(prompt_failed);
    let has_outputs = entry
        .get("outputs")
        .and_then(Value::as_object)
        .is_some_and(|outputs| !outputs.is_empty());
    // A run that says it is not complete is still running, whatever outputs
    // it already lists. No `completed` field (an older ComfyUI) is not that.
    let incomplete = entry.pointer("/status/completed") == Some(&Value::Bool(false));
    match (failed, has_outputs && !incomplete) {
        (true, _) => PromptProgress::Failed,
        (false, true) => PromptProgress::Finished,
        (false, false) => PromptProgress::Pending,
    }
}

/// A `status` object that says the run ended in error: `status_str` of `error`
/// or `failed`, or an incomplete run whose `status_str` mentions an error.
fn prompt_failed(status: &Value) -> bool {
    if !status.is_object() {
        return false;
    }
    let text = text_of(status.get("status_str"), "").to_lowercase();
    let incomplete = status.get("completed") == Some(&Value::Bool(false));
    text == "error" || text == "failed" || (incomplete && text.contains("error"))
}

/// One image a finished workflow saved, as ComfyUI's `/view` addresses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputImage {
    pub filename: String,
    pub subfolder: String,
    pub kind: String,
}

/// Every image the history entry's outputs list, in output order. An entry
/// without a file name is skipped.
#[must_use]
pub fn output_images(entry: &Value) -> Vec<OutputImage> {
    let Some(outputs) = entry.get("outputs").and_then(Value::as_object) else {
        return Vec::new();
    };
    outputs
        .values()
        .filter_map(|output| output.get("images").and_then(Value::as_array))
        .flatten()
        .filter_map(|image| {
            let filename = image.get("filename").and_then(Value::as_str)?;
            (!filename.is_empty()).then(|| OutputImage {
                filename: filename.to_owned(),
                subfolder: text_of(image.get("subfolder"), ""),
                kind: text_of(image.get("type"), "output"),
            })
        })
        .collect()
}

/// The first image the workflow's `SaveImage` node saved: one of type
/// `output`, which is what a saved image is. A `temp` image is a preview, and
/// a workflow that only previewed did not save the picture.
#[must_use]
pub fn saved_image(entry: &Value) -> Option<OutputImage> {
    output_images(entry)
        .into_iter()
        .find(|image| image.kind == "output")
}

/// The query string of the `/view` request that returns `image`.
#[must_use]
pub fn view_query(image: &OutputImage) -> String {
    url::form_urlencoded::Serializer::new(String::new())
        .append_pair("filename", &image.filename)
        .append_pair("subfolder", &image.subfolder)
        .append_pair("type", &image.kind)
        .finish()
}

/// Whether `bytes` start with the whole signature of a PNG (eight bytes) or of
/// a JPEG (three).
#[must_use]
pub fn looks_like_image(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(b"\xff\xd8\xff")
}

/// Names of the run logs (`start-*.log`) that `rocm comfyui start` saved in `logs`.
///
/// `logs` is the folder the product writes them to: beside the install's
/// `source` folder, as `start_logs_folder_for_manifest` in `apps/rocm` says. A
/// folder that does not exist holds none. One that cannot be read is an error,
/// so an unreadable folder is never taken for an empty one.
///
/// # Errors
///
/// Returns the error from reading `logs` or one of its entries, other than the
/// folder not existing.
pub fn run_logs_in(logs: &Path) -> std::io::Result<Vec<String>> {
    let entries = match std::fs::read_dir(logs) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut names = Vec::new();
    for entry in entries {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.starts_with("start-")
            && Path::new(&name)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("log"))
        {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

/// The line `rocm examine` prints, on its default report, when it found an AMD GPU.
pub const EXAMINE_GPU_DETECTED: &str = "AMD GPU detected";
/// The line `rocm examine` prints, on its default report, when it did not.
pub const EXAMINE_GPU_NOT_DETECTED: &str = "AMD GPU not detected yet";

/// Whether `output` is a `rocm examine` report that says if an AMD GPU was found.
///
/// One of its lines is, once trimmed, one of the two result lines
/// `examine_summary_lines` in `apps/rocm` prints. A line that merely mentions a
/// GPU, as the text of other commands does, is not a result.
///
/// The two strings are the product's. Scenario `comfyui-25` runs the real
/// `rocm examine` through this check, so a change to either fails there.
///
/// # Errors
///
/// Returns what was expected and the output, when no line is a result.
pub fn check_examine_result(output: &str) -> Result<&'static str, String> {
    for line in output.lines().map(str::trim) {
        for result in [EXAMINE_GPU_DETECTED, EXAMINE_GPU_NOT_DETECTED] {
            if line == result {
                return Ok(result);
            }
        }
    }
    Err(format!(
        "no line says `{EXAMINE_GPU_DETECTED}` or `{EXAMINE_GPU_NOT_DETECTED}`:\n{output}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const INSTALL: &str = "ComfyUI\n  installed: yes\n  AMD GPU: ready (1 device)\n  \
                           next step: rocm comfyui start\n";
    const START: &str = "ComfyUI\n  status: starting\n  AMD GPU check: ready (1 device)\n  \
                         URL: http://127.0.0.1:18188\n  browser: not opened (--no-open-browser)\n";
    const STATUS: &str = "ComfyUI\n\nRunning\n  status: running\n  url: http://127.0.0.1:18188\n";

    #[test]
    fn an_install_that_says_the_gpu_is_ready_and_names_the_start_command_passes() {
        assert_eq!(check_install_output(INSTALL), Ok(()));
        let check_spelling = INSTALL.replace("AMD GPU: ready", "AMD GPU check: ready");
        assert_eq!(check_install_output(&check_spelling), Ok(()));
    }

    #[test]
    fn an_install_without_a_ready_gpu_or_the_next_step_is_refused() {
        let no_gpu = INSTALL.replace("AMD GPU: ready (1 device)", "AMD GPU: failed");
        assert!(
            check_install_output(&no_gpu)
                .unwrap_err()
                .contains("not a ready line")
        );
        let no_gpu_line = INSTALL.replace("AMD GPU: ready (1 device)", "");
        assert!(
            check_install_output(&no_gpu_line)
                .unwrap_err()
                .contains("no ready AMD GPU line")
        );
        let no_next_step = INSTALL.replace("next step: rocm comfyui start", "");
        assert!(
            check_install_output(&no_next_step)
                .unwrap_err()
                .contains("next step: rocm comfyui start")
        );
    }

    #[test]
    fn every_output_is_refused_for_cpu_fallback_wording() {
        for needle in FORBIDDEN_CPU_WORDING {
            let tainted = format!("{needle} enabled\n");
            assert_eq!(forbidden_cpu_wording(&tainted), Some(needle));
            for verdict in [
                check_install_output(&format!("{INSTALL}{tainted}")),
                check_start_output(&format!("{START}{tainted}"), "127.0.0.1", 18188),
                check_status_output(&format!("{STATUS}{tainted}"), "127.0.0.1", 18188),
                check_logs_output(&format!("ComfyUI logs\n\nRun log\n{tainted}")),
            ] {
                assert!(
                    verdict.unwrap_err().contains("forbidden"),
                    "`{needle}` was accepted"
                );
            }
        }
        assert_eq!(forbidden_cpu_wording(INSTALL), None);
    }

    #[test]
    fn a_start_in_either_state_at_the_asked_address_passes() {
        assert_eq!(check_start_output(START, "127.0.0.1", 18188), Ok(()));
        let running = START.replace("status: starting", "status: running");
        assert_eq!(check_start_output(&running, "127.0.0.1", 18188), Ok(()));
        let lowercase = START.replace("URL:", "url:");
        assert_eq!(check_start_output(&lowercase, "127.0.0.1", 18188), Ok(()));
    }

    #[test]
    fn a_start_that_differs_in_state_address_or_browser_is_refused() {
        let stopped = START.replace("status: starting", "status: stopped");
        assert!(check_start_output(&stopped, "127.0.0.1", 18188).is_err());
        assert!(
            check_start_output(START, "127.0.0.1", 18189).is_err(),
            "another port was accepted"
        );
        let opened = START.replace("not opened (--no-open-browser)", "opened");
        assert!(check_start_output(&opened, "127.0.0.1", 18188).is_err());
        let no_gpu = START.replace("AMD GPU check: ready (1 device)", "AMD GPU check: failed");
        assert!(check_start_output(&no_gpu, "127.0.0.1", 18188).is_err());
    }

    #[test]
    fn status_must_say_running_at_the_address_and_never_stopped() {
        assert_eq!(check_status_output(STATUS, "127.0.0.1", 18188), Ok(()));
        let stopped = STATUS.replace("status: running", "status: stopped");
        assert!(check_status_output(&stopped, "127.0.0.1", 18188).is_err());
        assert!(check_status_output(STATUS, "127.0.0.1", 18189).is_err());
        // Both words in one text: running is present, but so is stopped.
        let both = format!("{STATUS}  status: stopped\n");
        assert!(
            check_status_output(&both, "127.0.0.1", 18188)
                .unwrap_err()
                .contains("reports stopped")
        );
    }

    #[test]
    fn logs_need_the_heading_and_the_log_of_the_run() {
        assert_eq!(
            check_logs_output("ComfyUI logs\n\nRun log\n  latest output:\n    started\n"),
            Ok(())
        );
        // The install's log beside the run's is fine; alone it is not.
        assert_eq!(
            check_logs_output("ComfyUI logs\n\nRun log\n  x\n\nInstall log\n  y\n"),
            Ok(())
        );
        for output in [
            "ComfyUI logs\n\nInstall log\n  saved file: x\n",
            "ComfyUI logs\n\nNo ComfyUI logs yet.\n",
            // The words in a sentence are not the heading.
            "ComfyUI logs\n\nInstall log\n    no Run log was written\n",
        ] {
            let error = check_logs_output(output).unwrap_err();
            assert!(error.contains("`Run log`"), "{output}: {error}");
        }
        assert!(check_logs_output("Run log\n").is_err());
    }

    #[test]
    fn a_ready_gpu_with_no_device_is_not_ready() {
        let none = INSTALL.replace("(1 device)", "(0 devices)");
        assert!(
            check_install_output(&none)
                .unwrap_err()
                .contains("ready with no device")
        );
        let none = START.replace("(1 device)", "(0 devices)");
        assert!(
            check_start_output(&none, "127.0.0.1", 18188)
                .unwrap_err()
                .contains("ready with no device")
        );
        // Without the count there is nothing to read, whatever else is printed.
        for text in [
            "AMD GPU: ready",
            "AMD GPU: ready (many devices)",
            "AMD GPU: ready (2 gpus)",
        ] {
            let output = INSTALL.replace("AMD GPU: ready (1 device)", text);
            assert!(check_install_output(&output).is_err(), "{text}");
        }
        let several = INSTALL.replace("(1 device)", "(2 devices)");
        assert_eq!(check_install_output(&several), Ok(()));
    }

    #[test]
    fn an_address_that_only_starts_like_the_one_asked_for_is_not_it() {
        // Port 18188 starts with 1818.
        assert!(check_start_output(START, "127.0.0.1", 1818).is_err());
        assert!(check_status_output(STATUS, "127.0.0.1", 1818).is_err());
        // And the path of another URL on the same line is not the address.
        let longer = STATUS.replace("18188", "18188/other");
        assert!(check_status_output(&longer, "127.0.0.1", 18188).is_err());
    }

    #[test]
    fn a_line_must_be_the_line_not_part_of_another() {
        let embedded = INSTALL.replace(
            "next step: rocm comfyui start",
            "do not take the next step: rocm comfyui start",
        );
        assert!(check_install_output(&embedded).is_err());
        let embedded = STATUS.replace("status: running", "was status: running");
        assert!(check_status_output(&embedded, "127.0.0.1", 18188).is_err());
    }

    #[test]
    fn the_start_command_gets_the_host_port_and_no_browser() {
        assert_eq!(
            start_args("127.0.0.1", 18188),
            [
                "comfyui",
                "start",
                "--host",
                "127.0.0.1",
                "--port",
                "18188",
                "--no-open-browser"
            ]
        );
    }

    #[test]
    fn the_folder_is_read_from_its_own_line_only() {
        let status = "ComfyUI\n\n  installed: yes\n  folder: /tmp/ComfyUI\n  \
                      models path: /tmp/models\n";
        assert_eq!(
            folder_from_status(status),
            Some(PathBuf::from("/tmp/ComfyUI"))
        );
        assert_eq!(folder_from_status("  models path: /tmp/models\n"), None);
        assert_eq!(folder_from_status("  folder:   \n"), None);
    }

    #[test]
    fn the_endpoint_is_ready_when_it_serves_stats() {
        assert!(endpoint_ready(&json!({"system": {}})));
        assert!(endpoint_ready(&json!({"devices": []})));
        assert!(!endpoint_ready(&json!({"status": "ok"})));
    }

    #[test]
    fn an_amd_gpu_among_the_devices_passes_and_cpu_alone_does_not() {
        assert_eq!(
            device_verdict(
                &json!({"devices": [{"name": "AMD Radeon RX 9070 XT", "type": "cuda"}]})
            ),
            Ok(())
        );
        let only_cpu = device_verdict(&json!({"devices": [{"name": "CPU", "type": "cpu"}]}));
        assert!(only_cpu.unwrap_err().contains("CPU fallback"));
    }

    #[test]
    fn a_cpu_beside_a_gpu_is_fine_but_a_gpu_the_report_does_not_name_is_not() {
        assert_eq!(
            device_verdict(
                &json!({"devices": [{"name": "cpu", "type": "cpu"}, {"name": "gfx1201", "type": "hip"}]})
            ),
            Ok(())
        );
        // A device that is neither CPU nor recognisably AMD is not a GPU.
        let unknown = device_verdict(&json!({"devices": [{"name": "mystery", "type": "xpu"}]}));
        assert!(
            unknown
                .unwrap_err()
                .contains("did not report an AMD/ROCm GPU")
        );
        // Only the `device` key names the GPU here.
        assert_eq!(
            device_verdict(&json!({"devices": [{"name": "", "device": "cuda:0 AMD"}]})),
            Ok(())
        );
    }

    #[test]
    fn a_device_that_names_amd_but_is_a_cpu_is_not_a_gpu_report() {
        // A CPU whose name carries the vendor matches the GPU words, so only
        // the all-CPU rule refuses it.
        let verdict =
            device_verdict(&json!({"devices": [{"name": "AMD EPYC 9575F", "type": "cpu"}]}));
        assert!(verdict.unwrap_err().contains("only CPU devices"));
    }

    #[test]
    fn an_nvidia_gpu_is_not_an_amd_gpu_whatever_its_device_type() {
        // `cuda` is the device type of every GPU torch reports, AMD under ROCm
        // included, so it cannot tell the two apart.
        for report in [
            json!({"devices": [{"name": "NVIDIA RTX 4090", "type": "cuda"}]}),
            json!({"devices": [{"name": "cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync", "type": "cuda"}]}),
            // A ROCm version beside an NVIDIA device contradicts itself; the
            // device is what runs the model.
            json!({
                "system": {"pytorch_version": "2.9.0+rocm7.0.0"},
                "devices": [{"name": "cuda:0 NVIDIA GeForce RTX 4090 : native", "type": "cuda"}],
            }),
        ] {
            let error = device_verdict(&report).unwrap_err();
            assert!(error.contains("NVIDIA GPU and no AMD/ROCm one"), "{error}");
        }
    }

    #[test]
    fn a_rocm_torch_reports_its_amd_gpu_as_a_cuda_device_by_name() {
        for name in [
            "cuda:0 AMD Radeon AI PRO R9700 : native",
            "cuda:0 AMD Radeon Graphics : native",
            "cuda:0 AMD Instinct MI300X : native",
            "cuda:1 Radeon RX 7900 XTX : native",
        ] {
            assert_eq!(
                device_verdict(&json!({"devices": [{"name": name, "type": "cuda"}]})),
                Ok(()),
                "{name}"
            );
        }
    }

    #[test]
    fn an_unnamed_cuda_device_needs_the_system_report_to_say_rocm() {
        let device = json!([{"name": "cuda:0 Device 744c : native", "type": "cuda"}]);
        let rocm = json!({"system": {"pytorch_version": "2.9.0+rocm7.0.0"}, "devices": device});
        assert_eq!(device_verdict(&rocm), Ok(()));
        for system in [
            json!({"system": {"pytorch_version": "2.9.0+cu128"}, "devices": device}),
            json!({"system": {}, "devices": device}),
            json!({"devices": device}),
        ] {
            let error = device_verdict(&system).unwrap_err();
            assert!(error.contains("did not report an AMD/ROCm GPU"), "{error}");
        }
    }

    #[test]
    fn a_word_that_only_contains_hip_is_not_amd_evidence() {
        let verdict =
            device_verdict(&json!({"devices": [{"name": "Chipset 9000", "type": "xpu"}]}));
        assert!(
            verdict
                .unwrap_err()
                .contains("did not report an AMD/ROCm GPU")
        );
    }

    /// One kind of reported device, with what it is declared to be here, apart
    /// from the text the verdict reads it from.
    struct Kind {
        name: Option<&'static str>,
        device_type: Option<&'static str>,
        cpu: bool,
        nvidia: bool,
        amd_text: bool,
        cuda_type: bool,
    }

    const KINDS: [Kind; 12] = [
        // An AMD GPU as ROCm torch reports it: the `cuda` type and an AMD name.
        Kind {
            name: Some("cuda:0 AMD Radeon AI PRO R9700 : native"),
            device_type: Some("cuda"),
            cpu: false,
            nvidia: false,
            amd_text: true,
            cuda_type: true,
        },
        Kind {
            name: Some("cuda:0 AMD Instinct MI300X : native"),
            device_type: Some("cuda"),
            cpu: false,
            nvidia: false,
            amd_text: true,
            cuda_type: true,
        },
        Kind {
            name: Some("gfx1201"),
            device_type: Some("hip"),
            cpu: false,
            nvidia: false,
            amd_text: true,
            cuda_type: false,
        },
        // AMD CPUs: AMD in the name, and a CPU.
        Kind {
            name: Some("AMD EPYC 9575F"),
            device_type: Some("cpu"),
            cpu: true,
            nvidia: false,
            amd_text: true,
            cuda_type: false,
        },
        Kind {
            name: Some("AMD Ryzen 9 9950X"),
            device_type: Some("cpu"),
            cpu: true,
            nvidia: false,
            amd_text: true,
            cuda_type: false,
        },
        // NVIDIA, as a GPU and as a CPU, and another vendor's CPU.
        Kind {
            name: Some("cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync"),
            device_type: Some("cuda"),
            cpu: false,
            nvidia: true,
            amd_text: false,
            cuda_type: true,
        },
        Kind {
            name: Some("NVIDIA Grace"),
            device_type: Some("cpu"),
            cpu: true,
            nvidia: true,
            amd_text: false,
            cuda_type: false,
        },
        Kind {
            name: Some("Intel(R) Xeon(R) Platinum"),
            device_type: Some("cpu"),
            cpu: true,
            nvidia: false,
            amd_text: false,
            cuda_type: false,
        },
        // Devices that name nothing: a cuda device, a cpu, a bare cuda type, and
        // an object with no field at all.
        Kind {
            name: Some("cuda:0 Device 744c : native"),
            device_type: Some("cuda"),
            cpu: false,
            nvidia: false,
            amd_text: false,
            cuda_type: true,
        },
        Kind {
            name: None,
            device_type: Some("cpu"),
            cpu: true,
            nvidia: false,
            amd_text: false,
            cuda_type: false,
        },
        Kind {
            name: None,
            device_type: Some("cuda"),
            cpu: false,
            nvidia: false,
            amd_text: false,
            cuda_type: true,
        },
        Kind {
            name: Some(""),
            device_type: None,
            cpu: false,
            nvidia: false,
            amd_text: false,
            cuda_type: false,
        },
    ];

    fn device_json(kind: &Kind) -> Value {
        let mut device = serde_json::Map::new();
        if let Some(name) = kind.name {
            device.insert("name".to_owned(), json!(name));
        }
        if let Some(ty) = kind.device_type {
            device.insert("type".to_owned(), json!(ty));
        }
        Value::Object(device)
    }

    /// The sentence the verdict is defined by, written out on the declared kinds
    /// and not through the verdict's own helpers: the report passes if and only
    /// if some device is not a CPU, has AMD evidence (an AMD word, or a `cuda`
    /// device under a ROCm torch) and does not name NVIDIA.
    fn expected_to_pass(devices: &[&Kind], rocm_torch: bool) -> bool {
        devices.iter().any(|device| {
            !device.cpu && !device.nvidia && (device.amd_text || (device.cuda_type && rocm_torch))
        })
    }

    /// Which reason a failing report is given: all CPUs; else an NVIDIA GPU; else
    /// no AMD evidence.
    fn expected_reason(devices: &[&Kind]) -> &'static str {
        if devices.iter().all(|device| device.cpu) {
            "only CPU devices"
        } else if devices.iter().any(|device| device.nvidia && !device.cpu) {
            "NVIDIA GPU and no AMD/ROCm one"
        } else {
            "did not report an AMD/ROCm GPU"
        }
    }

    #[test]
    fn the_device_verdict_follows_its_rule_for_every_mix_of_one_and_two_devices() {
        let torches = [
            ("absent", None),
            ("rocm", Some("2.9.0+rocm7.0.0")),
            ("cuda", Some("2.9.0+cu128")),
        ];
        let mut cases = 0;
        for (torch, version) in torches {
            let rocm_torch = torch == "rocm";
            let mut lists: Vec<Vec<&Kind>> = KINDS.iter().map(|kind| vec![kind]).collect();
            for first in &KINDS {
                for second in &KINDS {
                    lists.push(vec![first, second]);
                }
            }
            for list in lists {
                let devices: Vec<Value> = list.iter().map(|kind| device_json(kind)).collect();
                let report = match version {
                    Some(version) => {
                        json!({"system": {"pytorch_version": version}, "devices": devices})
                    }
                    None => json!({"devices": devices}),
                };
                let verdict = device_verdict(&report);
                let names: Vec<_> = list.iter().map(|kind| kind.name).collect();
                if expected_to_pass(&list, rocm_torch) {
                    assert_eq!(verdict, Ok(()), "torch {torch}: {names:?} was refused");
                } else {
                    let error = verdict
                        .expect_err(&format!("torch {torch}: {names:?} passed, and should not"));
                    let reason = expected_reason(&list);
                    assert!(
                        error.contains(reason),
                        "torch {torch}: {names:?} was refused for another reason than `{reason}`: {error}"
                    );
                }
                cases += 1;
            }
        }
        // 3 torch versions x (12 single devices + 12 x 12 ordered pairs).
        assert_eq!(cases, 3 * (12 + 144));
    }

    #[test]
    fn an_amd_cpu_beside_an_nvidia_gpu_is_not_an_amd_gpu() {
        let report = json!({"devices": [
            {"name": "AMD EPYC 9575F", "type": "cpu"},
            {"name": "cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync", "type": "cuda"},
        ]});
        let error = device_verdict(&report).unwrap_err();
        assert!(error.contains("NVIDIA GPU and no AMD/ROCm one"), "{error}");
    }

    #[test]
    fn the_report_of_a_real_amd_run_passes() {
        let report = json!({
            "system": {"pytorch_version": "2.9.0+rocm7.0.0"},
            "devices": [{"name": "cuda:0 AMD Radeon AI PRO R9700 : native", "type": "cuda"}],
        });
        assert_eq!(device_verdict(&report), Ok(()));
        let without_system = json!({"devices": [{"name": "cuda:0 AMD Radeon AI PRO R9700 : native", "type": "cuda"}]});
        assert_eq!(device_verdict(&without_system), Ok(()));
    }

    #[test]
    fn a_ready_gpu_line_beside_one_that_is_not_ready_is_refused() {
        let contradicted = INSTALL.replace(
            "AMD GPU: ready (1 device)",
            "AMD GPU: ready (1 device)\nAMD GPU: failed",
        );
        assert!(check_install_output(&contradicted).is_err());
        // A second line that is ready too is fine, and so is the other spelling.
        let twice = INSTALL.replace(
            "AMD GPU: ready (1 device)",
            "AMD GPU: ready (1 device)\nAMD GPU check: ready (2 devices)",
        );
        assert_eq!(check_install_output(&twice), Ok(()));
        // A count is digits: a sign is not one.
        for count in ["+1", "-1", "1.5", "", "0x1"] {
            let output = INSTALL.replace("(1 device)", &format!("({count} device)"));
            assert!(check_install_output(&output).is_err(), "({count} device)");
        }
    }

    #[test]
    fn a_start_or_status_that_contradicts_itself_is_refused() {
        let stopped_too = START.replace("status: starting", "status: starting\nstatus: stopped");
        assert!(check_start_output(&stopped_too, "127.0.0.1", 18188).is_err());
        let two_addresses = START.replace(
            "URL: http://127.0.0.1:18188",
            "URL: http://127.0.0.1:18188\nURL: http://127.0.0.1:9999",
        );
        assert!(check_start_output(&two_addresses, "127.0.0.1", 18188).is_err());
        let contradicted = START.replace(
            "AMD GPU check: ready (1 device)",
            "AMD GPU check: ready (1 device)\nAMD GPU check: failed",
        );
        assert!(check_start_output(&contradicted, "127.0.0.1", 18188).is_err());
        let unknown_too = STATUS.replace("status: running", "status: running\nstatus: unknown");
        assert!(check_status_output(&unknown_too, "127.0.0.1", 18188).is_err());
        let two_urls = format!("{STATUS}  url: http://127.0.0.1:9999\n");
        assert!(check_status_output(&two_urls, "127.0.0.1", 18188).is_err());
        // Neither is refused for what it is allowed to say twice.
        let running_twice = format!("{STATUS}  status: running\n");
        assert_eq!(
            check_status_output(&running_twice, "127.0.0.1", 18188),
            Ok(())
        );
    }

    #[test]
    fn an_empty_run_log_is_not_a_wrong_run() {
        // A Python process writing to a file may not have flushed its first
        // lines, so a heading with nothing under it passes.
        assert_eq!(
            check_logs_output("ComfyUI logs\n\nRun log\n  The saved log is empty.\n"),
            Ok(())
        );
    }

    #[test]
    fn a_checkpoint_with_no_expected_size_is_not_judged_by_zero() {
        let path = Path::new("m.safetensors");
        let error = check_checkpoint_size("existing checkpoint", path, 0, 0).unwrap_err();
        assert!(error.contains("no expected size"), "{error}");
        assert_ne!(CHECKPOINT_SIZE_BYTES, 0);
    }

    #[test]
    fn outputs_listed_by_a_run_that_is_not_complete_are_not_a_finished_run() {
        let listed = json!({"9": {"images": [{"filename": "a.png"}]}});
        let running =
            json!({"status": {"completed": false, "status_str": "running"}, "outputs": listed});
        assert_eq!(prompt_progress(Some(&running)), PromptProgress::Pending);
        let complete =
            json!({"status": {"completed": true, "status_str": "success"}, "outputs": listed});
        assert_eq!(prompt_progress(Some(&complete)), PromptProgress::Finished);
        // An older ComfyUI reports no status at all.
        let bare = json!({"outputs": listed});
        assert_eq!(prompt_progress(Some(&bare)), PromptProgress::Finished);
        // A failure outranks everything else the entry says.
        let failed =
            json!({"status": {"completed": false, "status_str": "error"}, "outputs": listed});
        assert_eq!(prompt_progress(Some(&failed)), PromptProgress::Failed);
    }

    #[test]
    fn an_answer_that_carries_an_error_is_not_a_queued_workflow() {
        let error = queued_prompt_id(&json!({"prompt_id": "a", "error": {"type": "bad"}}));
        assert!(error.unwrap_err().contains("rejected the workflow"));
        assert_eq!(
            queued_prompt_id(&json!({"prompt_id": "a", "error": null})),
            Ok("a".to_owned())
        );
    }

    #[test]
    fn only_a_saved_image_is_the_picture_the_workflow_made() {
        let entry = json!({"outputs": {
            "1": {"images": [{"filename": "preview.png", "type": "temp"}]},
            "9": {"images": [{"filename": "saved.png", "type": "output"}]},
        }});
        assert_eq!(saved_image(&entry).unwrap().filename, "saved.png");
        let previews_only =
            json!({"outputs": {"1": {"images": [{"filename": "p.png", "type": "temp"}]}}});
        assert_eq!(saved_image(&previews_only), None);
        // No type at all is how an output without a folder is listed.
        let untyped = json!({"outputs": {"9": {"images": [{"filename": "u.png"}]}}});
        assert_eq!(saved_image(&untyped).unwrap().filename, "u.png");
    }

    #[test]
    fn a_file_needs_the_whole_signature_to_look_like_an_image() {
        assert!(!looks_like_image(b"\x89PNGjunk"));
        assert!(!looks_like_image(b"\xff\xd8"));
        assert!(looks_like_image(b"\x89PNG\r\n\x1a\n"));
        assert!(looks_like_image(b"\xff\xd8\xff"));
    }

    #[test]
    fn a_report_without_devices_is_refused() {
        for stats in [json!({}), json!({"devices": []}), json!({"devices": "AMD"})] {
            assert!(
                device_verdict(&stats)
                    .unwrap_err()
                    .contains("did not report any devices")
            );
        }
    }

    #[test]
    fn a_checkpoint_of_the_wrong_size_names_the_path_and_both_sizes() {
        let path = Path::new("/models/checkpoints/m.safetensors");
        assert_eq!(check_checkpoint_size("existing", path, 10, 10), Ok(()));
        let error = check_checkpoint_size("downloaded checkpoint", path, 9, 10).unwrap_err();
        assert!(
            error.contains("downloaded checkpoint size mismatch")
                && error.contains("/models/checkpoints/m.safetensors")
                && error.contains("expected 10 bytes, got 9 bytes"),
            "{error}"
        );
    }

    #[test]
    fn the_checkpoint_download_is_bounded_and_sized_like_the_checkpoint() {
        let download = CHECKPOINT_DOWNLOAD;
        assert_eq!(download.url, CHECKPOINT_URL);
        assert_eq!(download.expected_len, CHECKPOINT_SIZE_BYTES);
        assert_eq!(download.max_bytes, CHECKPOINT_SIZE_BYTES);
        // One attempt has a deadline, and even every attempt together, which is
        // how long a server that never answers can hold the step, stays within
        // the hour.
        let attempts = rocm_core::DOWNLOAD_MAX_ATTEMPTS;
        assert!(!download.timeout.is_zero());
        assert!(
            download.timeout * attempts <= Duration::from_hours(1),
            "{attempts} attempts of {:?} hold the step too long",
            download.timeout
        );
    }

    /// A server that accepts every connection and never sends a byte, so
    /// `send()` has no headers to wait for. Stops when dropped.
    struct SilentServer {
        port: u16,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl SilentServer {
        fn start() -> Self {
            use std::sync::atomic::Ordering;
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = std::sync::Arc::clone(&stop);
            let thread = std::thread::spawn(move || {
                let mut held = Vec::new();
                while !flag.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((socket, _)) => held.push(socket),
                        Err(_) => std::thread::sleep(Duration::from_millis(10)),
                    }
                }
                // Every connection stays open until the server is told to stop.
                drop(held);
            });
            Self {
                port,
                stop,
                thread: Some(thread),
            }
        }
    }

    impl Drop for SilentServer {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// A writer into a buffer the test reads afterwards.
    struct SharedBuf(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for SharedBuf {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// What one download from a silent server did.
    struct SilentDownload {
        failed: bool,
        took: Duration,
        left: Vec<std::ffi::OsString>,
    }

    /// Download from a server that accepts and never answers, as the step does:
    /// the shared downloader with a per-attempt timeout of half a second, its
    /// attempts, and nothing published. With a `sink` the download reports
    /// through a `StepProgress` that writes there with a short heartbeat, the way
    /// the step reports through one on stderr with the default timing; without
    /// one its callback ignores every reading, as the step's first callback did
    /// before a silent attempt had nothing to say.
    fn download_from_silent_server(
        sink: Option<std::sync::Arc<std::sync::Mutex<Vec<u8>>>>,
    ) -> SilentDownload {
        let server = SilentServer::start();
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join(CHECKPOINT_NAME);
        let url = format!("http://127.0.0.1:{}/checkpoint", server.port);
        let timeout = Duration::from_millis(500);
        let attempts = rocm_core::DOWNLOAD_MAX_ATTEMPTS;
        // The backoff between attempts is a few seconds at most.
        let limit = timeout * attempts + Duration::from_secs(15);
        // On its own thread, so a download that is not bounded fails the test
        // at `limit` instead of holding the whole test run.
        let (sender, receiver) = std::sync::mpsc::channel();
        let started = std::time::Instant::now();
        std::thread::spawn(move || {
            let request = rocm_core::DownloadRequest {
                expected_len: Some(CHECKPOINT_SIZE_BYTES),
                max_bytes: Some(CHECKPOINT_SIZE_BYTES),
                ..rocm_core::DownloadRequest::new(&url, &destination, timeout)
            };
            let progress = sink.map(|sink| {
                rocm_core::step_progress::StepProgress::start_with(
                    "checkpoint download",
                    rocm_core::step_progress::ProgressConfig {
                        heartbeat_period: Duration::from_millis(300),
                        min_progress_interval: Duration::from_millis(300),
                    },
                    Box::new(SharedBuf(sink)),
                )
            });
            let outcome = match &progress {
                Some(progress) => rocm_core::download_file_streaming_with_progress(
                    &request,
                    &mut progress.download_callback(Some(CHECKPOINT_NAME)),
                ),
                None => rocm_core::download_file_streaming_with_progress(&request, &mut |_, _| {}),
            };
            drop(progress);
            let _ = sender.send(outcome.is_err());
        });
        let failed = receiver
            .recv_timeout(limit)
            .unwrap_or_else(|_| panic!("a silent server still held the download after {limit:?}"));
        let took = started.elapsed();
        eprintln!("a silent server held the shared download for {took:?} (timeout {timeout:?})");
        let left = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        SilentDownload { failed, took, left }
    }

    #[test]
    fn a_server_that_never_answers_cannot_hold_the_shared_download_past_its_deadlines() {
        // What `download_checkpoint` relies on: the shared downloader gives up on
        // a server that accepts and stays silent once its per-attempt timeout
        // has passed, tries again, stops after its attempts, and publishes
        // nothing. The step's own timeout is the same field at a larger value.
        let download = download_from_silent_server(None);
        assert!(download.failed, "a download from a silent server succeeded");
        let (timeout, attempts) = (Duration::from_millis(500), rocm_core::DOWNLOAD_MAX_ATTEMPTS);
        assert!(
            download.took >= timeout * attempts,
            "gave up after {:?}, before {attempts} attempts of {timeout:?} had timed out",
            download.took
        );
        assert!(
            download.left.is_empty(),
            "the failed download left {:?} behind",
            download.left
        );
    }

    #[test]
    fn a_silent_download_keeps_printing_heartbeat_lines() {
        // The callback the shared downloader calls only runs when bytes arrive,
        // and a server that never answers sends none, so a callback that only
        // reports readings leaves the log silent for every attempt. A
        // `StepProgress` speaks on its own after a silence.
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let download = download_from_silent_server(Some(std::sync::Arc::clone(&sink)));
        assert!(download.failed);
        let text = String::from_utf8(sink.lock().unwrap().clone()).unwrap();
        eprintln!(
            "heartbeat output during {:?} of silence:\n{text}",
            download.took
        );
        let beats = text
            .lines()
            .filter(|line| line.starts_with("checkpoint download still running"))
            .count();
        assert!(
            beats >= 3,
            "a silent download printed {beats} heartbeat lines in {:?}:\n{text}",
            download.took
        );
    }

    #[test]
    fn a_download_that_delivers_bytes_prints_progress_lines() {
        // The other half of the reporting: while bytes arrive the callback the
        // shared downloader calls turns each reading into a progress line, the
        // first at once. A download that ends in well under the heartbeat
        // period has no heartbeat to rely on, so only the callback can make the
        // line this test looks for.
        let body = vec![7_u8; 4096];
        // The suite's loopback file server, which frames HTTP properly, serves it.
        let served = tempfile::tempdir().unwrap();
        std::fs::write(served.path().join("checkpoint"), &body).unwrap();
        let server = crate::loopback_http::LoopbackServer::start(served.path());
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join(CHECKPOINT_NAME);
        let url = format!("{}/checkpoint", server.base_url());
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let progress = rocm_core::step_progress::StepProgress::start_with(
            "checkpoint download",
            rocm_core::step_progress::ProgressConfig::default(),
            Box::new(SharedBuf(std::sync::Arc::clone(&sink))),
        );
        let request = rocm_core::DownloadRequest {
            expected_len: Some(4096),
            max_bytes: Some(4096),
            ..rocm_core::DownloadRequest::new(&url, &destination, Duration::from_secs(30))
        };
        let outcome = rocm_core::download_file_streaming_with_progress(
            &request,
            &mut progress.download_callback(Some(CHECKPOINT_NAME)),
        );
        drop(progress);
        outcome.unwrap();
        assert_eq!(std::fs::read(&destination).unwrap(), body);
        let text = String::from_utf8(sink.lock().unwrap().clone()).unwrap();
        eprintln!("progress output of a short download:\n{text}");
        assert!(
            text.lines()
                .any(|line| line.starts_with(&format!("checkpoint download: {CHECKPOINT_NAME}"))),
            "no progress line for the file in:\n{text}"
        );
    }

    #[test]
    fn the_shared_loopback_url_joins_every_api_path_the_steps_use_unchanged() {
        // The steps build ComfyUI's URLs from `http_server::loopback_url` and
        // join the path (and query) onto it. Where that overlaps what they used to
        // write by hand, `http://127.0.0.1:<port><path>`, the two are the same
        // string, the `/view` query included.
        let image = OutputImage {
            filename: "my cat.png".to_owned(),
            subfolder: "a/b".to_owned(),
            kind: "output".to_owned(),
        };
        let paths = [
            "/system_stats".to_owned(),
            "/object_info/CheckpointLoaderSimple".to_owned(),
            "/prompt".to_owned(),
            "/history/6e1c7a52-0c1e-4f5e-9d3b-3f7a1f0e9b21".to_owned(),
            format!("/view?{}", view_query(&image)),
        ];
        for port in [8188_u16, 18188, 49152] {
            for path in &paths {
                let joined = crate::http_server::loopback_url(port).join(path).unwrap();
                assert_eq!(joined.as_str(), format!("http://127.0.0.1:{port}{path}"));
            }
        }
    }

    #[test]
    fn the_pinned_checkpoint_is_the_tiny_model_in_the_models_folder() {
        assert!(CHECKPOINT_URL.ends_with(&format!("/{CHECKPOINT_NAME}")));
        assert_eq!(CHECKPOINT_SUBFOLDER, ["models", "checkpoints"]);
    }

    #[test]
    fn the_standard_workflow_loads_the_checkpoint_and_saves_an_image() {
        let nodes = CatWorkflow::standard(CHECKPOINT_NAME).nodes().unwrap();
        assert_eq!(nodes["4"]["class_type"], "CheckpointLoaderSimple");
        assert_eq!(nodes["4"]["inputs"]["ckpt_name"], CHECKPOINT_NAME);
        assert_eq!(nodes["9"]["class_type"], "SaveImage");
        assert_eq!(nodes["5"]["inputs"]["width"], 512);
        assert_eq!(nodes["3"]["inputs"]["steps"], 18);
        // The sampler's inputs are wired to the nodes that feed them.
        assert_eq!(nodes["3"]["inputs"]["model"], json!(["4", 0]));
        assert_eq!(nodes["3"]["inputs"]["latent_image"], json!(["5", 0]));
        assert_eq!(nodes["8"]["inputs"]["vae"], json!(["4", 2]));
    }

    #[test]
    fn a_latent_size_that_is_not_a_multiple_of_eight_is_refused() {
        for (width, height) in [(513, 512), (512, 510), (7, 8)] {
            let workflow = CatWorkflow {
                width,
                height,
                ..CatWorkflow::standard(CHECKPOINT_NAME)
            };
            assert!(
                workflow.nodes().unwrap_err().contains("divisible by 8"),
                "{width}x{height} was accepted"
            );
        }
        let small = CatWorkflow {
            width: 8,
            height: 8,
            ..CatWorkflow::standard(CHECKPOINT_NAME)
        };
        assert!(small.nodes().is_ok());
    }

    #[test]
    fn the_checkpoint_choices_come_from_the_loader_node_in_order() {
        let info = json!({
            "CheckpointLoaderSimple": {
                "input": {"required": {"ckpt_name": [[CHECKPOINT_NAME, "other.ckpt"], {}]}},
            },
        });
        assert_eq!(checkpoint_choices(&info), [CHECKPOINT_NAME, "other.ckpt"]);
        for other in [
            json!({}),
            json!({"CheckpointLoaderSimple": {}}),
            json!({"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": "x"}}}}),
        ] {
            assert!(checkpoint_choices(&other).is_empty(), "{other}");
        }
    }

    #[test]
    fn a_queued_workflow_gives_its_prompt_id() {
        assert_eq!(
            queued_prompt_id(&json!({"prompt_id": "abc", "node_errors": {}})),
            Ok("abc".to_owned())
        );
        assert_eq!(
            queued_prompt_id(&json!({"prompt_id": "abc"})),
            Ok("abc".to_owned())
        );
    }

    #[test]
    fn a_rejected_workflow_or_an_answer_without_an_id_is_refused() {
        let rejected = json!({"prompt_id": "abc", "node_errors": {"4": {"errors": []}}});
        assert!(
            queued_prompt_id(&rejected)
                .unwrap_err()
                .contains("rejected the workflow")
        );
        for answer in [json!({}), json!({"prompt_id": ""}), json!({"prompt_id": 7})] {
            assert!(
                queued_prompt_id(&answer)
                    .unwrap_err()
                    .contains("did not return a prompt_id"),
                "{answer}"
            );
        }
    }

    fn finished_entry() -> Value {
        json!({
            "status": {"completed": true, "status_str": "success"},
            "outputs": {"9": {"images": [
                {"filename": "rocm_cli_cat_00001_.png", "subfolder": "", "type": "output"}
            ]}},
        })
    }

    #[test]
    fn progress_is_pending_until_outputs_appear() {
        assert_eq!(prompt_progress(None), PromptProgress::Pending);
        assert_eq!(prompt_progress(Some(&json!({}))), PromptProgress::Pending);
        let running =
            json!({"status": {"completed": false, "status_str": "running"}, "outputs": {}});
        assert_eq!(prompt_progress(Some(&running)), PromptProgress::Pending);
        assert_eq!(
            prompt_progress(Some(&finished_entry())),
            PromptProgress::Finished
        );
    }

    #[test]
    fn progress_is_failed_for_an_error_with_or_without_outputs() {
        let failed = json!({"status": {"completed": false, "status_str": "error"}, "outputs": {}});
        assert_eq!(prompt_progress(Some(&failed)), PromptProgress::Failed);
        let mut with_outputs = finished_entry();
        with_outputs["status"]["status_str"] = json!("failed");
        assert_eq!(prompt_progress(Some(&with_outputs)), PromptProgress::Failed);
        // An incomplete run that mentions an error is failed whatever it says first.
        let incomplete = json!({"status": {"completed": false, "status_str": "Some error"}});
        assert_eq!(prompt_progress(Some(&incomplete)), PromptProgress::Failed);
        // The same words in a completed run are not a failure.
        let completed = json!({"status": {"completed": true, "status_str": "Some error"}});
        assert_eq!(prompt_progress(Some(&completed)), PromptProgress::Pending);
    }

    #[test]
    fn the_history_entry_is_the_one_under_the_prompt_id() {
        let history = json!({"p1": finished_entry(), "p2": 3});
        assert_eq!(history_entry(&history, "p1"), Some(&finished_entry()));
        assert_eq!(history_entry(&history, "p2"), None);
        assert_eq!(history_entry(&history, "missing"), None);
        assert_eq!(history_entry(&json!({}), "p1"), None);
    }

    #[test]
    fn the_output_images_come_from_every_output_that_lists_a_file() {
        assert_eq!(
            output_images(&finished_entry()),
            [OutputImage {
                filename: "rocm_cli_cat_00001_.png".to_owned(),
                subfolder: String::new(),
                kind: "output".to_owned(),
            }]
        );
        let sparse = json!({"outputs": {
            "1": {"images": [{"filename": ""}, {"subfolder": "x"}, {"filename": "a.png"}]},
            "2": {"text": ["no images here"]},
            "3": "not an object",
        }});
        assert_eq!(
            output_images(&sparse),
            [OutputImage {
                filename: "a.png".to_owned(),
                subfolder: String::new(),
                kind: "output".to_owned(),
            }]
        );
        assert!(output_images(&json!({})).is_empty());
    }

    #[test]
    fn the_view_request_names_the_file_folder_and_kind_escaped() {
        let image = OutputImage {
            filename: "my cat.png".to_owned(),
            subfolder: "a/b".to_owned(),
            kind: "output".to_owned(),
        };
        assert_eq!(
            view_query(&image),
            "filename=my+cat.png&subfolder=a%2Fb&type=output"
        );
    }

    #[test]
    fn only_png_and_jpeg_bytes_look_like_an_image() {
        assert!(looks_like_image(b"\x89PNG\r\n\x1a\n rest"));
        assert!(looks_like_image(b"\xff\xd8\xff\xe0 rest"));
        assert!(!looks_like_image(b"<html>error</html>"));
        assert!(!looks_like_image(b""));
    }

    #[test]
    fn a_run_log_in_the_logs_folder_is_found_and_other_files_are_not() {
        let logs = tempfile::tempdir().expect("temp dir");
        assert_eq!(run_logs_in(logs.path()).unwrap(), Vec::<String>::new());
        for other in ["install-1.log", "start-1.txt", "notes", "restart-1.log"] {
            std::fs::write(logs.path().join(other), "x").unwrap();
        }
        assert_eq!(run_logs_in(logs.path()).unwrap(), Vec::<String>::new());
        std::fs::write(logs.path().join("start-1700000000000.log"), "x").unwrap();
        std::fs::write(logs.path().join("start-2.LOG"), "x").unwrap();
        assert_eq!(
            run_logs_in(logs.path()).unwrap(),
            ["start-1700000000000.log", "start-2.LOG"]
        );
    }

    #[test]
    fn a_run_log_one_folder_up_is_not_in_the_logs_folder() {
        let parent = tempfile::tempdir().expect("temp dir");
        let logs = parent.path().join("logs");
        std::fs::create_dir(&logs).unwrap();
        std::fs::write(parent.path().join("start-1.log"), "x").unwrap();
        assert!(run_logs_in(&logs).unwrap().is_empty());
        std::fs::write(logs.join("start-1.log"), "x").unwrap();
        assert_eq!(run_logs_in(&logs).unwrap(), ["start-1.log"]);
    }

    #[test]
    fn a_folder_that_does_not_exist_holds_no_run_log_and_one_that_cannot_be_read_is_an_error() {
        let dir = tempfile::tempdir().expect("temp dir");
        assert!(run_logs_in(&dir.path().join("logs")).unwrap().is_empty());
        let file = dir.path().join("logs");
        std::fs::write(&file, "not a folder").unwrap();
        assert!(run_logs_in(&file).is_err());
    }

    #[test]
    fn an_examine_report_that_says_whether_a_gpu_was_found_is_a_result() {
        let found = "ROCm setup check\n  AMD GPU detected\n  No ROCm installs saved yet\n";
        assert_eq!(check_examine_result(found), Ok(EXAMINE_GPU_DETECTED));
        let not_found = "ROCm setup check\n  AMD GPU not detected yet\n  Driver: not ready\n";
        assert_eq!(
            check_examine_result(not_found),
            Ok(EXAMINE_GPU_NOT_DETECTED)
        );
    }

    #[test]
    fn text_that_only_mentions_a_gpu_is_not_an_examine_result() {
        for output in [
            "",
            "GPU execution is required\n",
            "ROCm setup check\n  Driver: ready\n",
            "no AMD GPU detected\n",
            "  AMD GPU detected on gfx1100\n",
            "AMD GPU not detected\n",
            "the AMD GPU detected line is missing\n",
        ] {
            assert!(check_examine_result(output).is_err(), "{output:?}");
        }
    }
}
