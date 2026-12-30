// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Which startup stage an engine's log line says a serve is in.
//!
//! The vocabulary that maps a line to a stage lives here, once, so that every
//! reader of an engine's startup log reaches the same stage for the same line.

use crate::terminal::strip_terminal_control_sequences;

/// A serve's startup stage, as far as one engine log line tells.
///
/// [`Self::token`] is what a `ManagedServiceRecord`'s `startup_phase` holds
/// and what the dashboard's `StartupPhase::from_token` reads back. The two do
/// not share a type: `every_serve_phase_token_is_one_the_dashboard_reads` in
/// `rocm-dash-daemon`'s `registry.rs` holds them together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeLogPhase {
    /// Fetching model files: a Hugging Face download or a container image pull.
    Downloading,
    /// Reading the weights onto the device or starting the engine.
    Loading,
    /// Weights are in; the engine is capturing graphs or warming up.
    Warmup,
}

impl ServeLogPhase {
    /// Every stage, in the order a serve goes through them.
    pub const ALL: [Self; 3] = [Self::Downloading, Self::Loading, Self::Warmup];

    /// The lowercase token a service record carries for this stage.
    #[must_use]
    pub const fn token(self) -> &'static str {
        match self {
            Self::Downloading => "downloading",
            Self::Loading => "loading",
            Self::Warmup => "warmup",
        }
    }
}

/// The stage `line` says a serve is in, or `None` when it carries no stage
/// signal (ordinary chatter).
///
/// A case-insensitive match over the vLLM, llama.cpp, Hugging Face and
/// container-pull startup vocabulary. Terminal control sequences are ignored,
/// so a line may be passed as the engine wrote it. A line naming more than one
/// stage is the latest one it names, warmup before loading before downloading,
/// and a download keyword counts only as a whole word: an engine's
/// `download_dir=None` is configuration, and "Downloading model.safetensors" is
/// a download, not the start of "loading model".
#[must_use]
pub fn classify_serve_log_line(line: &str) -> Option<ServeLogPhase> {
    let lower = strip_terminal_control_sequences(line).to_ascii_lowercase();
    if [
        "capturing cuda graph",
        "capturing the model",
        "warming up",
        "warmup",
    ]
    .iter()
    .any(|keyword| lower.contains(keyword))
    {
        return Some(ServeLogPhase::Warmup);
    }
    if ["load_tensors", "llama_model_loader"]
        .iter()
        .any(|keyword| lower.contains(keyword))
        || ["loading weights", "loading model", "model loading took"]
            .iter()
            .any(|phrase| contains_phrase(&lower, phrase))
    {
        return Some(ServeLogPhase::Loading);
    }
    if lower
        .split(|c: char| !is_word_char(c))
        .any(|word| DOWNLOAD_WORDS.contains(&word))
    {
        return Some(ServeLogPhase::Downloading);
    }
    None
}

/// The words that say files are coming in. Whole words only; see
/// [`classify_serve_log_line`].
const DOWNLOAD_WORDS: &[&str] = &[
    "download",
    "downloading",
    "downloaded",
    "downloads",
    "fetching",
    "pulling",
];

const fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Whether `phrase` occurs in `haystack` starting at a word boundary, so
/// "loading model" is not found inside "downloading model".
fn contains_phrase(haystack: &str, phrase: &str) -> bool {
    haystack.match_indices(phrase).any(|(start, _)| {
        haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|before| !is_word_char(before))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_vocabulary_maps_to_its_stage() {
        for (line, phase) in [
            ("Downloading shards: 100%", ServeLogPhase::Downloading),
            ("Fetching 12 files", ServeLogPhase::Downloading),
            ("Pulling fs layer", ServeLogPhase::Downloading),
            ("Download complete", ServeLogPhase::Downloading),
            (
                "INFO: Loading model weights took 4.2s",
                ServeLogPhase::Loading,
            ),
            ("Loading weights from disk", ServeLogPhase::Loading),
            (
                "llama_model_loader: loaded meta data",
                ServeLogPhase::Loading,
            ),
            ("load_tensors: offloading 32 layers", ServeLogPhase::Loading),
            ("Model loading took 3.1 GiB", ServeLogPhase::Loading),
            ("Capturing CUDA graph shapes", ServeLogPhase::Warmup),
            ("Warming up the engine", ServeLogPhase::Warmup),
            ("warmup done", ServeLogPhase::Warmup),
        ] {
            assert_eq!(classify_serve_log_line(line), Some(phase), "{line}");
        }
        // Ordinary chatter carries no stage signal.
        for line in ["Uvicorn running on http://127.0.0.1:8000", "", "boot"] {
            assert_eq!(classify_serve_log_line(line), None, "{line}");
        }
    }

    #[test]
    fn a_line_naming_several_stages_is_the_latest_of_them() {
        assert_eq!(
            classify_serve_log_line("Loading model weights took 3s; capturing CUDA graph"),
            Some(ServeLogPhase::Warmup)
        );
        assert_eq!(
            classify_serve_log_line("Downloading done, loading weights"),
            Some(ServeLogPhase::Loading)
        );
    }

    #[test]
    fn a_download_of_a_file_called_model_is_a_download_not_a_load() {
        // "downloading model.safetensors" contains the text "loading model".
        for line in [
            "Downloading model.safetensors: 40%",
            "Downloading model-00001-of-00004.safetensors: 12%|  | 1.2G/9.9G",
        ] {
            assert_eq!(
                classify_serve_log_line(line),
                Some(ServeLogPhase::Downloading),
                "{line}"
            );
        }
    }

    #[test]
    fn a_download_setting_is_not_a_download() {
        assert_eq!(
            classify_serve_log_line("engine args: download_dir=None, load_format=auto"),
            None
        );
    }

    #[test]
    fn terminal_control_sequences_do_not_hide_a_stage() {
        assert_eq!(
            classify_serve_log_line("\u{1b}[32mLoading model weights\u{1b}[0m"),
            Some(ServeLogPhase::Loading)
        );
        assert_eq!(
            classify_serve_log_line("\u{1b}[1mDownloading model.safetensors\u{1b}[0m"),
            Some(ServeLogPhase::Downloading)
        );
    }

    /// The tokens are what a service record stores on disk, so they are pinned
    /// by literal. The dashboard's reading of them (`rocm-dash-core`'s
    /// `StartupPhase::from_token`), which `rocm-core` cannot link, is held to
    /// them by `every_serve_phase_token_is_one_the_dashboard_reads` in
    /// `rocm-dash-daemon`'s `registry.rs`.
    #[test]
    fn the_tokens_are_the_ones_a_service_record_stores() {
        assert_eq!(ServeLogPhase::Downloading.token(), "downloading");
        assert_eq!(ServeLogPhase::Loading.token(), "loading");
        assert_eq!(ServeLogPhase::Warmup.token(), "warmup");
        assert_eq!(ServeLogPhase::ALL.len(), 3);
    }
}
