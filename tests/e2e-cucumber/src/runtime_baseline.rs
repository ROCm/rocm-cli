// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What a managed runtime already held before an app install touched it, kept in
//! the results directory so the lane's artifact says it (issue #1154).
//!
//! `comfyui-14` measures only what the ComfyUI install adds, because the runtime's
//! own SDK/engine install already carries `nvidia-*` wheels on some hosts. Which
//! runtime held which wheels is then the first thing to read when that scenario
//! fails or when the baseline itself needs explaining. A step's `eprintln!` does
//! not reach the artifact: the harness's stderr is the job's live console log, and
//! only the results directory is uploaded (see [`crate::harness_diagnostics`] for
//! the same split). So the line goes to both, and this module writes the file.
//!
//! Best-effort by design: a failure to record the baseline must never fail the
//! scenario, so [`record`] reports the failure as a message for the caller to
//! print and does not panic.

use std::io::Write as _;
use std::path::Path;

use crate::serve_log::slugify;

/// File inside the results directory that collects one entry per scenario run.
pub const LOG_NAME: &str = "runtime-baseline.log";

/// The one-line description of a runtime's contents before the install: its
/// interpreter, how many distributions it holds and which of them are `nvidia-*`.
#[must_use]
pub fn describe(python: &Path, total: usize, nvidia: &[String]) -> String {
    format!(
        "baseline runtime {} has {total} distributions; nvidia-* before ComfyUI install: [{}]",
        python.display(),
        nvidia.join(", ")
    )
}

/// Append `line` for `scenario` to [`LOG_NAME`] under `results_dir`, creating the
/// directory and file as needed. Returns the path relative to `results_dir` on
/// success, or why nothing was written.
///
/// # Errors
/// The error string names the path and the I/O failure; the caller prints it.
pub fn record(results_dir: &Path, scenario: &str, line: &str) -> Result<String, String> {
    std::fs::create_dir_all(results_dir)
        .map_err(|e| format!("failed to create {}: {e}", results_dir.display()))?;
    let path = results_dir.join(LOG_NAME);
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    writeln!(file, "[{}] {line}", slugify(scenario))
        .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(LOG_NAME.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_description_names_the_runtime_and_every_nvidia_wheel() {
        let nvidia = vec!["nvidia-cublas".to_owned(), "nvidia-nccl-cu13".to_owned()];
        let line = describe(Path::new("/rt/bin/python"), 40, &nvidia);
        assert_eq!(
            line,
            "baseline runtime /rt/bin/python has 40 distributions; \
             nvidia-* before ComfyUI install: [nvidia-cublas, nvidia-nccl-cu13]"
        );
    }

    #[test]
    fn the_record_lands_in_the_results_directory_one_line_per_call() {
        let results = tempfile::tempdir().unwrap();
        let first = record(results.path(), "comfyui-14 - A scenario", "one").unwrap();
        record(results.path(), "comfyui-14 - A scenario", "two").unwrap();
        assert_eq!(first, "runtime-baseline.log");
        let body = std::fs::read_to_string(results.path().join(LOG_NAME)).unwrap();
        assert_eq!(
            body,
            "[comfyui-14-a-scenario] one\n[comfyui-14-a-scenario] two\n"
        );
    }

    #[test]
    fn an_unwritable_results_directory_is_reported_not_panicked() {
        let results = tempfile::tempdir().unwrap();
        let blocker = results.path().join("not-a-directory");
        std::fs::write(&blocker, "file").unwrap();
        let error = record(&blocker, "s", "x").unwrap_err();
        assert!(error.contains("failed to create"), "{error}");
    }
}
