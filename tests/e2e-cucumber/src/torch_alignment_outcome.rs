// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Which `torch_alignment:` outcomes the runtime scenarios accept as settled.
//!
//! [`is_settled`] accepts `not_applicable` only for an engine that declares no
//! torch pin, and [`engine_import_verdict`] judges whether the engine's stack
//! imports in the runtime's own interpreter.

use crate::capability::ProbeError;

/// Verdicts that mean the runtime was settled and its torch left in a state the
/// CLI produces on purpose.
///
/// Four, not one. Whether a reinstall rewrites torch or finds it already correct
/// depends on what the shared pre-warm tree held when the scenario started, and a
/// torch that has already executed a GPU kernel with this SDK is kept exactly as
/// it is and reported as `retained_*`: settled without anything being installed.
pub const SETTLED_VERDICTS: [&str; 4] = [
    "realigned",
    "already_aligned",
    "retained_sdk_build",
    "retained_engine_build",
];

/// The reason the CLI prints when the installed engine declares no torch
/// requirement at all.
const NO_PIN_REASON: &str = "(vllm does not pin torch)";

/// Whether the installed engine's own package metadata requires torch.
///
/// Read from the runtime's interpreter by the scenario, never from the CLI's
/// output: the output is the thing being judged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineTorchRequirement {
    Declared,
    Absent,
}

/// Whether the text after `torch_alignment: ` describes a settled runtime.
///
/// `not_applicable (vllm does not pin torch)` counts only when the engine really
/// declares no torch requirement. That is the ROCm 10.x discover install: the
/// vLLM wheel declares no torch, and the engine install pins and realigns the
/// torch trio itself, so there is no engine pin for the alignment to settle
/// against. The same text over an
/// engine that does declare one would be the skip this check exists to catch, as
/// would any other `not_applicable` reason, such as a manifest that identifies no
/// SDK torch build.
#[must_use]
pub fn is_settled(verdict_line: &str, engine: EngineTorchRequirement) -> bool {
    let verdict_line = verdict_line.trim();
    let verdict = verdict_line.split_whitespace().next().unwrap_or_default();
    if SETTLED_VERDICTS.contains(&verdict) {
        return true;
    }
    verdict == "not_applicable"
        && engine == EngineTorchRequirement::Absent
        && verdict_line.strip_prefix(verdict).map(str::trim) == Some(NO_PIN_REASON)
}

/// Judge the result of importing the stack the engine needs (torch, torchvision,
/// the engine and its compiled extensions) in the runtime's own interpreter.
///
/// Needed where the alignment decided nothing. `not_applicable` says no engine pin
/// was compared, and the device check that follows only proves torch can run a
/// kernel, so a torch and torchvision that cannot register their operators
/// together, or a torch the engine's compiled extensions were not built against,
/// pass both while every `rocm serve` on the runtime fails on import. The last
/// line of the failure is returned, because that is the line that names the cause.
/// The probe runs under a deadline, so a hang, an output a child still holds open
/// and a missing interpreter come back as the reason they are, not as an import
/// failure.
///
/// # Errors
///
/// The last non-empty stderr line when the interpreter exited non-zero, and the
/// probe's own description of any other way it failed to answer.
pub fn engine_import_verdict(probe: &Result<String, ProbeError>) -> Result<(), String> {
    match probe {
        Ok(_) => Ok(()),
        Err(ProbeError::Exit { stderr_tail, .. }) => Err(stderr_tail
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("the import failed with no error output")
            .to_owned()),
        Err(other) => Err(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_PIN: &str = "not_applicable (vllm does not pin torch)";

    #[test]
    fn every_settled_verdict_is_accepted_whatever_the_engine_declares() {
        for verdict in SETTLED_VERDICTS {
            for engine in [
                EngineTorchRequirement::Declared,
                EngineTorchRequirement::Absent,
            ] {
                assert!(is_settled(verdict, engine), "{verdict} with {engine:?}");
            }
        }
    }

    #[test]
    fn no_pin_is_settled_only_when_the_engine_declares_no_torch() {
        assert!(is_settled(NO_PIN, EngineTorchRequirement::Absent));
        assert!(!is_settled(NO_PIN, EngineTorchRequirement::Declared));
    }

    #[test]
    fn any_other_not_applicable_reason_stays_unsettled() {
        for line in [
            "not_applicable (the runtime manifest does not identify the SDK's torch build)",
            "not_applicable (vllm does not pin torch to an exact version (torch>=2.0))",
            "not_applicable",
        ] {
            assert!(!is_settled(line, EngineTorchRequirement::Absent), "{line}");
        }
    }

    /// A probe that exited non-zero with `stderr` as its last lines.
    fn failed_import(stderr: &str) -> Result<String, ProbeError> {
        #[cfg(unix)]
        let status = std::os::unix::process::ExitStatusExt::from_raw(1 << 8);
        #[cfg(windows)]
        let status = std::os::windows::process::ExitStatusExt::from_raw(1);
        Err(ProbeError::Exit {
            command: "python -c import".to_owned(),
            status,
            stderr_tail: stderr.to_owned(),
        })
    }

    #[test]
    fn a_successful_import_is_accepted_whatever_it_printed() {
        assert_eq!(engine_import_verdict(&Ok("imported\n".to_owned())), Ok(()));
    }

    #[test]
    fn a_failed_import_names_the_last_line_of_its_error() {
        let stderr = "Traceback (most recent call last):\n  File \"<string>\", line 1\n\
                      RuntimeError: operator torchvision::nms does not exist\n\n";
        assert_eq!(
            engine_import_verdict(&failed_import(stderr)),
            Err("RuntimeError: operator torchvision::nms does not exist".to_owned())
        );
        assert_eq!(
            engine_import_verdict(&failed_import("")),
            Err("the import failed with no error output".to_owned())
        );
    }

    #[test]
    fn a_probe_that_never_answered_is_not_called_an_import_failure() {
        let hung = Err(ProbeError::Timeout {
            command: "python -c import".to_owned(),
            after: std::time::Duration::from_mins(2),
            stderr_tail: "importing torch".to_owned(),
        });
        let cause = engine_import_verdict(&hung).expect_err("a hang is not a success");
        assert!(cause.contains("still running"), "{cause}");
        assert!(cause.contains("importing torch"), "{cause}");

        let silent = Err(ProbeError::EmptyOutput {
            command: "python -c import".to_owned(),
        });
        let cause = engine_import_verdict(&silent).expect_err("no marker is no import");
        assert!(cause.contains("no output"), "{cause}");
    }

    #[test]
    fn the_other_unsettled_verdicts_stay_unsettled() {
        for line in ["unavailable", "install_failed", "disabled", ""] {
            assert!(!is_settled(line, EngineTorchRequirement::Absent), "{line}");
        }
    }
}
