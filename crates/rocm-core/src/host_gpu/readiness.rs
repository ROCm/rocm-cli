// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Whether a host is ready to run a model, as one decision.
//!
//! `rocm examine`'s closing `Next step:` line, `rocm examine --json`'s
//! `readiness` object and the exit code of `rocm examine --check` all read the
//! [`SetupStage`] decided here, so they cannot disagree about the same host.

use super::ExamineSummary;
use super::render::ManagedSdk;
use crate::gfx_target::{GpuSupportLevel, gpu_support_level_for_examine};

/// The exit code of `rocm examine --check` when the host is not ready.
///
/// Distinct from 1 (the examination could not run), 2 (a usage error) and the
/// shared declined status in [`crate::confirm::DECLINED_EXIT_CODE`], so a script
/// can tell "examined, and not ready" from "could not examine".
pub const NOT_READY_EXIT_CODE: i32 = 3;

/// How far a host is from running a model: the first thing that stands in the way,
/// or that nothing does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupStage {
    /// No GPU was detected, or this is WSL and the driver path is not ready, so
    /// the GPU cannot be used yet whatever else is installed.
    GpuNotVisible,
    /// A GPU that ROCm covers is visible, and there is no managed ROCm runtime
    /// built for it.
    RuntimeMissing,
    /// A GPU that ROCm covers is visible and a managed ROCm runtime built for it
    /// is installed.
    Ready,
    /// A GPU that has no ROCm build, with a Vulkan backend to run on.
    ///
    /// This follows [`GpuSupportLevel::VulkanOnly`] as it stands, including the
    /// benefit of the doubt it gives a host whose Vulkan probe never ran; the
    /// probe runs on every `rocm examine`, so that case is a summary built by
    /// hand or read back from an older host.
    VulkanOnly,
    /// A GPU was detected whose target this build's catalog does not recognize,
    /// so nothing here can say whether a model will run on it.
    UnrecognizedGpu,
    /// A GPU that has no ROCm build, and the Vulkan probe could not tell whether a
    /// backend is installed.
    VulkanUnconfirmed,
    /// A GPU that has no ROCm build, and no Vulkan backend was found.
    NoGpuBackend,
}

impl SetupStage {
    /// The stage's name in `--json`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GpuNotVisible => "gpu-not-visible",
            Self::RuntimeMissing => "runtime-missing",
            Self::Ready => "ready",
            Self::VulkanOnly => "vulkan-only",
            Self::UnrecognizedGpu => "unrecognized-gpu",
            Self::VulkanUnconfirmed => "vulkan-unconfirmed",
            Self::NoGpuBackend => "no-gpu-backend",
        }
    }

    /// Whether a model can be served on this host now.
    ///
    /// An unrecognized GPU is not ready: nothing established that it works, and a
    /// script that is wrongly told "not ready" tries once more, where one wrongly
    /// told "ready" goes on to a serve that fails.
    #[must_use]
    pub const fn is_ready(self) -> bool {
        match self {
            Self::Ready | Self::VulkanOnly => true,
            Self::GpuNotVisible
            | Self::RuntimeMissing
            | Self::UnrecognizedGpu
            | Self::VulkanUnconfirmed
            | Self::NoGpuBackend => false,
        }
    }
}

/// The `readiness` object of `rocm examine --json`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Readiness {
    /// Whether a model can be served on this host now.
    pub ready: bool,
    /// The [`SetupStage`] behind `ready`, by [`SetupStage::as_str`].
    pub state: &'static str,
    /// The `rocm` command to run next, with `<model>` where a model name goes, or
    /// `null` where the advice is not a `rocm` command.
    pub next_step: Option<String>,
}

impl ExamineSummary {
    /// Where this host stands, decided from the same facts as
    /// [`Self::rocm_support_sentence`] ([`gpu_support_level_for_examine`], the managed SDK on
    /// disk and the WSL driver path), and held to it by a test that checks the
    /// command each stage names appears in the sentence.
    ///
    /// A GPU that is out of reach is sent to `rocm diagnose` before anything else,
    /// because an install or a serve cannot work until the GPU is visible.
    #[must_use]
    pub fn setup_stage(&self) -> SetupStage {
        if self.gpu_not_visible() {
            return SetupStage::GpuNotVisible;
        }
        match gpu_support_level_for_examine(self) {
            GpuSupportLevel::RocmHip => match self.managed_sdk() {
                ManagedSdk::ForThisGpu(_) => SetupStage::Ready,
                ManagedSdk::ForOtherFamily(_) | ManagedSdk::Missing => SetupStage::RuntimeMissing,
            },
            GpuSupportLevel::VulkanOnly => SetupStage::VulkanOnly,
            GpuSupportLevel::Unknown => SetupStage::UnrecognizedGpu,
            GpuSupportLevel::VulkanUnconfirmed => SetupStage::VulkanUnconfirmed,
            GpuSupportLevel::NoGpuBackend => SetupStage::NoGpuBackend,
        }
    }

    /// The one `rocm` command that is the next step for this host, for the
    /// closing line of the text reports, or `None` when the support sentence's
    /// advice is not a `rocm` command: installing or repairing a Vulkan driver,
    /// which `rocm` does not do.
    ///
    /// It is read off [`Self::setup_stage`], so the closing line, `readiness` and
    /// the `--check` exit code cannot disagree about the stage; a test holds the
    /// command to appear in the support sentence wherever it names one. A GPU that
    /// is out of reach is sent to `rocm diagnose` before anything else, because an
    /// install or a serve cannot work until the GPU is visible; the sentence says
    /// the same for a WSL host whose target is known and whose driver path is not
    /// ready, and for a host with no target it already did.
    ///
    /// A managed SDK built for another family is replaced with
    /// `rocm install sdk --family <target>`, not a bare `rocm install sdk`: the
    /// resolver (`resolve_family` in `apps/rocm/src/therock/family.rs`) prefers
    /// the managed runtime's family over the host GPU when `--family` is absent,
    /// so a bare install after a GPU swap would pick the old family again.
    /// `resolve_family_uses_managed_runtime_before_host_detection` pins that
    /// preference and `resolve_family_prefers_an_explicit_family_over_the_managed_runtime`
    /// pins that the flag outranks it.
    #[must_use]
    pub fn next_step_command(&self) -> Option<String> {
        match self.setup_stage() {
            SetupStage::GpuNotVisible => Some("rocm diagnose".to_owned()),
            SetupStage::RuntimeMissing => Some(
                match (self.managed_sdk(), self.detected_gfx_target.as_deref()) {
                    (ManagedSdk::ForOtherFamily(_), Some(target)) => {
                        format!("rocm install sdk --family {target}")
                    }
                    _ => "rocm install sdk".to_owned(),
                },
            ),
            // A detected target means `rocm serve` runs, and the engine's own
            // `device:` row settles what this build's catalog could not.
            SetupStage::Ready | SetupStage::UnrecognizedGpu => {
                Some("rocm serve <model>".to_owned())
            }
            SetupStage::VulkanOnly => Some("rocm serve <model> --engine lemonade".to_owned()),
            SetupStage::VulkanUnconfirmed | SetupStage::NoGpuBackend => None,
        }
    }

    /// The `readiness` object of `rocm examine --json`.
    #[must_use]
    pub fn readiness(&self) -> Readiness {
        let stage = self.setup_stage();
        Readiness {
            ready: stage.is_ready(),
            state: stage.as_str(),
            next_step: self.next_step_command(),
        }
    }
}
