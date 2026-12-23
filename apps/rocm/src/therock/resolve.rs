// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! How a request is turned into the artifact an install fetches. Only module
//! declarations and re-exports live here, no logic: `tarball` resolves the SDK
//! tarball from the catalog's index, `wheel` resolves the wheel stack from the
//! wheel indexes (with `uv_access` deciding who may fetch `uv` while it does,
//! `torchaudio` choosing the torchaudio build a ROCm 10 or newer install
//! pins, and `wheel_failure` wording a failed resolution), and the rest of
//! `therock` reads the names below.

mod tarball;
mod torchaudio;
mod uv_access;
mod wheel;
mod wheel_failure;

pub(super) use self::tarball::{resolve_tarball_artifact, resolve_tarball_artifact_with_timeout};
pub(super) use self::torchaudio::{TorchaudioPin, unverified_torchaudio_note};
#[cfg(test)]
pub(super) use self::wheel::select_rocm_version;
pub(super) use self::wheel::{
    AggregateDeviceTarget, NO_DETECTED_TARGET_REASON, PipRuntimePlan, PipRuntimeResolution,
    UnresolvedPipRuntime, canonical_auto_select_needs_next_python, preview_pip_runtime,
    resolve_pip_runtime, resolve_pip_runtime_present_uv_with_timeout,
    resolve_pip_runtime_with_timeout, wheel_runtime_composition,
};
