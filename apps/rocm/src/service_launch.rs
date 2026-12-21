// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Spawn, attach to, and stream logs from a managed background service
//! process, plus the endpoint-key/auth checks that gate it.
//!
//! The attached path reaches the stop action only through `AttachOutcome::Stop`,
//! and the stop is passed into `run_attached_service` by `serve_cmd.rs`
//! (`service_control.rs`'s `run_internal_sandbox_tool`), so this module does not
//! import `service_control.rs`, which imports it. The port allocation
//! transaction reads live services through `managed_service_status.rs`'s
//! `existing_live_managed_service_in`.

mod attach;
mod endpoint_auth;
mod helper_autostart;
mod launch_recipe;
mod launch_transaction;
mod readiness;
mod spawn;
mod start;
#[cfg(test)]
mod test_support;

pub(crate) use attach::run_attached_service;
pub(crate) use endpoint_auth::{
    drop_orphaned_endpoint_key_on_already_running, ensure_public_bind_engine_supported,
    is_loopback_host, resolve_endpoint_auth, validate_bind_host,
};
pub(crate) use helper_autostart::{
    ensure_background_helper_running, ensure_background_helper_running_quiet,
};
pub(crate) use launch_recipe::RequestedRecipe;
pub(crate) use launch_transaction::no_usable_gpu_refusal;
pub(crate) use readiness::{
    StopWatch, e2e_simulate_oom_launch, e2e_simulate_startup_exit,
    managed_engine_exit_failure_detail, managed_service_stop_marker_present,
    managed_service_stop_was_requested, record_shows_stop_was_requested,
};
pub(crate) use spawn::scripted_managed_engine_startup_failure;
// Platform-independent, and named on every target by `serve_device_probe.rs`'s
// `serve_device_after_launch` — so it must NOT ride along with the
// `cfg(not(windows))` block below, where a Linux build cannot see it go missing.
pub(crate) use spawn::ManagedLaunchReport;
#[cfg(not(windows))]
pub(crate) use spawn::{
    attach_background_stdio, detach_background_command, managed_service_process_command,
};
// Platform-independent: `service_control.rs`'s Windows restart branch renders it
// for a child the liveness probe found already gone, the same way the Unix
// branch renders it for one `try_wait()` caught.
pub(crate) use spawn::managed_engine_startup_failure_detail;
pub(crate) use start::{
    print_managed_launch_plain, start_managed_service, wait_begin_client_config,
};
