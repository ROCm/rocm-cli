// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Crate root of `rocmd`, the background daemon, and the library `rocm daemon` embeds.
//!
//! The entry points are `run_bin_cli`, `run_from_args` and `parse_args`, re-exported from `cli`,
//! and `rocm_command_is_read_only`. `parse_args` is exported for `rocm`'s test-only
//! `advised_commands` module, which checks the `rocmd` commands `rocm` advises with it.
//! `rocm_command_is_read_only` is exported for `rocm`'s `tool_policy` tests, which ask it, for
//! every command in `rocm`'s clap tree, whether the daemon agrees with the chat classifier;
//! `rocmd` cannot see that tree, since it must not depend on `rocm`.

#![allow(clippy::items_after_test_module)]

pub mod anthropic_proxy;
mod artifact_prefetch;
mod cli;
mod common;
mod daemon;
mod daemon_host;
mod engine_ipc;
mod host_snapshot;
mod mcp;
mod mcp_argv;
mod persistence;
mod sandbox;
mod sandbox_tool;
mod service;
mod supervise;
#[cfg(test)]
mod test_support;
mod watchers;
mod webhook;

pub use cli::{parse_args, run_bin_cli, run_from_args};

/// Whether the daemon's `rocm_command` tool runs `args` without approval.
///
/// `args` is the tool's `args` argument: it is normalized and then checked the
/// way `mcp`'s `rocm_command` arm does. The `rocm` binary has its own
/// classifier for the same question, and its tests ask this one to hold the two
/// to the same answer for every command in its clap tree.
#[must_use]
pub fn rocm_command_is_read_only(args: &[String]) -> bool {
    let arguments =
        serde_json::Map::from_iter([("args".to_owned(), serde_json::Value::from(args.to_vec()))]);
    mcp_argv::normalized_rocm_command_args(&arguments)
        .and_then(|argv| mcp_argv::ensure_rocm_command_is_read_only(&argv))
        .is_ok()
}
