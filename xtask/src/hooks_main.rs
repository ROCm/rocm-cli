// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `xtask-hooks`: the hook commands that do not need `rocm-core`, without the
//! rest of `xtask`.
//!
//! This binary is built without the `full` feature, so it does not link
//! `rocm-core` and a change there, or to an `xtask` file it does not read, does
//! not rebuild it. Run it with the workspace alias `cargo hooks <command>`;
//! `hook_commands.rs` defines the commands.

// `test = false` in `Cargo.toml` does not stop `cargo test --all-targets` or
// `cargo clippy --all-targets` from building this binary as a test target. Its
// modules are the ones `xtask` compiles and tests, so under `cfg(test)` this crate
// is empty: their tests run once, in `xtask`, and a `--no-default-features
// --all-targets` build does not compile the ones that need the `full` feature.
#![cfg(not(test))]

mod duplicate_helpers;
mod hook_commands;
mod lychee;
mod manifest;
mod module_size;
// With `full` on, the workspace default that `cargo clippy -p xtask` uses, `paths.rs`
// compiles its target-directory and binary-name helpers (its `cfg(feature = "full")`
// items), which this binary does not call. The lint stays on in the build without
// `full`, the one `cargo hooks` runs.
#[cfg_attr(feature = "full", allow(dead_code))]
mod paths;
mod powershell;
mod tpn;
mod verify_commits;

use std::process::ExitCode;

use clap::Parser;

#[derive(Parser)]
#[command(name = "xtask-hooks", about = "rocm-cli git-hook checks")]
struct Cli {
    #[command(subcommand)]
    command: hook_commands::HookCommand,
}

fn main() -> ExitCode {
    match hook_commands::run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}
