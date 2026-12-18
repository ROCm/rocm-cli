// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `xtask-hooks`: the repository checks the git hooks run, without the rest of
//! `xtask`.
//!
//! This binary is built without the `full` feature, so it does not link
//! `rocm-core` and a change there, or to an `xtask` file it does not read, does
//! not rebuild it. Run it with the workspace alias `cargo hooks <command>`.
//! `hook_commands.rs` defines the commands and is shared with `xtask`, which
//! offers the same ones, so CI keeps calling `cargo xtask`.

// `cargo test --all-targets` and `cargo clippy --all-targets` build this binary as a
// test target even with `test = false` in `Cargo.toml`. Its modules are the ones
// `xtask` compiles and tests, so under `cfg(test)` this crate is empty: their tests
// run once, in `xtask`, and are not built a second time without the `full` feature
// some of them need.
#![cfg(not(test))]
// The shared modules hold items only the full `xtask` uses: path helpers behind the
// `full` feature, and functions its tests call. They are dead code in this binary
// when it is compiled with `full` on, the workspace default, which `cargo clippy
// -p xtask` uses. The lint stays on in the build that matters, the one without
// `full` that `cargo hooks` runs and CI's "The hook binary builds without the full
// feature" step lints, so an item nothing there uses is still reported.
#![cfg_attr(feature = "full", allow(dead_code))]

mod architecture_doc;
mod duplicate_helpers;
mod hook_commands;
mod lychee;
mod manifest;
mod module_size;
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
