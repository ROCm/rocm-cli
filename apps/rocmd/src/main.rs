// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Entry point of the `rocmd` binary.
//!
//! A synchronous `main` that calls `rocmd::run_bin_cli`, which builds the Tokio runtime itself;
//! it holds no logic of its own.

fn main() -> anyhow::Result<()> {
    rocmd::run_bin_cli()
}
