// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm-engine-lemonade` binary's entry point: it only calls
//! `rocm_engine_lemonade::run_cli()`.

fn main() -> anyhow::Result<()> {
    rocm_engine_lemonade::run_cli()
}
