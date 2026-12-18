// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Entry point of the `rocm-engine-aim` binary; it only calls `rocm_engine_aim::run_cli()`.

fn main() -> anyhow::Result<()> {
    rocm_engine_aim::run_cli()
}
