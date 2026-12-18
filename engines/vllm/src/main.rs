// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm-engine-vllm` binary's entry point; it only calls `rocm_engine_vllm::run_cli()`.

fn main() -> anyhow::Result<()> {
    rocm_engine_vllm::run_cli()
}
