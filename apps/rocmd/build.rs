// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Embeds the `ROCM_CLI_VERSION*` values from `build-support/version.rs`, the
//! one place every version-reporting crate resolves them.

#[allow(dead_code)]
#[path = "../../build-support/version.rs"]
mod version;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../build-support/version.rs");
    version::emit_version_env();
}
