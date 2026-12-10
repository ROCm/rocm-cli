// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Embeds `ROCM_CLI_VERSION_NUMBER` from `build-support/version.rs`, the one
//! place every version-reporting crate resolves it. This crate prints only the
//! number, so it takes the variant that does not rebuild on every commit.

#[allow(dead_code)]
#[path = "../../build-support/version.rs"]
mod version;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../build-support/version.rs");
    version::emit_version_number_env();
}
