// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Embeds `ROCM_CLI_VERSION_NUMBER` from `build-support/version.rs`, the one
//! place every version-reporting crate resolves it. This crate prints only the
//! number, so it takes the variant that does not rebuild on every commit.
//!
//! `main` stays under four lines: `cargo xtask check-duplicate-helpers` flags an
//! identical `main` of five or more lines in this crate and its sibling. Cargo
//! reruns a build script whenever the script or a `#[path]` file it mounts
//! changes, so the one `rerun-if-changed` line below is the only one needed.

#[allow(dead_code)]
#[path = "../../build-support/version.rs"]
mod version;

fn main() {
    println!("cargo:rerun-if-changed=../../build-support/version.rs");
    version::emit_version_number_env();
}
