// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Shared test-only fixtures for `rocm-engine-lemonade`'s module test suites.

use std::fs;
use std::path::{Path, PathBuf};

#[path = "../../../crates/rocm-core/tests/common/proptest_cases.rs"]
mod proptest_cases;
pub(crate) use proptest_cases::proptest_cases;

/// A fresh, empty scratch directory under the crate's `target/`, named
/// `lemonade-fs-test-<tag>-<suffix>` with the suffix from
/// [`rocm_core::test_scratch::unique_suffix`].
///
/// The base is `CARGO_MANIFEST_DIR`, a compile-time constant, so the path never
/// derives from a runtime environment read. The tag keeps the name readable;
/// the suffix keeps it unique, which matters because each call wipes the
/// directory first, so a name shared by two calls would let one delete the
/// other's files. The `remove_dir_all` wipe stays anyway, for a leftover
/// directory of the same name from an earlier run, which takes that run's
/// pid, millisecond and counter all coming round again.
pub(crate) fn scratch_dir(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!(
            "lemonade-fs-test-{tag}-{}",
            rocm_core::test_scratch::unique_suffix()
        ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The temp name the retired `rocm_core::write_atomic` picked when it
/// replaced `backend_versions.json`: `with_extension("pins.tmp-<millis>-<pid>")`
/// swapped the `json` extension for `pins`, so the name was
/// `backend_versions.pins.tmp-<millis>-<pid>`, with this process's pid. It was
/// fixed by the clock and the pid alone, so a test can occupy it ahead of time.
pub(crate) fn retired_pin_temp_path(pin_file: &Path, millis: u128) -> PathBuf {
    pin_file.with_extension(format!("pins.tmp-{millis}-{}", std::process::id()))
}

mod tests {
    use super::*;

    #[test]
    fn scratch_dir_gives_each_call_its_own_directory_even_for_one_tag() {
        rocm_core::test_scratch::assert_each_call_gets_its_own_root(|| scratch_dir("same-tag"));
    }
}
