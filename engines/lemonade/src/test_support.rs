// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Shared test-only fixtures for `rocm-engine-lemonade`'s module test suites.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[path = "../../../crates/rocm-core/tests/common/proptest_cases.rs"]
mod proptest_cases;
pub(crate) use proptest_cases::proptest_cases;

pub(crate) use rocm_core::test_scratch::TestRoot;

/// A fresh, empty scratch directory named `lemonade-fs-test-<tag>-<random>`,
/// outside the checkout and removed when the test drops it. The tag keeps the
/// name readable; every call gets its own directory whatever the tag.
pub(crate) fn scratch_dir(tag: &str) -> TestRoot {
    TestRoot::new(&format!("lemonade-fs-test-{tag}"))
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

    /// Concurrent rather than sequential, because that is how tests call this
    /// helper: calls made one after another can let the clock tick between
    /// them and pass by luck, while threads released together all read the
    /// same millisecond, so a name keyed on pid and time alone repeats.
    #[test]
    fn scratch_dir_gives_each_call_its_own_directory_even_for_one_tag() {
        const CALLERS: usize = 16;
        let start = std::sync::Barrier::new(CALLERS);
        let dirs: Vec<TestRoot> = std::thread::scope(|scope| {
            let callers: Vec<_> = (0..CALLERS)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        scratch_dir("same-tag")
                    })
                })
                .collect();
            callers
                .into_iter()
                .map(|caller| caller.join().expect("a caller panicked"))
                .collect()
        });
        let distinct: std::collections::HashSet<_> = dirs.iter().map(TestRoot::path).collect();
        assert_eq!(
            distinct.len(),
            CALLERS,
            "two calls with one tag must not share a directory"
        );
    }
}

/// A writer a test can read back while a progress thread owns the other end.
#[derive(Clone, Default)]
pub(crate) struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl SharedBuf {
    /// Everything written so far.
    pub(crate) fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
