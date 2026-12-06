// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Scratch directories for tests, outside the checkout.
//!
//! A [`TestRoot`] is a fresh directory that is removed when the value is
//! dropped, so a test cleans up whether it passes or panics. It is created in
//! the directory `ROCM_TEST_WORK_DIR` names when that is set, and in the system
//! temp dir otherwise ([`crate::test_work_dir_from`] says which values are
//! refused). It is never created in the checkout: a checkout can sit
//! on a filesystem that folds case or does not rename atomically (a share from
//! a macOS host), and tests of case-sensitive names and of atomic replacement
//! then fail there for reasons that are not the code's.
//!
//! `cargo xtask pre-push-check test` points `ROCM_TEST_WORK_DIR` at a fresh
//! directory and fails when a test leaves anything in it, so hold the root for
//! as long as the test writes under it: `let (_root, paths) = ...`, never
//! `let (_, paths) = ...`, which drops (and removes) it at once.
//!
//! Compiled only for this crate's own tests and under the `test-support`
//! feature, which a dependent crate enables from its `[dev-dependencies]`
//! entry, so it is absent from every shipped build.

use std::ffi::OsStr;
use std::fmt;
use std::ops::Deref;
use std::path::{Path, PathBuf};

/// A test's scratch directory, removed with everything in it when dropped.
///
/// Derefs to [`Path`], so it stands in for the `PathBuf` a test root used to
/// be: `root.join(..)`, `&root` where a `&Path` is wanted, `.env(NAME, &root)`.
pub struct TestRoot(tempfile::TempDir);

impl TestRoot {
    /// A new, empty directory whose name starts with `label`. Every call gets
    /// its own directory, whatever the label.
    ///
    /// # Panics
    ///
    /// When `ROCM_TEST_WORK_DIR` names a directory tests cannot use, or the
    /// directory cannot be created.
    #[must_use]
    pub fn new(label: &str) -> Self {
        let parent = test_work_dir();
        std::fs::create_dir_all(&parent).unwrap_or_else(|error| {
            panic!(
                "could not create the test work dir {}: {error}",
                parent.display()
            )
        });
        let dir = tempfile::Builder::new()
            .prefix(&format!("{label}-"))
            .tempdir_in(&parent)
            .unwrap_or_else(|error| {
                panic!(
                    "could not create a test root in {}: {error}",
                    parent.display()
                )
            });
        Self(dir)
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        self.0.path()
    }
}

impl Deref for TestRoot {
    type Target = Path;

    fn deref(&self) -> &Path {
        self.path()
    }
}

impl AsRef<Path> for TestRoot {
    fn as_ref(&self) -> &Path {
        self.path()
    }
}

impl AsRef<OsStr> for TestRoot {
    fn as_ref(&self) -> &OsStr {
        self.path().as_os_str()
    }
}

impl fmt::Debug for TestRoot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.path(), f)
    }
}

/// Whether `dir` tells apart two names that differ only in letter case.
///
/// Measured rather than assumed from the platform: a Linux host can mount a
/// filesystem that folds case (a share from a macOS host), and a Windows or
/// macOS one can hold a directory that does not. Creates a probe file in
/// `dir`, looks it up in another case, and removes it.
///
/// # Errors
///
/// When the probe file cannot be created or removed.
pub fn dir_is_case_sensitive(dir: &Path) -> std::io::Result<bool> {
    let probe = dir.join("case-probe");
    std::fs::write(&probe, b"")?;
    let sensitive = !dir.join("CASE-PROBE").exists();
    std::fs::remove_file(&probe)?;
    Ok(sensitive)
}

/// The directory test roots are created in: `ROCM_TEST_WORK_DIR` when it is
/// set and not empty, the system temp dir otherwise.
///
/// # Panics
///
/// When that directory is one [`crate::test_work_dir_from`] refuses.
///
/// Judged once per process: the judgement reads the home folder, which some
/// tests replace for a while, and a root made in that window must not be
/// refused for it.
#[must_use]
pub fn test_work_dir() -> PathBuf {
    static WORK_DIR: std::sync::OnceLock<Result<PathBuf, String>> = std::sync::OnceLock::new();
    WORK_DIR
        .get_or_init(|| {
            crate::test_work_dir_from(std::env::var_os(crate::TEST_WORK_DIR_ENV))
                .map_err(|error| error.to_string())
        })
        .clone()
        .unwrap_or_else(|error| panic!("{error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_root_is_removed_with_its_contents_when_dropped() {
        let root = TestRoot::new("rocm-core-test-scratch-drop");
        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::write(root.join("nested").join("file"), b"x").unwrap();
        let path = root.to_path_buf();
        assert!(path.is_dir());
        drop(root);
        assert!(!path.exists(), "{} survived its drop", path.display());
    }

    #[test]
    fn every_root_is_its_own_directory_even_for_one_label() {
        let first = TestRoot::new("rocm-core-test-scratch-same");
        let second = TestRoot::new("rocm-core-test-scratch-same");
        assert_ne!(first.path(), second.path());
    }

    /// The probe leaves the directory as it found it.
    #[test]
    fn the_case_probe_leaves_the_directory_as_it_found_it() {
        let root = TestRoot::new("rocm-core-test-scratch-case-tidy");
        dir_is_case_sensitive(&root).unwrap();
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
    }

    /// The probe's answer agrees with what the directory does with two names
    /// that differ only in case, whichever way the directory goes: a probe
    /// that always said "folds case" would turn
    /// `apps/rocm/src/storage.rs`'s
    /// `prune_removes_the_install_it_named_and_not_a_case_twin_of_it` into a
    /// silent pass on every host.
    #[test]
    fn the_case_probe_agrees_with_two_names_that_differ_only_in_case() {
        let root = TestRoot::new("rocm-core-test-scratch-case-answer");
        let probed = dir_is_case_sensitive(&root).unwrap();
        std::fs::write(root.join("x"), b"").unwrap();
        std::fs::write(root.join("X"), b"").unwrap();
        let observed = std::fs::read_dir(&root).unwrap().count() == 2;
        assert_eq!(
            probed,
            observed,
            "{} holds {} entries for `x` and `X`, but the probe says case-sensitive = {probed}",
            root.display(),
            if observed { 2 } else { 1 }
        );
    }

    /// Whether the system temp dir sits where `test_work_dir_from` must
    /// refuse it, judged by the same rule it uses.
    fn temp_dir_is_protected() -> bool {
        crate::runtime_protected_location(&std::env::temp_dir().join("rocm-test-root")).is_some()
    }

    /// With nothing set, the work dir is the system temp dir, outside the
    /// checkout; where that is protected, it is refused instead, naming where
    /// it came from.
    #[test]
    fn the_default_work_dir_is_the_temp_dir_outside_the_checkout() {
        match crate::test_work_dir_from(None) {
            Ok(dir) => {
                assert!(
                    !temp_dir_is_protected(),
                    "a protected temp dir was accepted"
                );
                assert_eq!(dir, std::env::temp_dir());
                let checkout = std::fs::canonicalize(
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(".."),
                )
                .unwrap();
                let dir = std::fs::canonicalize(dir).unwrap();
                assert!(
                    !dir.starts_with(&checkout),
                    "{} is inside the checkout {}",
                    dir.display(),
                    checkout.display()
                );
            }
            Err(error) => {
                assert!(temp_dir_is_protected(), "refused: {error}");
                assert!(error.to_string().contains("system temp dir"), "{error}");
            }
        }
    }

    /// An absolute directory no system location protects: `/tmp` on Unix,
    /// wherever the system temp dir is; on Windows the temp dir, which sits in
    /// the user's profile.
    fn unprotected_absolute_dir() -> PathBuf {
        if cfg!(windows) {
            std::env::temp_dir().join("rocm-tests-override")
        } else {
            PathBuf::from("/tmp/rocm-tests-override")
        }
    }

    #[test]
    fn the_work_dir_is_the_override_when_set_and_the_temp_dir_otherwise() {
        let absolute = unprotected_absolute_dir();
        assert_eq!(
            crate::test_work_dir_from(Some(absolute.clone().into_os_string())).unwrap(),
            absolute
        );
        assert_eq!(
            crate::test_work_dir_from(Some(std::ffi::OsString::new()))
                .map_err(|error| error.to_string()),
            crate::test_work_dir_from(None).map_err(|error| error.to_string()),
            "an empty value is unset, not the current directory"
        );
    }

    #[test]
    fn a_relative_work_dir_is_refused_and_says_why() {
        let error = crate::test_work_dir_from(Some("relscratch".into()))
            .expect_err("each test binary would resolve it in its own crate directory");
        let message = error.to_string();
        assert!(message.contains("ROCM_TEST_WORK_DIR"), "{message}");
        assert!(message.contains("absolute"), "{message}");
    }

    /// A work dir the prune and uninstall tests would refuse their fixtures in
    /// is refused up front, with the reason, instead of failing those tests.
    #[cfg(unix)]
    #[test]
    fn a_work_dir_in_a_protected_location_is_refused_and_says_why() {
        let error = crate::test_work_dir_from(Some("/var/tmp/rocm-tests".into()))
            .expect_err("/var is a protected system location");
        let message = error.to_string();
        assert!(message.contains("/var/tmp/rocm-tests"), "{message}");
        assert!(message.contains("ROCM_TEST_WORK_DIR"), "{message}");
    }
}
