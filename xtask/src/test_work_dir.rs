// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The pre-push `test` step's check that the tests clean up after themselves.
//!
//! Tests make their scratch directories with `rocm_core::test_scratch::TestRoot`,
//! in the directory `ROCM_TEST_WORK_DIR` names, and each is removed when its
//! test ends. [`run_in_fresh_work_dir`] points that variable at a new, empty
//! directory for one cargo run and fails the step when anything is left in it
//! afterwards: a root bound to `_` and so removed while the test still wrote
//! under it, a path derived from a root that outlived it, or a scratch path
//! made by hand next to the roots. It does not see a test that writes to the
//! system temp dir or the checkout without going through `TestRoot`.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

pub use rocm_core::TEST_WORK_DIR_ENV;

/// How many leftovers a failure names before it says how many more there are.
const NAMED_LEFTOVERS: usize = 20;

/// Run `run_cargo` with a fresh work dir made under `parent` (the caller's own
/// `ROCM_TEST_WORK_DIR`, or the system temp dir), and fail when the run leaves
/// anything in it.
///
/// `run_cargo` is given the work dir to export as [`TEST_WORK_DIR_ENV`]. The
/// work dir is removed afterwards unless something was left in it, in which
/// case it is kept for inspection and the error names its path. A failed run
/// is reported as it was, without the leftover check: a test that failed
/// part-way through can leave files behind that a passing one would not.
pub fn run_in_fresh_work_dir(
    parent: &Path,
    run_cargo: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let work_dir = make_work_dir(parent)?;
    let result = run_cargo(&work_dir);
    if result.is_err() {
        let _ = fs::remove_dir_all(&work_dir);
        return result;
    }
    let leftovers = leftovers(&work_dir)?;
    if leftovers.is_empty() {
        let _ = fs::remove_dir_all(&work_dir);
        return Ok(());
    }
    bail!("{}", leftover_report(&work_dir, &leftovers))
}

/// The parent of the work dir: `value` (the caller's `ROCM_TEST_WORK_DIR`) when
/// it is set and not empty, the system temp dir otherwise. Parsed by the same
/// function the tests read the variable with, so a value they would refuse
/// (relative, or in a protected location) fails the step before cargo runs.
pub fn work_dir_parent(value: Option<OsString>) -> Result<PathBuf> {
    rocm_core::test_work_dir_from(value)
}

/// A new directory under `parent` that nothing else has used.
fn make_work_dir(parent: &Path) -> Result<PathBuf> {
    fs::create_dir_all(parent).with_context(|| format!("could not create {}", parent.display()))?;
    let stem = format!(
        "rocm-cli-pre-push-tests-{}-{}",
        std::process::id(),
        rocm_core::unix_time_millis()
    );
    for attempt in 0u32..100 {
        let dir = parent.join(format!("{stem}-{attempt}"));
        match fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(error).with_context(|| format!("could not create {}", dir.display()));
            }
        }
    }
    bail!(
        "could not find a free name for {stem} in {}",
        parent.display()
    )
}

/// The names of the entries in `work_dir`, sorted.
fn leftovers(work_dir: &Path) -> Result<Vec<String>> {
    let entries = fs::read_dir(work_dir)
        .with_context(|| format!("could not list the test work dir {}", work_dir.display()))?;
    let mut names = entries
        .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
        .collect::<std::io::Result<Vec<_>>>()
        .with_context(|| format!("could not list the test work dir {}", work_dir.display()))?;
    names.sort();
    Ok(names)
}

fn leftover_report(work_dir: &Path, leftovers: &[String]) -> String {
    let mut report = format!(
        "the tests passed but left {} entr{} in the test work dir {} (kept for inspection; \
         a test root that is dropped while the test still writes under it, for example \
         `let (_, paths) = test_paths(..)`, is the usual cause):",
        leftovers.len(),
        if leftovers.len() == 1 { "y" } else { "ies" },
        work_dir.display()
    );
    let mut lines: Vec<String> = leftovers
        .iter()
        .take(NAMED_LEFTOVERS)
        .map(|name| format!("  {name}"))
        .collect();
    if leftovers.len() > NAMED_LEFTOVERS {
        lines.push(format!(
            "  ... and {} more",
            leftovers.len() - NAMED_LEFTOVERS
        ));
    }
    for line in lines {
        report.push('\n');
        report.push_str(&line);
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn a_clean_run_passes_and_removes_its_work_dir() {
        let parent = tempfile::tempdir().unwrap();
        let seen = RefCell::new(None);
        run_in_fresh_work_dir(parent.path(), |work_dir| {
            assert!(work_dir.is_dir());
            assert_eq!(fs::read_dir(work_dir).unwrap().count(), 0, "fresh");
            *seen.borrow_mut() = Some(work_dir.to_path_buf());
            Ok(())
        })
        .unwrap();
        let work_dir = seen.into_inner().unwrap();
        assert!(work_dir.starts_with(parent.path()));
        assert!(!work_dir.exists(), "a clean run's work dir is removed");
    }

    #[test]
    fn a_leftover_fails_the_step_names_it_and_keeps_the_work_dir() {
        let parent = tempfile::tempdir().unwrap();
        let seen = RefCell::new(None);
        let error = run_in_fresh_work_dir(parent.path(), |work_dir| {
            fs::create_dir(work_dir.join("rocm-cli-main-test-left-abc123")).unwrap();
            *seen.borrow_mut() = Some(work_dir.to_path_buf());
            Ok(())
        })
        .expect_err("a leftover fails the step");
        let work_dir = seen.into_inner().unwrap();
        let message = error.to_string();
        assert!(
            message.contains("rocm-cli-main-test-left-abc123"),
            "{message}"
        );
        assert!(
            message.contains(&work_dir.display().to_string()),
            "{message}"
        );
        assert!(work_dir.is_dir(), "kept for inspection");
    }

    #[test]
    fn a_failed_run_is_reported_as_it_was_and_cleaned_up() {
        let parent = tempfile::tempdir().unwrap();
        let seen = RefCell::new(None);
        let error = run_in_fresh_work_dir(parent.path(), |work_dir| {
            fs::write(work_dir.join("partial"), b"").unwrap();
            *seen.borrow_mut() = Some(work_dir.to_path_buf());
            bail!("`cargo test` failed")
        })
        .expect_err("a failed run fails the step");
        assert_eq!(error.to_string(), "`cargo test` failed");
        assert!(!seen.into_inner().unwrap().exists());
    }

    #[test]
    fn two_runs_under_one_parent_get_their_own_work_dirs() {
        let parent = tempfile::tempdir().unwrap();
        let first = make_work_dir(parent.path()).unwrap();
        let second = make_work_dir(parent.path()).unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn a_long_list_of_leftovers_is_cut_short_and_counted() {
        let names: Vec<String> = (0..25).map(|i| format!("left-{i:02}")).collect();
        let report = leftover_report(Path::new("/w"), &names);
        assert!(report.contains("left 25 entries"), "{report}");
        assert!(report.contains("left-19"), "{report}");
        assert!(!report.contains("left-20"), "{report}");
        assert!(report.contains("... and 5 more"), "{report}");
    }

    /// The step parses the variable exactly as the tests do, refusals
    /// included, so a value every test binary would reject fails once, here.
    #[test]
    fn the_parent_is_parsed_as_the_tests_parse_it() {
        for value in [
            None,
            Some(OsString::new()),
            Some(OsString::from("relscratch")),
            Some(OsString::from("/tmp/rocm-pre-push-override")),
        ] {
            assert_eq!(
                work_dir_parent(value.clone()).map_err(|error| error.to_string()),
                rocm_core::test_work_dir_from(value).map_err(|error| error.to_string())
            );
        }
    }
}
