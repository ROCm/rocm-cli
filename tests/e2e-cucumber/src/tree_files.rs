// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The files under a folder, for a scenario asserting a command left none behind.
//!
//! [`files_under`] treats a missing folder as holding none, panics on any other
//! read failure rather than passing as empty, and counts a symlink as a file
//! without following it.

use std::path::{Path, PathBuf};

/// Every file under `dir`, found by walking its subfolders, for a scenario that
/// asserts a command left no file behind.
///
/// A folder that does not exist holds none. Any other failure to read one is a
/// panic, because a folder that could not be read has not been shown to be
/// empty. That includes a path that exists but cannot be listed: on Windows
/// `read_dir` can report a regular file as `NotFound`, so a `NotFound` counts as
/// absence only once `symlink_metadata` agrees the path is not there. A symlink
/// is reported as a file whether or not it points at a folder and is not
/// followed, so a link can neither hide what lies behind it nor send the walk
/// round a loop. A folder with nothing but empty subfolders holds no file.
///
/// This lists paths only. `tree_files` in `tests/e2e/lemonade_install_steps.rs`
/// is a different walk: it reads each file's bytes, follows links, and expects
/// the tree to be there.
#[must_use]
pub fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    collect_files(dir, &mut found);
    found
}

fn collect_files(dir: &Path, found: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            match dir.symlink_metadata() {
                Err(absent) if absent.kind() == std::io::ErrorKind::NotFound => return,
                Ok(_) => panic!(
                    "cannot read {}: {error}, though the path exists",
                    dir.display()
                ),
                Err(other) => panic!("cannot read {}: {other}", dir.display()),
            }
        }
        Err(error) => panic!("cannot read {}: {error}", dir.display()),
    };
    for entry in entries {
        let entry = entry
            .unwrap_or_else(|error| panic!("cannot read an entry of {}: {error}", dir.display()));
        let path = entry.path();
        let file_type = entry
            .file_type()
            .unwrap_or_else(|error| panic!("cannot read the type of {}: {error}", path.display()));
        if file_type.is_dir() {
            collect_files(&path, found);
        } else {
            found.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_folder_holds_no_file() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(files_under(&tmp.path().join("absent")).is_empty());
    }

    #[test]
    fn files_are_found_at_every_depth_and_empty_folders_are_not_files() {
        let tmp = tempfile::tempdir().unwrap();
        let nested = tmp.path().join("registry").join("deeper");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::create_dir_all(tmp.path().join("empty")).unwrap();
        std::fs::write(tmp.path().join("top.json"), "{}").unwrap();
        std::fs::write(nested.join("inner.json"), "{}").unwrap();
        let mut found = files_under(tmp.path());
        found.sort();
        assert_eq!(
            found,
            vec![nested.join("inner.json"), tmp.path().join("top.json")]
        );
    }

    /// A path that exists but cannot be listed is not a missing folder. A regular
    /// file stands in for one, because it fails the same way on every platform
    /// and for a user who can read everything, which a folder without
    /// permissions does not.
    #[test]
    #[should_panic(expected = "cannot read")]
    fn a_folder_that_cannot_be_read_is_not_taken_for_an_empty_one() {
        let tmp = tempfile::tempdir().unwrap();
        let not_a_folder = tmp.path().join("registry");
        std::fs::write(&not_a_folder, "{}").unwrap();
        let _ = files_under(&not_a_folder);
    }

    /// `read_dir` reports a link to nothing as `NotFound` although the path
    /// exists, which is the answer Windows gives for a regular file too, so this
    /// reaches the check that tells a missing folder from one that cannot be
    /// listed on a host where the file case fails earlier with another kind.
    #[cfg(unix)]
    #[test]
    #[should_panic(expected = "though the path exists")]
    fn a_path_that_exists_but_reads_as_not_found_is_not_a_missing_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let dangling = tmp.path().join("registry");
        std::os::unix::fs::symlink(tmp.path().join("nowhere"), &dangling).unwrap();
        let _ = files_under(&dangling);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_to_a_folder_is_one_file_and_is_not_followed() {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::write(real.join("inner.json"), "{}").unwrap();
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let mut found = files_under(tmp.path());
        found.sort();
        assert_eq!(found, vec![link, real.join("inner.json")]);
    }
}
