// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The one scan of the feature folder.
//!
//! Every check that reads the feature files takes them from here, so they cover
//! the same set of files, and a feature may sit in a subfolder of `features/`
//! without any of them going blind to it or disagreeing with the others.

use std::path::{Path, PathBuf};

/// Every `.feature` file under `dir`, at any depth, sorted by path.
///
/// A file counts by [`Path::extension`], not by a `.feature` suffix: a file named
/// exactly `.feature` has no extension and is not one.
///
/// # Panics
///
/// When `dir` cannot be read, when a symbolic link sits anywhere under it (it is
/// neither followed, which could loop or leave the folder, nor skipped, which
/// would hide a feature from every check), or when it holds no feature file
/// anywhere: a scan that found nothing would let every check built on it pass
/// without checking.
#[must_use]
pub fn feature_files_under(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("cannot read the features folder {}: {e}", dir.display()))
        {
            let entry = entry.expect("unreadable features folder entry");
            let path = entry.path();
            let kind = entry
                .file_type()
                .expect("unreadable features folder entry type");
            assert!(
                !kind.is_symlink(),
                "{} is a symbolic link; the features folder holds real files and folders only",
                path.display()
            );
            if kind.is_dir() {
                walk(&path, found);
            } else if path.extension().is_some_and(|ext| ext == "feature") {
                found.push(path);
            }
        }
    }

    let mut found = Vec::new();
    walk(dir, &mut found);
    assert!(
        !found.is_empty(),
        "found no .feature files in {}",
        dir.display()
    );
    found.sort();
    found
}

/// The feature files under `dir`, each named by its path below it.
///
/// The parts are joined with `/` on every platform: `a.feature` for a file
/// directly in `dir`, `folder/b.feature` for one in a subfolder. This is the form
/// a list of features is kept in.
///
/// # Panics
///
/// As [`feature_files_under`].
#[must_use]
pub fn feature_names_under(dir: &Path) -> Vec<String> {
    feature_files_under(dir)
        .iter()
        .map(|path| {
            path.strip_prefix(dir)
                .expect("a scanned file is under the folder scanned")
                .components()
                .map(|part| part.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect()
}

/// [`feature_files_under`] for the suite's own `features/` folder.
#[must_use]
pub fn feature_files() -> Vec<PathBuf> {
    feature_files_under(&features_dir())
}

/// The suite's `features/` folder.
#[must_use]
pub fn features_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("features")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, relative: &str) {
        let path = dir.join(relative);
        std::fs::create_dir_all(path.parent().expect("a file has a parent")).unwrap();
        std::fs::write(path, "Feature: x\n").unwrap();
    }

    #[test]
    fn the_scan_takes_the_feature_files_it_finds_in_path_order() {
        let dir = tempfile::tempdir().expect("no temp dir");
        write(dir.path(), "b.feature");
        write(dir.path(), "a.feature");
        write(dir.path(), "notes.md");
        // No extension, so the scan does not take it.
        write(dir.path(), ".feature");
        let found = feature_files_under(dir.path());
        assert_eq!(
            found,
            [dir.path().join("a.feature"), dir.path().join("b.feature")]
        );
    }

    #[test]
    fn the_scan_descends_into_subfolders_at_any_depth() {
        let dir = tempfile::tempdir().expect("no temp dir");
        write(dir.path(), "top.feature");
        write(dir.path(), "recipe/serve.feature");
        write(dir.path(), "recipe/deep/er/more.feature");
        write(dir.path(), "recipe/readme.md");
        let found = feature_files_under(dir.path());
        assert_eq!(
            found,
            [
                dir.path().join("recipe/deep/er/more.feature"),
                dir.path().join("recipe/serve.feature"),
                dir.path().join("top.feature"),
            ]
        );
    }

    #[test]
    fn a_feature_is_named_by_its_path_below_the_folder() {
        let dir = tempfile::tempdir().expect("no temp dir");
        write(dir.path(), "top.feature");
        write(dir.path(), "recipe/deep/serve.feature");
        assert_eq!(
            feature_names_under(dir.path()),
            ["recipe/deep/serve.feature", "top.feature"]
        );
    }

    #[cfg(unix)]
    #[test]
    #[should_panic(expected = "is a symbolic link")]
    fn the_scan_refuses_a_symbolic_link_instead_of_skipping_it() {
        let dir = tempfile::tempdir().expect("no temp dir");
        write(dir.path(), "real/serve.feature");
        std::os::unix::fs::symlink(dir.path().join("real"), dir.path().join("linked"))
            .expect("no symlink");
        let _ = feature_files_under(dir.path());
    }

    #[test]
    #[should_panic(expected = "found no .feature files")]
    fn the_scan_refuses_a_folder_with_no_feature_files() {
        // A non-`.feature` file on purpose: what is refused is an empty result,
        // not only an empty folder. A subfolder holding none is no better.
        let dir = tempfile::tempdir().expect("no temp dir");
        write(dir.path(), "notes.md");
        write(dir.path(), "empty/notes.md");
        let _ = feature_files_under(dir.path());
    }
}
