// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Size limit on the testing guide: `docs/testing.md` and every page under
//! `docs/testing/`.
//!
//! The guide is contributor guidance: how to write, run and check a test. It
//! once grew to about 7,900 lines, most of it per-feature descriptions that
//! restated the feature files, and a reader who opened it for one rule had to
//! page through all of them. A feature's description now lives beside its
//! scenarios (the comment block of its `.feature` file) or its tests (the test
//! module's comments), so the guide has no reason to grow past a few short
//! pages. This test holds each page to [`MAX_LINES`] and [`MAX_BYTES`] (about
//! 4k tokens), so a change that would take a page over fails before it can
//! merge, and says where the extra text belongs instead.
//!
//! Each page is limited on its own rather than the guide as a whole, because
//! what costs a reader is the page they have to read through. A new page under
//! `docs/testing/` is covered without being listed. `cfg(test)` only, like the
//! source-scan contracts in this crate; `docs/` is in the `rust` category of
//! the `changes` job and selects `xtask` (`CROSS_CRATE_READS` in
//! `cross_crate_reads.rs`), so a pull request that edits only the guide runs it.

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    /// The most lines a page of the guide may have.
    const MAX_LINES: usize = 250;

    /// The most bytes a page of the guide may have, about 4k tokens. Lines
    /// alone would let a page grow by lengthening its paragraphs.
    const MAX_BYTES: usize = 16_000;

    fn repo_root() -> PathBuf {
        // CARGO_MANIFEST_DIR is the xtask/ crate dir; its parent is the repo
        // root (same idiom as workflow_contract::repo_root).
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    /// `docs/testing.md` and every `.md` file under `docs/testing/`, as
    /// root-relative `/` paths, sorted.
    fn guide_pages(root: &Path) -> Vec<String> {
        let mut pages = vec!["docs/testing.md".to_string()];
        let mut stack = vec![root.join("docs").join("testing")];
        while let Some(dir) = stack.pop() {
            let entries = std::fs::read_dir(&dir)
                .unwrap_or_else(|error| panic!("read {}: {error}", dir.display()));
            for entry in entries {
                let path = entry.expect("read a directory entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "md") {
                    let relative = path.strip_prefix(root).expect("a path under the root");
                    pages.push(relative.to_string_lossy().replace('\\', "/"));
                }
            }
        }
        pages.sort();
        pages
    }

    /// The pages over a limit, each with its size, for the failure message.
    fn over_the_limit(root: &Path, pages: &[String]) -> Vec<String> {
        pages
            .iter()
            .filter_map(|page| {
                let text = std::fs::read_to_string(root.join(page))
                    .unwrap_or_else(|error| panic!("read {page}: {error}"));
                let lines = text.lines().count();
                let bytes = text.len();
                (lines > MAX_LINES || bytes > MAX_BYTES)
                    .then(|| format!("{page}: {lines} lines, {bytes} bytes"))
            })
            .collect()
    }

    #[test]
    fn every_page_of_the_testing_guide_is_within_its_size_limit() {
        let root = repo_root();
        let pages = guide_pages(&root);
        assert!(
            pages.len() > 1,
            "the guide's pages under docs/testing/ were not found: {pages:?}"
        );
        let over = over_the_limit(&root, &pages);
        assert!(
            over.is_empty(),
            "a page of the testing guide is over its limit of {MAX_LINES} lines and \
             {MAX_BYTES} bytes:\n  {}\n\
             The guide holds contributor guidance only. A description of one feature's \
             behaviour or tests goes beside them: the comment block of its .feature \
             file, or the comments of its test module (docs/testing.md, \"Where a \
             feature's description lives\"). Guidance that has outgrown its page \
             becomes a new page under docs/testing/, linked from docs/testing.md.",
            over.join("\n  ")
        );
    }

    #[test]
    fn a_page_over_either_limit_is_reported_with_its_size() {
        let dir = tempfile::tempdir().expect("create a scratch dir");
        let root = dir.path();
        std::fs::create_dir_all(root.join("docs/testing/nested"))
            .expect("create docs/testing/nested");
        // Exactly at each limit is within it; one over either is not.
        let short = "line\n".repeat(MAX_LINES);
        let at_bytes = format!("{}\n", "x".repeat(MAX_BYTES - 1));
        let long_lines = "line\n".repeat(MAX_LINES + 1);
        let wide = format!("{}\n", "x".repeat(MAX_BYTES));
        std::fs::write(root.join("docs/testing.md"), &short).expect("write");
        std::fs::write(root.join("docs/testing/at-limit.md"), &at_bytes).expect("write");
        std::fs::write(root.join("docs/testing/long.md"), &long_lines).expect("write");
        std::fs::write(root.join("docs/testing/wide.md"), &wide).expect("write");
        std::fs::write(root.join("docs/testing/nested/deep.md"), &long_lines).expect("write");
        std::fs::write(root.join("docs/testing/notes.txt"), &long_lines).expect("write");
        let pages = guide_pages(root);
        assert_eq!(
            pages,
            [
                "docs/testing.md",
                "docs/testing/at-limit.md",
                "docs/testing/long.md",
                "docs/testing/nested/deep.md",
                "docs/testing/wide.md"
            ]
        );
        let long = format!("{} lines, {} bytes", MAX_LINES + 1, long_lines.len());
        assert_eq!(
            over_the_limit(root, &pages),
            [
                format!("docs/testing/long.md: {long}"),
                format!("docs/testing/nested/deep.md: {long}"),
                format!("docs/testing/wide.md: 1 lines, {} bytes", wide.len()),
            ]
        );
    }
}
