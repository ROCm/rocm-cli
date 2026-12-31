// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask deps diff`: a Markdown table of every version that changed in
//! the runtime locks since a git revision. The update workflow uses it as the
//! body of the pull request it opens.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};

use super::mise_lock::{self, MISE_LOCK};
use super::profiles::{LOCK_DIR, Profiles, normalize_name, slash_path};
use super::pylock::{self, PyLock};

/// The whole summary when nothing moved. `scripts/validate_runtime_update.py`
/// accepts exactly this, and `the_summary_passes_the_update_validator` ties
/// the two together.
pub(crate) const NO_CHANGES: &str = "No runtime versions changed.";

/// `(lock, package) -> version`.
type Versions = BTreeMap<(String, String), String>;

pub(crate) fn run(base: &str) -> Result<()> {
    let root = crate::paths::workspace_root()?;
    print!("{}", summary(&root, base)?);
    Ok(())
}

/// The table of versions changed in `root`'s runtime locks since `base`.
fn summary(root: &Path, base: &str) -> Result<String> {
    let profiles = Profiles::load(root)?;
    let base = resolve_commit(root, base)?;
    // The locks the profiles produce now, plus any the base had: a profile
    // or OS the change removes must show up as removed, not drop out.
    let mut lock_files = std::collections::BTreeSet::from([MISE_LOCK.to_owned()]);
    lock_files.extend(
        profiles
            .targets()
            .map(|(name, _, os, _)| slash_path(&Profiles::lock_path(name, os))),
    );
    lock_files.extend(files_at(root, &base, LOCK_DIR)?);

    let mut before = Versions::new();
    let mut after = Versions::new();
    for file in &lock_files {
        if let Some(text) = file_at(root, &base, file)? {
            collect(file, &text, &mut before)?;
        }
        if let Some(text) = file_now(root, file)? {
            collect(file, &text, &mut after)?;
        }
    }
    Ok(render(&before, &after))
}

/// The files directly under `dir` at `commit` (none if it has no such dir).
/// The lock directory holds nothing but locks (`deps check` refuses anything
/// else), so every file there is read as one.
fn files_at(root: &Path, commit: &str, dir: &str) -> Result<Vec<String>> {
    let output = git(
        root,
        &["ls-tree", "--name-only", commit, "--", &format!("{dir}/")],
    )?;
    ensure!(
        output.status.success(),
        "git ls-tree {commit} {dir} failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|path| {
            // The file name is rendered in the table, like the values
            // `collect` checks. git quotes a name with unusual characters, and
            // a quote is not plain either.
            let name = path.rsplit('/').next().unwrap_or(path);
            ensure!(
                mise_lock::is_plain_segment(name),
                "{commit} has {path:?}, which is not a lock file name"
            );
            Ok(path.to_owned())
        })
        .collect()
}

fn git(root: &Path, args: &[&str]) -> Result<std::process::Output> {
    Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .context("failed to run git")
}

/// The commit `base` names. A revision that does not resolve is an error,
/// never "nothing was there": that would list every locked version as new.
fn resolve_commit(root: &Path, base: &str) -> Result<String> {
    let output = git(
        root,
        &[
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("{base}^{{commit}}"),
        ],
    )?;
    ensure!(output.status.success(), "{base:?} does not name a commit");
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// `file` as it was at `commit`, or `None` when `commit` has no such path.
/// Any other git failure is an error. `commit` must already be verified with
/// [`resolve_commit`]: git reports a well-formed id that names no commit with
/// the same "does not exist in" message as a missing path.
fn file_at(root: &Path, commit: &str, file: &str) -> Result<Option<String>> {
    let output = Command::new("git")
        .current_dir(root)
        .env("LC_ALL", "C")
        .args(["show", &format!("{commit}:{file}")])
        .output()
        .context("failed to run git")?;
    if output.status.success() {
        return Ok(Some(String::from_utf8_lossy(&output.stdout).into_owned()));
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    if is_missing_path(&stderr) {
        return Ok(None);
    }
    bail!("git show {commit}:{file} failed: {}", stderr.trim())
}

/// Whether `git show <rev>:<path>` failed only because `<rev>` has no `<path>`.
fn is_missing_path(stderr: &str) -> bool {
    stderr.contains("does not exist in") || stderr.contains("exists on disk, but not in")
}

/// `file` in the working tree, or `None` when it does not exist there (a lock
/// the change removes). Any other read failure is an error.
fn file_now(root: &Path, file: &str) -> Result<Option<String>> {
    match std::fs::read_to_string(root.join(file)) {
        Ok(text) => Ok(Some(text)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("failed to read {file}")),
    }
}

/// Read one lock's versions. A lock that does not parse is an error: reading
/// it as empty would report every package in it as added or removed.
fn collect(file: &str, text: &str, into: &mut Versions) -> Result<()> {
    if file == MISE_LOCK {
        // One row per platform, with the digest's first characters after the
        // version, so a digest swapped at an unchanged version still shows up
        // in the table the update pull request is opened with. A URL changed
        // at the same digest does not; `deps check` binds the URL instead.
        for (name, tool) in
            mise_lock::parse_lock(text).with_context(|| format!("invalid {file}"))?
        {
            for (platform, asset) in &tool.platforms {
                // As for Python rows, the table does not rely on `deps check`
                // having run: the same rules are applied here, so the name,
                // platform, version and digest rendered are plain segments or
                // hex.
                let problems = mise_lock::row_problems(&name, &tool.version, platform, asset);
                if !problems.is_empty() {
                    bail!("{file}: {}", problems.join("; "));
                }
                // `row_problems` refused anything but 64 hex digits.
                let digest = &asset.sha256[..12];
                into.insert(
                    (file.to_owned(), format!("{name}/{platform}")),
                    format!("{}-{digest}", tool.version),
                );
            }
        }
    } else {
        for package in PyLock::parse(text)
            .with_context(|| format!("invalid {file}"))?
            .packages
        {
            // `deps check` refuses all of these. The table is built without
            // relying on it having run: it must not hide a package by
            // dropping its row or keeping one of two, render a name or
            // version that breaks the Markdown, or show a source its digest
            // does not cover as unchanged.
            if !pylock::is_valid_name(&package.name) {
                bail!("{file}: {:?} is not a valid package name", package.name);
            }
            let sources = package.unchecked_sources();
            if !sources.is_empty() {
                bail!(
                    "{file}: {} is locked from its `{}` source, which deps check refuses",
                    package.name,
                    sources.join("` and `")
                );
            }
            let Some(version) = package.version.as_deref() else {
                bail!("{file}: {} is locked without a version", package.name);
            };
            if !pylock::is_valid_version(version) {
                bail!(
                    "{file}: {}: {version:?} is not a valid version",
                    package.name
                );
            }
            // As for binaries: a re-spun artifact at an unchanged version
            // changes the cell, so the update's table shows it. One without a
            // digest could change unseen.
            let Some(digest) = artifacts_digest(&package) else {
                bail!(
                    "{file}: {} is locked without a sha256 for every artifact",
                    package.name
                );
            };
            let key = (file.to_owned(), normalize_name(&package.name));
            if into.insert(key, format!("{version}-{digest}")).is_some() {
                bail!("{file}: {} is locked more than once", package.name);
            }
        }
    }
    Ok(())
}

/// The first 12 hex digits of a SHA-256 over every artifact's sha256, in a
/// fixed order; `None` for a package with no artifact, or one without a sha256.
fn artifacts_digest(package: &pylock::Package) -> Option<String> {
    let mut hashes = package
        .artifacts()
        .map(|artifact| {
            let sha256 = artifact.hashes.get("sha256")?;
            mise_lock::is_sha256_hex(sha256).then_some(sha256.as_str())
        })
        .collect::<Option<Vec<_>>>()?;
    if hashes.is_empty() {
        return None;
    }
    hashes.sort_unstable();
    let digest = rocm_core::crypto::sha256_hex(hashes.join("\n"));
    Some(digest[..12].to_string())
}

fn render(before: &Versions, after: &Versions) -> String {
    let mut rows = Vec::new();
    let keys: std::collections::BTreeSet<_> = before.keys().chain(after.keys()).collect();
    for key in keys {
        let old = before.get(key).map_or("—", String::as_str);
        let new = after.get(key).map_or("—", String::as_str);
        if old != new {
            let lock = key.0.rsplit('/').next().unwrap_or(&key.0);
            rows.push(format!("| `{lock}` | `{}` | {old} | {new} |", key.1));
        }
    }
    if rows.is_empty() {
        return format!("{NO_CHANGES}\n");
    }
    format!(
        "| Lock | Package | Before | After |\n|---|---|---|---|\n{}\n",
        rows.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn versions(rows: &[(&str, &str, &str)]) -> Versions {
        rows.iter()
            .map(|(lock, name, version)| {
                (
                    ((*lock).to_owned(), (*name).to_owned()),
                    (*version).to_owned(),
                )
            })
            .collect()
    }

    #[test]
    fn only_changed_added_and_removed_versions_are_listed() {
        let before = versions(&[
            ("runtimes/mise.lock", "uv", "0.13.6"),
            (
                "runtimes/locks/pylock.p-linux.toml",
                "torch",
                "2.13.0+rocm10.1.0",
            ),
            ("runtimes/locks/pylock.p-linux.toml", "gone", "1.0"),
        ]);
        let after = versions(&[
            ("runtimes/mise.lock", "uv", "0.13.7"),
            (
                "runtimes/locks/pylock.p-linux.toml",
                "torch",
                "2.13.0+rocm10.1.0",
            ),
            ("runtimes/locks/pylock.p-linux.toml", "new", "2.0"),
        ]);
        let table = render(&before, &after);
        assert!(
            table.contains("| `mise.lock` | `uv` | 0.13.6 | 0.13.7 |"),
            "{table}"
        );
        assert!(
            table.contains("| `pylock.p-linux.toml` | `gone` | 1.0 | — |"),
            "{table}"
        );
        assert!(
            table.contains("| `pylock.p-linux.toml` | `new` | — | 2.0 |"),
            "{table}"
        );
        assert!(!table.contains("torch"), "{table}");
    }

    #[test]
    fn no_change_says_so() {
        let same = versions(&[("runtimes/mise.lock", "uv", "0.13.6")]);
        assert_eq!(render(&same, &same), format!("{NO_CHANGES}\n"));
    }

    fn git_repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let run = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(dir.path())
                .args(args)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?}");
        };
        run(&["init", "-q"]);
        run(&["config", "user.email", "t@example.invalid"]);
        run(&["config", "user.name", "t"]);
        run(&["config", "commit.gpgsign", "false"]);
        std::fs::write(dir.path().join("a.toml"), "one\n").unwrap();
        run(&["add", "a.toml"]);
        run(&["commit", "-q", "-m", "a"]);
        dir
    }

    #[test]
    fn a_revision_that_does_not_resolve_is_an_error() {
        let repo = git_repo();
        assert!(resolve_commit(repo.path(), "no-such-rev").is_err());
        assert!(resolve_commit(repo.path(), "HEAD").is_ok());
    }

    #[test]
    fn a_path_missing_at_the_revision_is_none_and_a_present_one_is_read() {
        let repo = git_repo();
        let head = resolve_commit(repo.path(), "HEAD").unwrap();
        assert_eq!(
            file_at(repo.path(), &head, "a.toml").unwrap().as_deref(),
            Some("one\n")
        );
        assert_eq!(file_at(repo.path(), &head, "missing.toml").unwrap(), None);
    }

    #[test]
    fn mise_lock_versions_are_collected_per_tool() {
        let sum = "0123456789abcdef".repeat(4);
        let text = format!(
            "lockfile_version = 3\n\n[[tools.\"aqua:astral-sh/uv\"]]\nversion = \"0.13.6\"\nbackend = \"aqua:astral-sh/uv\"\n\n\
             [tools.\"aqua:astral-sh/uv\".\"platforms.linux-x64\"]\nchecksum = \"sha256:{sum}\"\nurl = \"https://x/uv.tar.gz\"\n"
        );
        let mut versions = Versions::new();
        collect(MISE_LOCK, &text, &mut versions).unwrap();
        assert_eq!(
            versions[&(
                MISE_LOCK.to_owned(),
                "aqua:astral-sh/uv/linux-x64".to_owned()
            )],
            "0.13.6-0123456789ab"
        );
    }

    #[test]
    fn a_git_failure_other_than_a_missing_path_is_an_error() {
        let repo = git_repo();
        let err = file_at(repo.path(), "no-such-rev", "a.toml").unwrap_err();
        assert!(format!("{err:#}").contains("git show"), "{err:#}");
        assert!(is_missing_path("fatal: path 'x' does not exist in 'HEAD'"));
        assert!(is_missing_path(
            "fatal: path 'x' exists on disk, but not in 'HEAD'"
        ));
        assert!(!is_missing_path("fatal: invalid object name 'nope'."));
    }

    #[test]
    fn a_lock_that_does_not_parse_is_an_error() {
        let mut versions = Versions::new();
        assert!(collect(MISE_LOCK, "not = [toml", &mut versions).is_err());
        assert!(
            collect(
                "runtimes/locks/pylock.p-linux.toml",
                "lock-version = \"9\"",
                &mut versions
            )
            .is_err()
        );
    }

    #[test]
    fn a_lock_missing_from_the_working_tree_is_none() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(file_now(dir.path(), "gone.toml").unwrap(), None);
        std::fs::write(dir.path().join("here.toml"), "x").unwrap();
        assert_eq!(
            file_now(dir.path(), "here.toml").unwrap().as_deref(),
            Some("x")
        );
    }

    /// The table `deps diff` prints is the pull request body the update
    /// workflow opens, and `scripts/validate_runtime_update.py` refuses any
    /// other shape; this runs real output through the real validator.
    #[test]
    #[cfg(unix)]
    fn the_summary_passes_the_update_validator() {
        if !crate::workflow_contract::tests::tool_available_or_skip(
            "python3",
            "the_summary_passes_the_update_validator",
        ) {
            return;
        }
        let root = crate::paths::workspace_root().unwrap();
        let before = BTreeMap::from([
            (
                (
                    "runtimes/mise.lock".to_owned(),
                    "github:lemonade-sdk/lemonade/linux-x64".to_owned(),
                ),
                "11.5.1-bdfd3c3e5d6e".to_owned(),
            ),
            (
                (
                    "runtimes/locks/pylock.sdk-rocm10-1-linux.toml".to_owned(),
                    "torch".to_owned(),
                ),
                "2.13.0+rocm10.1.0".to_owned(),
            ),
            (
                (
                    "runtimes/locks/pylock.sdk-rocm10-1-linux.toml".to_owned(),
                    "gone".to_owned(),
                ),
                "1.0".to_owned(),
            ),
        ]);
        let after = BTreeMap::from([
            (
                (
                    "runtimes/mise.lock".to_owned(),
                    "github:lemonade-sdk/lemonade/linux-x64".to_owned(),
                ),
                "2026.43.3-0123456789ab".to_owned(),
            ),
            (
                (
                    "runtimes/locks/pylock.sdk-rocm10-1-linux.toml".to_owned(),
                    "torch".to_owned(),
                ),
                "2.13.1+rocm10.1.0".to_owned(),
            ),
            (
                (
                    "runtimes/locks/pylock.sdk-rocm10-1-linux.toml".to_owned(),
                    "new".to_owned(),
                ),
                "2.0.post1".to_owned(),
            ),
        ]);
        for summary in [render(&before, &after), render(&before, &before)] {
            let dir = tempfile::tempdir().unwrap();
            let artifact = dir.path().join("update");
            std::fs::create_dir_all(artifact.join("locks")).unwrap();
            std::fs::copy(root.join("runtimes/mise.toml"), artifact.join("mise.toml")).unwrap();
            std::fs::write(artifact.join("mise.lock"), "lockfile_version = 3\n").unwrap();
            std::fs::write(artifact.join("locks/pylock.sdk-rocm10-1-linux.toml"), "").unwrap();
            std::fs::write(artifact.join("summary.md"), &summary).unwrap();
            let output = Command::new("python3")
                .arg("-I")
                .arg(root.join("scripts/validate_runtime_update.py"))
                .arg(&artifact)
                .arg(root.join("runtimes/mise.toml"))
                .output()
                .expect("python3 must be on PATH");
            assert!(
                output.status.success(),
                "validator refused deps diff output:\n{summary}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    #[test]
    fn a_well_formed_id_that_names_no_commit_is_an_error() {
        let repo = git_repo();
        assert!(resolve_commit(repo.path(), "0123456789abcdef0123456789abcdef01234567").is_err());
    }

    /// A repository holding the committed runtime files, with the Lemonade pin
    /// then bumped in the working tree only.
    fn runtimes_repo() -> tempfile::TempDir {
        let source = crate::paths::workspace_root().unwrap();
        let repo = git_repo();
        let runtimes = repo.path().join("runtimes");
        std::fs::create_dir_all(&runtimes).unwrap();
        for file in ["profiles.toml", "mise.lock"] {
            std::fs::copy(source.join("runtimes").join(file), runtimes.join(file)).unwrap();
        }
        let git = |args: &[&str]| {
            assert!(
                Command::new("git")
                    .current_dir(repo.path())
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        };
        git(&["add", "runtimes"]);
        git(&["commit", "-q", "-m", "runtimes"]);
        let lock = std::fs::read_to_string(runtimes.join("mise.lock")).unwrap();
        let version = format!("version = \"{}\"", rocm_deps_version(&lock));
        std::fs::write(
            runtimes.join("mise.lock"),
            lock.replace(&version, "version = \"9.9.9\""),
        )
        .unwrap();
        repo
    }

    fn rocm_deps_version(lock: &str) -> String {
        mise_lock::parse_lock(lock).unwrap()["github:lemonade-sdk/lemonade"]
            .version
            .clone()
    }

    #[test]
    fn the_summary_lists_the_binary_bump_made_since_the_base() {
        let repo = runtimes_repo();
        let table = summary(repo.path(), "HEAD").unwrap();
        assert!(
            table.contains("| `mise.lock` | `github:lemonade-sdk/lemonade/linux-x64` |"),
            "{table}"
        );
        assert!(table.contains("| 9.9.9-"), "{table}");
    }

    /// A Python lock holding one package with one hashed wheel.
    fn one_package_lock(name: &str, version: &str) -> String {
        format!(
            "lock-version = \"1.0\"\n\n[[packages]]\nname = \"{name}\"\nversion = \"{version}\"\n\
             wheels = [{{ url = \"https://files.pythonhosted.org/n.whl\", hashes = {{ sha256 = \"{}\" }} }}]\n",
            "a".repeat(64)
        )
    }

    /// Without a sha256 for every artifact the cell could not show a swapped
    /// one, so such a lock is an error rather than a row that reads as no
    /// change.
    #[test]
    fn an_artifact_without_a_digest_is_an_error() {
        let file = "runtimes/locks/pylock.p-linux.toml";
        let good = one_package_lock("numpy", "2.3.0");
        let hash = format!("sha256 = \"{}\"", "a".repeat(64));
        let wheels = good.lines().last().unwrap();
        for text in [
            good.replace(&hash, "md5 = \"x\""),
            good.replace(&hash, "sha256 = \"abc\""),
            // One hashed artifact does not cover another without a hash.
            good.replace(
                wheels,
                &format!(
                    "{wheels}\nsdist = {{ url = \"https://files.pythonhosted.org/n.tar.gz\" }}"
                ),
            ),
            good.replace(wheels, ""),
        ] {
            assert_ne!(text, good);
            let err = collect(file, &text, &mut Versions::new()).unwrap_err();
            assert_eq!(
                format!("{err:#}"),
                format!("{file}: numpy is locked without a sha256 for every artifact")
            );
        }
    }

    /// The lock's file name is a cell of the table too.
    #[test]
    #[cfg_attr(windows, ignore = "Windows refuses these file names; covered on Linux")]
    fn a_lock_file_name_that_would_break_the_table_is_an_error() {
        for name in ["pylock.a|b.toml", "pylock.`x`.toml", "pylock.a b.toml"] {
            let repo = runtimes_repo();
            let locks = repo.path().join("runtimes/locks");
            std::fs::create_dir_all(&locks).unwrap();
            std::fs::write(locks.join(name), one_package_lock("a", "1.0")).unwrap();
            for args in [
                ["add", "runtimes/locks"].as_slice(),
                &["commit", "-q", "-m", "odd"],
            ] {
                let status = Command::new("git")
                    .current_dir(repo.path())
                    .args(args)
                    .status()
                    .unwrap();
                assert!(status.success());
            }
            let err = summary(repo.path(), "HEAD").unwrap_err();
            assert!(
                format!("{err:#}").contains("is not a lock file name"),
                "{name}: {err:#}"
            );
        }
    }

    /// A lock the change adds (the base has no lock directory at all) is read
    /// from the profiles, so its packages show as added.
    #[test]
    fn a_lock_added_since_the_base_is_listed_as_added() {
        let repo = runtimes_repo();
        let locks = repo.path().join("runtimes/locks");
        std::fs::create_dir_all(&locks).unwrap();
        std::fs::write(
            locks.join("pylock.sdk-rocm10-1-linux.toml"),
            one_package_lock("Torch_Audio", "2.11.0.2"),
        )
        .unwrap();
        let table = summary(repo.path(), "HEAD").unwrap();
        assert!(
            table.contains("| `pylock.sdk-rocm10-1-linux.toml` | `torch-audio` | — | 2.11.0.2-"),
            "{table}"
        );
    }

    /// A wheel swapped at an unchanged version is a changed row.
    #[test]
    fn an_artifact_swapped_at_the_same_version_is_listed() {
        let lock = |sum: &str| {
            format!(
                "lock-version = \"1.0\"\n\n[[packages]]\nname = \"numpy\"\nversion = \"2.3.0\"\n\
                 wheels = [{{ url = \"https://files.pythonhosted.org/n.whl\", hashes = {{ sha256 = \"{sum}\" }} }}]\n"
            )
        };
        let mut before = Versions::new();
        let mut after = Versions::new();
        let file = "runtimes/locks/pylock.p-linux.toml";
        collect(file, &lock(&"a".repeat(64)), &mut before).unwrap();
        collect(file, &lock(&"b".repeat(64)), &mut after).unwrap();
        let table = render(&before, &after);
        let old = &before[&(file.to_owned(), "numpy".to_owned())];
        let new = &after[&(file.to_owned(), "numpy".to_owned())];
        assert!(old.starts_with("2.3.0-") && new.starts_with("2.3.0-") && old != new);
        // A 12-hex-digit digest after the version.
        let digest = old.strip_prefix("2.3.0-").unwrap();
        assert!(
            digest.len() == 12 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "{old}"
        );
        assert!(
            table.contains(&format!(
                "| `pylock.p-linux.toml` | `numpy` | {old} | {new} |"
            )),
            "{table}"
        );
        // The same artifact again is not a change.
        let mut again = Versions::new();
        collect(file, &lock(&"a".repeat(64)), &mut again).unwrap();
        assert_eq!(render(&before, &again), format!("{NO_CHANGES}\n"));
    }

    #[test]
    fn an_sdist_only_package_carries_its_digest_and_wheel_order_does_not_matter() {
        let sdist = |sum: &str| {
            format!(
                "lock-version = \"1.0\"\n\n[[packages]]\nname = \"rocm\"\nversion = \"10.1.0\"\n\
                 sdist = {{ url = \"https://stable.repo.amd.com/rocm.tar.gz\", hashes = {{ sha256 = \"{sum}\" }} }}\n"
            )
        };
        let file = "runtimes/locks/pylock.p-linux.toml";
        let cell = |text: &str, package: &str| {
            let mut into = Versions::new();
            collect(file, text, &mut into).unwrap();
            into[&(file.to_owned(), package.to_owned())].clone()
        };
        let a = cell(&sdist(&"a".repeat(64)), "rocm");
        assert!(a.starts_with("10.1.0-"), "{a}");
        assert_ne!(a, cell(&sdist(&"b".repeat(64)), "rocm"));

        let wheels = |first: &str, second: &str| {
            format!(
                "lock-version = \"1.0\"\n\n[[packages]]\nname = \"numpy\"\nversion = \"2.3.0\"\n\
                 wheels = [{{ url = \"https://files.pythonhosted.org/1.whl\", hashes = {{ sha256 = \"{first}\" }} }}, \
                 {{ url = \"https://files.pythonhosted.org/2.whl\", hashes = {{ sha256 = \"{second}\" }} }}]\n"
            )
        };
        let (x, y) = ("c".repeat(64), "d".repeat(64));
        assert_eq!(
            cell(&wheels(&x, &y), "numpy"),
            cell(&wheels(&y, &x), "numpy")
        );
    }

    /// What `deps check` refuses, the table must not paper over: a package
    /// with no version, or one locked twice, is an error rather than a row
    /// that is missing or shows only one of the two.
    #[test]
    fn a_package_without_a_version_or_locked_twice_is_an_error() {
        let file = "runtimes/locks/pylock.p-linux.toml";
        let entry = |version: &str| {
            format!(
                "[[packages]]\nname = \"numpy\"\n{version}wheels = [{{ url = \"https://files.pythonhosted.org/n.whl\", hashes = {{ sha256 = \"{}\" }} }}]\n",
                "a".repeat(64)
            )
        };
        let versionless = format!("lock-version = \"1.0\"\n\n{}", entry(""));
        let twice = format!(
            "lock-version = \"1.0\"\n\n{}\n{}",
            entry("version = \"2.3.0\"\n"),
            entry("version = \"2.4.0\"\n")
        );
        for (expected, text) in [
            ("numpy is locked without a version", versionless),
            ("numpy is locked more than once", twice),
        ] {
            let err = collect(file, &text, &mut Versions::new()).unwrap_err();
            assert_eq!(format!("{err:#}"), format!("{file}: {expected}"));
        }
    }

    /// A binary row is rendered only once the asset passes the same rules as
    /// `deps check`, so nothing in it can break the Markdown table.
    #[test]
    fn a_binary_row_passes_the_lock_rules_before_it_is_rendered() {
        let lock = |name: &str, version: &str, platform: &str, sum: &str| {
            let repo = name.split_once(':').map_or(name, |(_, repo)| repo);
            format!(
                "lockfile_version = 3\n\n[[tools.{name:?}]]\nversion = {version:?}\nbackend = {name:?}\n\n\
                 [tools.{name:?}.\"platforms.{platform}\"]\nchecksum = \"sha256:{sum}\"\n\
                 url = \"https://github.com/{repo}/releases/download/{version}/t-linux-x64.tar.gz\"\n"
            )
        };
        let hex = "0123456789abcdef".repeat(4);
        // Every character a plain segment allows, in the name and the version.
        let mut into = Versions::new();
        collect(
            MISE_LOCK,
            &lock("github:o.a/t_b-c", "1.2.3+rocm_1-x", "linux-x64", &hex),
            &mut into,
        )
        .unwrap();
        assert_eq!(
            into.into_iter().collect::<Vec<_>>(),
            [(
                (
                    MISE_LOCK.to_owned(),
                    "github:o.a/t_b-c/linux-x64".to_owned()
                ),
                "1.2.3+rocm_1-x-0123456789ab".to_owned()
            )]
        );
        for (refused, text) in [
            (
                "is not a release tag",
                lock("github:o/t", "1|2", "linux-x64", &hex),
            ),
            (
                "is not a `github:` or `aqua:` owner/repo",
                lock("github:o/t|x", "1.2.3", "linux-x64", &hex),
            ),
            (
                "is not a platform name",
                lock("github:o/t", "1.2.3", "linux|x64", &hex),
            ),
            (
                "checksum is not a sha256 hex digest",
                lock("github:o/t", "1.2.3", "linux-x64", "aaaa|`[x](h"),
            ),
            (
                "checksum is not a sha256 hex digest",
                lock("github:o/t", "1.2.3", "linux-x64", ""),
            ),
            (
                "checksum is not a sha256 hex digest",
                lock("github:o/t", "1.2.3", "linux-x64", &hex.to_uppercase()),
            ),
            (
                "checksum is not a sha256 hex digest",
                lock("github:o/t", "1.2.3", "linux-x64", &format!("{hex}0")),
            ),
        ] {
            let err = format!(
                "{:#}",
                collect(MISE_LOCK, &text, &mut Versions::new()).unwrap_err()
            );
            assert!(
                err.starts_with(&format!("{MISE_LOCK}: ")) && err.contains(refused),
                "{refused}: {err}"
            );
        }
    }

    /// The table does not rely on `deps check` having run: a name or version
    /// that would break the Markdown, and a source the row's digest does not
    /// cover, are errors here too.
    #[test]
    fn a_package_deps_check_refuses_is_an_error_in_the_table_too() {
        let file = "runtimes/locks/pylock.p-linux.toml";
        let entry = |name: &str, version: &str, source: &str| {
            format!(
                "lock-version = \"1.0\"\n\n[[packages]]\nname = {name:?}\nversion = {version:?}\n{source}wheels = [{{ url = \"https://files.pythonhosted.org/n.whl\", hashes = {{ sha256 = \"{}\" }} }}]\n",
                "a".repeat(64)
            )
        };
        assert!(collect(file, &entry("numpy", "2.3.0", ""), &mut Versions::new()).is_ok());
        for (expected, text) in [
            (
                "\"num|py\" is not a valid package name".to_owned(),
                entry("num|py", "2.3.0", ""),
            ),
            (
                "numpy: \"2.3.0|x\" is not a valid version".to_owned(),
                entry("numpy", "2.3.0|x", ""),
            ),
            (
                "numpy is locked from its `vcs` source, which deps check refuses".to_owned(),
                entry(
                    "numpy",
                    "2.3.0",
                    "vcs = { type = \"git\", url = \"https://x.example/r\" }\n",
                ),
            ),
            (
                "numpy is locked from its `directory` source, which deps check refuses".to_owned(),
                entry("numpy", "2.3.0", "directory = { path = \"src\" }\n"),
            ),
            (
                "numpy is locked from its `archive` source, which deps check refuses".to_owned(),
                entry(
                    "numpy",
                    "2.3.0",
                    "archive = { url = \"https://x.example/a.tgz\" }\n",
                ),
            ),
        ] {
            let err = collect(file, &text, &mut Versions::new()).unwrap_err();
            assert_eq!(format!("{err:#}"), format!("{file}: {expected}"));
        }
    }

    #[test]
    fn a_failed_listing_at_the_base_is_an_error() {
        let repo = git_repo();
        let err = files_at(repo.path(), "no-such-rev", "runtimes/locks").unwrap_err();
        assert!(
            format!("{err:#}").contains("git ls-tree no-such-rev"),
            "{err:#}"
        );
    }

    /// Only a missing lock reads as removed; one that cannot be read is an
    /// error, not a removal.
    #[test]
    fn an_unreadable_lock_in_the_working_tree_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("lock.toml")).unwrap();
        let err = file_now(dir.path(), "lock.toml").unwrap_err();
        assert!(
            format!("{err:#}").contains("failed to read lock.toml"),
            "{err:#}"
        );
    }

    #[test]
    fn the_summary_refuses_a_base_that_names_no_commit() {
        let repo = runtimes_repo();
        let err = summary(repo.path(), "0123456789abcdef0123456789abcdef01234567").unwrap_err();
        assert!(
            format!("{err:#}").contains("does not name a commit"),
            "{err:#}"
        );
    }

    #[test]
    fn windows_paths_are_spelled_the_way_git_names_them() {
        assert_eq!(
            slash_path(Path::new("runtimes\\locks\\pylock.p-windows.toml")),
            "runtimes/locks/pylock.p-windows.toml"
        );
        assert_eq!(
            slash_path(Path::new("runtimes/locks/x.toml")),
            "runtimes/locks/x.toml"
        );
    }

    #[test]
    fn python_package_names_are_normalised_so_a_rename_in_case_is_no_change() {
        let lock = |name: &str| one_package_lock(name, "1.0");
        let mut before = Versions::new();
        let mut after = Versions::new();
        let file = "runtimes/locks/pylock.p-linux.toml";
        collect(file, &lock("Typing_Extensions"), &mut before).unwrap();
        collect(file, &lock("typing-extensions"), &mut after).unwrap();
        assert_eq!(before, after);
        assert_eq!(render(&before, &after), format!("{NO_CHANGES}\n"));
    }

    #[test]
    fn a_lock_the_change_removes_is_listed_as_removed() {
        let repo = runtimes_repo();
        let locks = repo.path().join("runtimes/locks");
        std::fs::create_dir_all(&locks).unwrap();
        std::fs::write(
            locks.join("pylock.gone-linux.toml"),
            one_package_lock("old", "1.0"),
        )
        .unwrap();
        let git = |args: &[&str]| {
            assert!(
                Command::new("git")
                    .current_dir(repo.path())
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        };
        git(&["add", "runtimes/locks"]);
        git(&["commit", "-q", "-m", "gone"]);
        std::fs::remove_file(locks.join("pylock.gone-linux.toml")).unwrap();
        let table = summary(repo.path(), "HEAD").unwrap();
        assert!(
            table.contains("| `pylock.gone-linux.toml` | `old` | 1.0-") && table.contains(" | — |"),
            "{table}"
        );
    }

    #[test]
    fn a_non_lock_file_at_the_base_is_an_error_not_skipped() {
        let repo = runtimes_repo();
        let locks = repo.path().join("runtimes/locks");
        std::fs::create_dir_all(&locks).unwrap();
        std::fs::write(locks.join("README.md"), "not a lock\n").unwrap();
        let git = |args: &[&str]| {
            assert!(
                Command::new("git")
                    .current_dir(repo.path())
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        };
        git(&["add", "runtimes/locks"]);
        git(&["commit", "-q", "-m", "readme"]);
        let err = summary(repo.path(), "HEAD").unwrap_err();
        assert!(format!("{err:#}").contains("README.md"), "{err:#}");
    }
}
