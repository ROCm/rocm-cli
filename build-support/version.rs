// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Shared by the `build.rs` of every crate that reports a version (`rocm`,
//! `rocmd`, `rocm-dash-daemon`, `rocm-dash-tui`), each of which mounts this file
//! with `#[path]`. Embeds the string `rocm version` and `-V`/`--version` print.
//! `format_cli_version` turns the ref this file already resolves (the release
//! tag for a tag build, otherwise the branch name, otherwise `unknown`) and
//! the commit hash into one value, `ROCM_CLI_VERSION`:
//!
//! - exact tag `vX.Y.Z`, optionally with a `-pre` or `+build` suffix of
//!   ASCII letters, digits, `.`, `-` and `+` ([`RELEASE_TAG_PATTERN`]) →
//!   `X.Y.Z (tag vX.Y.Z, commit <hash>)`, with a single leading `v` removed
//! - any other resolved ref, including `main` and feature branches →
//!   `0.0.0-dev (branch <ref>, commit <hash>)`, which is not a release
//! - unresolved ref (`unknown`: no tag, no branch, no git) →
//!   `<CARGO_PKG_VERSION> (ref unknown, commit <hash>)`
//! - a nightly (`ROCM_CLI_NIGHTLY_DATE=YYYYMMDD` set, ref not a release tag) →
//!   `<X.(Y+1).0>-nightly.<date> (branch <ref>, commit <hash>)`, where `vX.Y.Z`
//!   is the highest stable `v*` tag ([`nightly_version`])
//!
//! `ROCM_CLI_VERSION_NUMBER` is that leading version on its own, and
//! `ROCM_CLI_VERSION_REF` and `ROCM_CLI_GIT_HASH` stay set to the inputs.
//! A crate that prints only the number calls [`emit_version_number_env`]
//! instead, which sets just `ROCM_CLI_VERSION_NUMBER` and so is not rebuilt
//! by every commit.
//!
//! A ref that resolved to the literal name `unknown` (a branch or
//! `ROCM_CLI_RELEASE_REF` of that name) is indistinguishable from one that did
//! not resolve, and takes the package-version fallback.
//! The workspace package version is shared by every crate and is not bumped
//! per release, so it is the leading version only when the ref did not
//! resolve. It still reads as a published version (`0.1.0` is also a release
//! tag), so an unresolved build cannot be told apart from that release by its
//! leading version alone; its `(ref unknown, commit <hash>)` suffix is what marks it.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Emits `rerun-if-*` lines and the `ROCM_CLI_*` version variables for the
/// crate whose build script calls it. Every crate that reports a version calls
/// this one function, so they resolve the same ref and format the same string.
pub fn emit_version_env() {
    emit(true);
}

/// Like [`emit_version_env`], for a crate that prints only the leading
/// version (`ROCM_CLI_VERSION_NUMBER`) and never the commit hash. It sets just
/// that variable and does not watch the branch ref, so a new commit on the
/// same branch does not rebuild the crate, which `ROCM_CLI_GIT_HASH` would.
/// The number cannot change with a commit except by landing on a tagged one,
/// and a tag created afterwards is watched through `refs/tags`. A fast-forward
/// onto an already tagged commit is the one transition missed until another
/// rebuild trigger fires; a release build starts from a clean checkout, so it
/// is never affected.
pub fn emit_version_number_env() {
    emit(false);
}

/// `full` selects the whole set of variables and watches the branch ref;
/// otherwise only `ROCM_CLI_VERSION_NUMBER` is set.
fn emit(full: bool) {
    // Watch both HEAD and its resolved ref because HEAD itself does not change
    // when a commit advances the current branch, plus the tags directory so a
    // freshly created tag invalidates a build that ran before it existed.
    // Resolves the per-worktree and common Git directories instead of
    // assuming `.git` is a directory.
    for path in git_watch_paths(Path::new("."), full) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rerun-if-env-changed=ROCM_CLI_RELEASE_REF");
    println!("cargo:rerun-if-env-changed=GITHUB_REF_TYPE");
    println!("cargo:rerun-if-env-changed=GITHUB_REF_NAME");
    println!("cargo:rerun-if-env-changed=GITHUB_HEAD_REF");
    println!("cargo:rerun-if-env-changed=ROCM_CLI_NIGHTLY_DATE");

    let version_ref = ref_descriptor();
    // Cargo always sets this for the package whose build script is running.
    // An empty value is not a version; `format_cli_version` substitutes one.
    let pkg_version = env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let nightly = nightly_date().map(|date| {
        let tags = run_git(&["tag", "--list", "v*", "--sort=-v:refname"]);
        let latest = tags.as_deref().and_then(latest_stable_tag);
        if latest.is_none() {
            // Without a tag the version is `0.0.0-nightly.<date>` and nothing
            // else in the asset names shows it, so say it here. The usual
            // cause is a checkout that did not fetch tags.
            println!(
                "cargo:warning=ROCM_CLI_NIGHTLY_DATE is set but no stable v* tag was found; \
                 the nightly version is based on 0.0.0. Fetch tags before building."
            );
        }
        nightly_version(latest, &date)
    });

    if full {
        let git_hash =
            run_git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".to_owned());
        println!("cargo:rustc-env=ROCM_CLI_VERSION_REF={version_ref}");
        // Set only for a nightly build, so the test that ties the exports to the
        // formatter can pass the same input the build used.
        if let Some(nightly) = &nightly {
            println!("cargo:rustc-env=ROCM_CLI_VERSION_NIGHTLY={nightly}");
        }
        println!("cargo:rustc-env=ROCM_CLI_GIT_HASH={git_hash}");
        // The only string `-V`/`--version` and `rocm version` print. Formatting
        // it here, once, is what keeps those surfaces from disagreeing.
        println!(
            "cargo:rustc-env=ROCM_CLI_VERSION={}",
            format_cli_version(&version_ref, &git_hash, &pkg_version, nightly.as_deref())
        );
    }
    // Its leading version on its own, for one-token fields (`rocm update`'s
    // `cli: installed=`, a problem report's `cli_version`). Exported from the
    // same function rather than cut back out of the string above, so no
    // consumer depends on how that string is laid out.
    println!(
        "cargo:rustc-env=ROCM_CLI_VERSION_NUMBER={}",
        cli_version_number(&version_ref, &pkg_version, nightly.as_deref())
    );
}

/// Leading version for a build whose ref resolved and is not a release tag.
/// Not the workspace package version: a `main` or feature-branch binary must
/// not be presented as a release.
const NON_RELEASE_VERSION: &str = "0.0.0-dev";

/// `rocm version` / `-V` text after the `rocm-cli ` prefix.
///
/// See the module docs for the tag, branch, and unknown shapes. `version_ref`
/// and `git_hash` are the values this build script already resolves; an empty
/// input is treated as `unknown` so the result is never an empty version.
fn format_cli_version(
    version_ref: &str,
    git_hash: &str,
    cargo_pkg_version: &str,
    nightly: Option<&str>,
) -> String {
    let version = cli_version_number(version_ref, cargo_pkg_version, nightly);
    let reference = or_unknown(version_ref);
    format!(
        "{version} ({} {reference}, commit {})",
        ref_kind(reference),
        or_unknown(git_hash)
    )
}

/// What the ref in the version string is, so no number or name in it is bare:
/// `tag` for a release tag, `ref` for one that did not resolve, `branch` for
/// every other resolved ref (a branch name, or a tag that is not a release).
fn ref_kind(version_ref: &str) -> &'static str {
    if release_version(version_ref).is_some() {
        "tag"
    } else if version_ref == "unknown" {
        "ref"
    } else {
        "branch"
    }
}

/// The leading version of [`format_cli_version`]'s string, which that
/// function is built from. An empty ref is `unknown`, as there.
fn cli_version_number(version_ref: &str, cargo_pkg_version: &str, nightly: Option<&str>) -> String {
    displayed_version(or_unknown(version_ref), cargo_pkg_version, nightly)
}

/// An empty ref or hash is reported as `unknown`, never as an empty field.
const fn or_unknown(value: &str) -> &str {
    if value.is_empty() { "unknown" } else { value }
}

fn displayed_version(version_ref: &str, cargo_pkg_version: &str, nightly: Option<&str>) -> String {
    if let Some(release) = release_version(version_ref) {
        return release.to_owned();
    }
    // A nightly build names itself by its version, not by `NON_RELEASE_VERSION`.
    // A release tag outranks it above: a tag build is a release even when a
    // stray `ROCM_CLI_NIGHTLY_DATE` is set.
    if let Some(nightly) = nightly {
        return nightly.to_owned();
    }
    if version_ref == "unknown" {
        let package = if cargo_pkg_version.is_empty() {
            "0.0.0"
        } else {
            cargo_pkg_version
        };
        return package.to_owned();
    }
    NON_RELEASE_VERSION.to_owned()
}

/// The build date of a nightly (`YYYYMMDD`), from `ROCM_CLI_NIGHTLY_DATE`.
/// Only the nightly workflow sets it, as the date its assets are named with.
/// Anything but eight ASCII digits is ignored, so a typo cannot put free text
/// into the version.
fn nightly_date() -> Option<String> {
    nightly_date_from(env::var("ROCM_CLI_NIGHTLY_DATE").ok().as_deref())
}

/// [`nightly_date`] for an already read value, so the eight-digit rule can be
/// tested without touching the process environment.
fn nightly_date_from(value: Option<&str>) -> Option<String> {
    let date = value?;
    (date.len() == 8 && date.bytes().all(|b| b.is_ascii_digit())).then(|| date.to_owned())
}

/// The highest stable release tag in `git tag --list 'v*' --sort=-v:refname`
/// output, one tag per line: the first that is a release tag without a `-pre`
/// or `+build` suffix. A pre-release is skipped because `v0.3.0-rc.1` is a
/// step towards 0.3.0, so a nightly built after it must not jump to 0.4.0.
fn latest_stable_tag(tags: &str) -> Option<&str> {
    tags.lines()
        .map(str::trim)
        .find(|tag| release_version(tag).is_some_and(|v| !v.contains(['-', '+'])))
}

/// The version of a nightly build: the latest release tag with its minor
/// number raised by one, `.0` as patch, and `-nightly.<date>` as suffix
/// (`v0.1.3` gives `0.2.0-nightly.20261203`). [`latest_stable_tag`] picks the
/// tag. The bump keeps a nightly ordered after the release it grew from and
/// before the next one. With no usable tag (none fetched), the base is `0.0.0`.
fn nightly_version(latest_tag: Option<&str>, date: &str) -> String {
    let base = latest_tag
        .and_then(release_version)
        .and_then(|version| {
            let core = version.split(['-', '+']).next()?;
            let mut parts = core.split('.');
            let major: u64 = parts.next()?.parse().ok()?;
            let minor: u64 = parts.next()?.parse().ok()?;
            Some(format!("{major}.{}.0", minor.checked_add(1)?))
        })
        .unwrap_or_else(|| "0.0.0".to_owned());
    format!("{base}-nightly.{date}")
}

/// The release-tag grammar, as an anchored regular expression: `vX.Y.Z`
/// with an optional non-empty `-pre` or `+build` suffix of ASCII letters,
/// digits, `.`, `-` and `+`. `release_version` is its implementation, and
/// release.yml's "Determine version" step and `cargo xtask smoke` carry
/// it verbatim; `release_tag_grammar_is_the_same_everywhere` holds all three
/// together. The suffix characters are the ones a problem report publishes
/// (`cli_version` in `crates/rocm-core/src/report.rs`), so a release never
/// reports itself as `unknown` there.
// Only the test reads it: the build itself runs `release_version`, which
// needs no regex engine.
#[cfg(test)]
const RELEASE_TAG_PATTERN: &str = r"^v[0-9]+\.[0-9]+\.[0-9]+([-+][0-9A-Za-z.+-]+)?$";

/// Longest release version (the tag without its `v`), the same bound a
/// problem report puts on `cli_version`. release.yml checks the tag against
/// this plus one, for the `v`.
const RELEASE_VERSION_MAX_LEN: usize = 64;

/// [`RELEASE_TAG_PATTERN`], with the version at most
/// [`RELEASE_VERSION_MAX_LEN`] long. Returns the version with that one leading
/// `v` removed. A ref that merely starts with `v` (`vllm`) is not a release
/// tag.
fn release_version(version_ref: &str) -> Option<&str> {
    let rest = version_ref.strip_prefix('v')?;
    if rest.len() > RELEASE_VERSION_MAX_LEN {
        return None;
    }
    let core = match rest.split_once(['-', '+']) {
        Some((core, suffix))
            if !suffix.is_empty()
                && suffix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+')) =>
        {
            core
        }
        Some(_) => return None,
        None => rest,
    };
    let mut components = core.split('.');
    let has_major_minor_patch = (0..3).all(|_| components.next().is_some_and(is_ascii_digits));
    // Exactly three components: `v1.2` and `v1.2.3.4` are not `vX.Y.Z`.
    if has_major_minor_patch && components.next().is_none() {
        Some(rest)
    } else {
        None
    }
}

fn is_ascii_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

/// The release tag for a tag build, else the branch name, else "unknown".
///
/// `ROCM_CLI_RELEASE_REF` takes priority when set: the release workflow
/// resolves the ref once, in its own "Determine version" step, and passes it
/// in explicitly. That is the only reliable source for the Linux release
/// build, which runs inside a `docker run` that does not forward GitHub's own
/// `GITHUB_REF_*` context into the container — those ambient vars, and the
/// local `git` fallback below, are read only when no explicit ref was given
/// (every other build: CI, nightly, local dev).
///
/// GitHub Actions checks out a detached HEAD even for branch builds, so
/// `git rev-parse --abbrev-ref HEAD` can't recover the branch name in CI —
/// its own ref env vars are the only source there. Local dev builds have no
/// such env vars but do have an attached HEAD, so git is the fallback.
fn ref_descriptor() -> String {
    let env_var = |name| env::var(name).ok().filter(|value| !value.is_empty());

    if let Some(release_ref) = env_var("ROCM_CLI_RELEASE_REF") {
        return release_ref;
    }
    if env_var("GITHUB_REF_TYPE").as_deref() == Some("tag")
        && let Some(tag) = env_var("GITHUB_REF_NAME")
    {
        return tag;
    }
    if let Some(branch) = env_var("GITHUB_HEAD_REF").or_else(|| env_var("GITHUB_REF_NAME")) {
        return branch;
    }

    if let Some(tag) = run_git(&["describe", "--tags", "--exact-match", "--match", "v*"]) {
        return tag;
    }
    match run_git(&["rev-parse", "--abbrev-ref", "HEAD"]) {
        Some(branch) if branch != "HEAD" => branch,
        _ => "unknown".to_owned(),
    }
}

/// `follow_commits` adds the resolved branch ref and `packed-refs`, the files a
/// commit on the current branch changes. [`emit_version_number_env`] leaves
/// them out because no commit changes the number it embeds.
fn git_watch_paths(cwd: &Path, follow_commits: bool) -> Vec<PathBuf> {
    // Production calls this with a relative `cwd` ("."); resolving to an
    // absolute base first is what makes every path below actually absolute,
    // rather than merely relative-looking-absolute (`./../../.git/...`) —
    // joining a relative `--git-common-dir` onto a relative `cwd` would
    // otherwise stay relative, which Cargo still resolves against the package
    // root, but only by accident: a `rerun-if-changed` path that merely looks
    // absolute-ish is not actually one, and nothing about `cwd.join(path)`
    // guarantees it becomes one unless `cwd` itself already is.
    let cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());

    let Some(git_dir) = run_git_at(&cwd, &["rev-parse", "--absolute-git-dir"]).map(PathBuf::from)
    else {
        return Vec::new();
    };
    let common_dir = run_git_at(&cwd, &["rev-parse", "--git-common-dir"])
        .map(PathBuf::from)
        .map_or_else(
            || git_dir.clone(),
            |path| {
                if path.is_absolute() {
                    path
                } else {
                    cwd.join(path)
                }
            },
        );

    let mut paths = vec![git_dir.join("HEAD")];
    // Cargo treats a missing `rerun-if-changed` path as permanently dirty (it
    // has nothing to compare a missing file's mtime against), so a path that
    // doesn't exist in *this* checkout must be skipped rather than watched.
    // packed-refs in particular does not exist in every checkout shape, and
    // the branch ref is not always a loose file either: `git pack-refs`/
    // `git gc` (including its automatic `gc --auto`) deletes the loose
    // branch-ref file while HEAD still points at it, packing the ref into
    // packed-refs instead — a repo that has ever been gc'd or packed would
    // otherwise permanently rebuild on every single build. The trade-off: if
    // one of these is created later from nothing (this specific checkout's
    // first-ever tag, or its first `git gc`), that one transition can be
    // missed until some other rebuild trigger fires: a far smaller gap than
    // recompiling on every single build, forever.
    let mut watched_refs = Vec::new();
    if follow_commits {
        if let Some(reference) = run_git_at(&cwd, &["symbolic-ref", "-q", "HEAD"]) {
            watched_refs.push(common_dir.join(reference));
        }
        watched_refs.push(common_dir.join("packed-refs"));
    }
    watched_refs.push(common_dir.join("refs").join("tags"));
    for watched in watched_refs {
        if watched.exists() {
            paths.push(watched);
        }
    }
    paths
}

fn run_git(args: &[&str]) -> Option<String> {
    run_git_at(Path::new("."), args)
}

fn run_git_at(cwd: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .current_dir(cwd)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?;
    let value = value.trim();
    if value.is_empty() {
        None
    } else {
        Some(value.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        RELEASE_TAG_PATTERN, RELEASE_VERSION_MAX_LEN, cli_version_number, format_cli_version,
        git_watch_paths, latest_stable_tag, nightly_date_from, nightly_version, release_version,
    };
    use std::fs;
    use std::path::Path;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// A fresh, empty git repository under `CARGO_MANIFEST_DIR/target`, with
    /// `HEAD` pointed at `refs/heads/main`. Under `CARGO_MANIFEST_DIR`, not
    /// `std::env::temp_dir()`: `cargo test` runs this integration test with
    /// the crate root as its process cwd, so a path relative to
    /// `CARGO_MANIFEST_DIR` is also relative to the real cwd — which is what
    /// lets tests call `git_watch_paths` with a *relative* path, mirroring
    /// the real `Path::new(".")` call site in `main()`. A test that only
    /// ever passes an absolute cwd cannot catch a relative one leaking
    /// through into a real build's `rerun-if-changed`.
    fn init_test_repo(tag: &str) -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before Unix epoch")
            .as_nanos();
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let repo = manifest_dir
            .join("target")
            .join(format!("build-metadata-test-{tag}-{nonce}"));
        fs::create_dir_all(&repo).expect("create temporary repository directory");
        let status = Command::new("git")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .arg("init")
            .arg(&repo)
            .status()
            .expect("run git init");
        assert!(status.success(), "git init failed");
        let status = Command::new("git")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .current_dir(&repo)
            .args(["symbolic-ref", "HEAD", "refs/heads/main"])
            .status()
            .expect("set initial branch");
        assert!(status.success(), "setting initial branch failed");
        repo
    }

    /// Commit in `repo` with a throwaway identity, so tests don't depend on
    /// the environment having `user.name`/`user.email` configured.
    fn commit_something(repo: &Path) {
        let status = Command::new("git")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .current_dir(repo)
            .args([
                "-c",
                "user.email=test@example.com",
                "-c",
                "user.name=test",
                "commit",
                "--allow-empty",
                "-m",
                "test commit",
            ])
            .status()
            .expect("run git commit");
        assert!(status.success(), "git commit failed");
    }

    #[test]
    fn git_watch_paths_skips_packed_refs_and_uncommitted_branch_ref() {
        // Regression test: Cargo treats a missing `rerun-if-changed` path as
        // permanently dirty, and a fresh `git init` never creates
        // packed-refs (only a later `git gc`/`git repack`/some clone shapes
        // do) or a loose ref for a branch with no commits yet (`symbolic-ref`
        // still resolves HEAD to it, but nothing has written the file), so
        // watching either unconditionally would recompile on every build,
        // forever, in exactly this common a checkout shape.
        // `refs/tags` is a different case: `git init` always creates it
        // (empty), so it is not exercised by this test.
        let repo = init_test_repo("no-packed-refs");
        assert!(!repo.join(".git").join("packed-refs").exists());
        assert!(
            !repo
                .join(".git")
                .join("refs")
                .join("heads")
                .join("main")
                .exists()
        );
        assert!(repo.join(".git").join("refs").join("tags").exists());

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let relative_repo = repo
            .strip_prefix(manifest_dir)
            .expect("repo is under the manifest dir");
        let paths = git_watch_paths(relative_repo, true);
        fs::remove_dir_all(&repo).expect("remove temporary repository");

        assert_eq!(
            paths.len(),
            2,
            "HEAD and refs/tags, but not the absent branch ref or packed-refs: {paths:?}"
        );
        assert!(paths[0].ends_with(Path::new("HEAD")));
        assert!(paths[1].ends_with(Path::new("refs").join("tags")));
    }

    #[test]
    fn git_watch_paths_include_head_branch_tags_and_packed_refs() {
        let repo = init_test_repo("with-packed-refs");
        commit_something(&repo);
        // An empty file is a valid (trivial) packed-refs; anything else needs
        // real header/ref-line syntax or git rejects *every* command in this
        // repo with "unexpected line in .git/packed-refs" — including the
        // `symbolic-ref` this same function relies on to find the branch ref.
        fs::write(repo.join(".git").join("packed-refs"), "").expect("create packed-refs");

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let relative_repo = repo
            .strip_prefix(manifest_dir)
            .expect("repo is under the manifest dir");
        let paths = git_watch_paths(relative_repo, true);
        fs::remove_dir_all(&repo).expect("remove temporary repository");
        assert_eq!(paths.len(), 4);
        assert!(
            paths.iter().all(|path| path.is_absolute()),
            "every watched path must be absolute even when cwd is relative: {paths:?}"
        );
        assert!(paths[0].ends_with(Path::new("HEAD")));
        assert!(paths[1].ends_with(Path::new("refs").join("heads").join("main")));
        assert!(paths[2].ends_with(Path::new("packed-refs")));
        assert!(paths[3].ends_with(Path::new("refs").join("tags")));
    }

    #[test]
    fn git_watch_paths_treats_a_packed_branch_ref_as_gone_not_missing() {
        // `git pack-refs --all` (which `git gc`, including the automatic
        // `gc --auto`, runs) deletes the loose `refs/heads/<branch>` file
        // while HEAD still resolves to it, folding the ref into packed-refs
        // instead. A watch list built after that must not include the now-gone
        // loose file (Cargo would treat it as permanently dirty) and must
        // still include packed-refs, which now carries the branch's value.
        let repo = init_test_repo("packed-branch-ref");
        commit_something(&repo);
        let branch_ref = repo.join(".git").join("refs").join("heads").join("main");
        assert!(
            branch_ref.exists(),
            "commit should create the loose branch ref"
        );

        let status = Command::new("git")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .current_dir(&repo)
            .args(["pack-refs", "--all"])
            .status()
            .expect("run git pack-refs");
        assert!(status.success(), "git pack-refs failed");
        assert!(
            !branch_ref.exists(),
            "git pack-refs --all should remove the loose branch ref"
        );
        assert!(repo.join(".git").join("packed-refs").exists());

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let relative_repo = repo
            .strip_prefix(manifest_dir)
            .expect("repo is under the manifest dir");
        let paths = git_watch_paths(relative_repo, true);
        fs::remove_dir_all(&repo).expect("remove temporary repository");

        assert_eq!(
            paths.len(),
            3,
            "HEAD, packed-refs, and refs/tags, but not the now-packed branch ref: {paths:?}"
        );
        assert!(paths[0].ends_with(Path::new("HEAD")));
        assert!(paths[1].ends_with(Path::new("packed-refs")));
        assert!(paths[2].ends_with(Path::new("refs").join("tags")));
        assert!(
            !paths
                .iter()
                .any(|path| path.ends_with(Path::new("refs").join("heads").join("main"))),
            "the packed branch ref has no loose file anymore and must not be watched: {paths:?}"
        );
    }

    #[test]
    fn format_cli_version_reports_a_release_tag_without_its_leading_v() {
        assert_eq!(
            format_cli_version("v0.2.1", "1cde824", "0.1.0", None),
            "0.2.1 (tag v0.2.1, commit 1cde824)"
        );
        // A pre-release or build suffix is still that release's version.
        assert_eq!(
            format_cli_version("v0.2.1-rc.1", "1cde824", "0.1.0", None),
            "0.2.1-rc.1 (tag v0.2.1-rc.1, commit 1cde824)"
        );
        assert_eq!(
            format_cli_version("v0.2.1+build.1", "1cde824", "0.1.0", None),
            "0.2.1+build.1 (tag v0.2.1+build.1, commit 1cde824)"
        );
    }

    #[test]
    fn format_cli_version_reports_main_as_a_dev_build() {
        assert_eq!(
            format_cli_version("main", "abcdef1", "0.1.0", None),
            "0.0.0-dev (branch main, commit abcdef1)"
        );
        // Same class as `main`: a feature branch, and a name that starts with
        // `v` but is not `vX.Y.Z`, are not releases either.
        assert_eq!(
            format_cli_version("fix/cli-version-string", "abcdef1", "0.1.0", None),
            "0.0.0-dev (branch fix/cli-version-string, commit abcdef1)"
        );
        assert_eq!(
            format_cli_version("vllm", "abcdef1", "0.1.0", None),
            "0.0.0-dev (branch vllm, commit abcdef1)"
        );
        // Not an exact `vX.Y.Z`: too few components, or a separator with no
        // pre-release or build suffix.
        assert_eq!(
            format_cli_version("v0.2", "abcdef1", "0.1.0", None),
            "0.0.0-dev (branch v0.2, commit abcdef1)"
        );
        assert_eq!(
            format_cli_version("v1.2.3-", "abcdef1", "0.1.0", None),
            "0.0.0-dev (branch v1.2.3-, commit abcdef1)"
        );
    }

    #[test]
    fn format_cli_version_falls_back_to_the_package_version_only_when_the_ref_is_unknown() {
        assert_eq!(
            format_cli_version("unknown", "unknown", "0.1.0", None),
            "0.1.0 (ref unknown, commit unknown)"
        );
        // The hash can still resolve when the ref cannot (detached HEAD, no
        // exact tag). The package version is the fallback for that case only,
        // and an empty input does not produce an empty version.
        assert_eq!(
            format_cli_version("unknown", "abcdef1", "0.1.0", None),
            "0.1.0 (ref unknown, commit abcdef1)"
        );
        assert_eq!(
            format_cli_version("", "", "", None),
            "0.0.0 (ref unknown, commit unknown)"
        );
    }

    #[test]
    fn format_cli_version_rejects_other_near_misses_of_a_release_tag() {
        // Too many components, as the parser's own comment says.
        assert_eq!(
            format_cli_version("v1.2.3.4", "abcdef1", "0.1.0", None),
            "0.0.0-dev (branch v1.2.3.4, commit abcdef1)"
        );
        // A build separator with nothing after it, the `+` twin of `v1.2.3-`.
        assert_eq!(
            format_cli_version("v1.2.3+", "abcdef1", "0.1.0", None),
            "0.0.0-dev (branch v1.2.3+, commit abcdef1)"
        );
        // Three components, but one is not all digits or is empty.
        for near_miss in ["v1.x.3", "v1..3", "vfoo.bar.baz", "v1.2.3a"] {
            assert_eq!(
                format_cli_version(near_miss, "abcdef1", "0.1.0", None),
                format!("0.0.0-dev (branch {near_miss}, commit abcdef1)")
            );
        }
        // A pre-release and a build suffix together are still a release.
        assert_eq!(
            format_cli_version("v1.2.3-rc.1+build.5", "abcdef1", "0.1.0", None),
            "1.2.3-rc.1+build.5 (tag v1.2.3-rc.1+build.5, commit abcdef1)"
        );
    }

    /// The number-only variant leaves the branch ref and `packed-refs` out,
    /// which are the files a commit on the current branch changes; the full
    /// one keeps them (the tests above). HEAD and `refs/tags` stay watched.
    #[test]
    fn git_watch_paths_without_follow_commits_skip_the_branch_ref_and_packed_refs() {
        let repo = init_test_repo("number-only");
        commit_something(&repo);
        fs::write(repo.join(".git").join("packed-refs"), "").expect("create packed-refs");

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let relative_repo = repo
            .strip_prefix(manifest_dir)
            .expect("repo is under the manifest dir");
        let paths = git_watch_paths(relative_repo, false);
        fs::remove_dir_all(&repo).expect("remove temporary repository");

        assert_eq!(paths.len(), 2, "{paths:?}");
        assert!(paths[0].ends_with(Path::new("HEAD")));
        assert!(paths[1].ends_with(Path::new("refs").join("tags")));
    }

    /// The nightly date is exactly eight ASCII digits; anything else is
    /// ignored so free text cannot reach the version. Each near miss breaks
    /// one half of the rule (length, or the digit test).
    #[test]
    fn nightly_date_is_exactly_eight_ascii_digits() {
        assert_eq!(
            nightly_date_from(Some("20261203")),
            Some("20261203".to_owned())
        );
        for ignored in [
            None,
            Some(""),
            Some("2026120"),
            Some("202612031"),
            Some("2026-12-3"),
            Some("2026120a"),
            Some("20261203\n"),
            // Eight characters, all numeric in Unicode, none ASCII digits.
            Some("\u{0661}\u{0662}\u{0663}\u{0664}"),
        ] {
            assert_eq!(nightly_date_from(ignored), None, "{ignored:?}");
        }
    }

    /// A nightly gets its version from `ROCM_CLI_NIGHTLY_DATE` and from the
    /// `v*` tags in the checkout. Nothing else runs the build with both: the
    /// first nightly after a change would be the first check. So this ties
    /// the wiring in nightly.yml to the build script: each "Build release
    /// binaries" step (the manylinux container, then Windows) receives the
    /// date, and the checkout before it fetches tags.
    #[test]
    fn nightly_workflow_gives_both_builds_the_date_and_the_tags() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let workflow = fs::read_to_string(root.join(".github/workflows/nightly.yml"))
            .expect("read nightly.yml")
            .replace("\r\n", "\n");
        let step = "- name: Build release binaries\n";
        let starts: Vec<usize> = workflow.match_indices(step).map(|(at, _)| at).collect();
        assert_eq!(
            starts.len(),
            2,
            "one build step per platform in nightly.yml"
        );

        let forwarded = [
            // `docker run` does not inherit the step's environment.
            r#"-e ROCM_CLI_NIGHTLY_DATE="${NIGHTLY_DATE}""#,
            "ROCM_CLI_NIGHTLY_DATE: ${{ needs.nightly.outputs.date }}",
        ];
        for (at, needle) in starts.iter().zip(forwarded) {
            let before = &workflow[..*at];
            let checkout = before
                .rfind("actions/checkout@")
                .expect("a checkout before the build");
            assert!(
                before[checkout..].contains("fetch-tags: true"),
                "the checkout before the build step at byte {at} does not fetch tags"
            );
            let build = &workflow[*at..];
            let end = build[step.len()..]
                .find("- name: ")
                .map_or(build.len(), |next| next + step.len());
            assert!(
                build[..end].contains(needle),
                "the build step at byte {at} lacks `{needle}`"
            );
        }
    }

    #[test]
    fn nightly_version_is_the_latest_release_tag_with_one_minor_bump() {
        for (tag, expected) in [
            (Some("v0.1.3"), "0.2.0-nightly.20261203"),
            (Some("v0.9.0"), "0.10.0-nightly.20261203"),
            // No tag reached: a shallow clone, or no tags fetched.
            (None, "0.0.0-nightly.20261203"),
            (Some("vllm"), "0.0.0-nightly.20261203"),
        ] {
            assert_eq!(nightly_version(tag, "20261203"), expected, "{tag:?}");
        }
    }

    #[test]
    fn latest_stable_tag_skips_pre_releases_and_non_release_tags() {
        let tags = "v0.4.0-rc.1\nvllm-1\nv0.3.0+build.2\nv0.3.0\nv0.2.1\n";
        assert_eq!(latest_stable_tag(tags), Some("v0.3.0"));
        assert_eq!(latest_stable_tag("v1.0.0-rc.1\n"), None);
        assert_eq!(latest_stable_tag(""), None);
    }

    #[test]
    fn a_nightly_names_itself_by_its_version_and_a_release_tag_outranks_it() {
        let nightly = Some("0.2.0-nightly.20261203");
        assert_eq!(
            format_cli_version("main", "abcdef1", "0.1.0", nightly),
            "0.2.0-nightly.20261203 (branch main, commit abcdef1)"
        );
        assert_eq!(
            cli_version_number("main", "0.1.0", nightly),
            "0.2.0-nightly.20261203"
        );
        assert_eq!(
            format_cli_version("v0.2.1", "abcdef1", "0.1.0", nightly),
            "0.2.1 (tag v0.2.1, commit abcdef1)"
        );
    }

    #[test]
    fn cli_version_number_is_the_leading_version_of_format_cli_version() {
        for (version_ref, hash, package) in [
            ("v0.2.1", "1cde824", "0.1.0"),
            ("v0.2.1-rc.1", "1cde824", "0.1.0"),
            ("main", "abcdef1", "0.1.0"),
            ("unknown", "abcdef1", "0.1.0"),
            ("", "", ""),
        ] {
            let number = cli_version_number(version_ref, package, None);
            let full = format_cli_version(version_ref, hash, package, None);
            assert!(
                full.starts_with(&format!("{number} (")),
                "{number:?} does not lead {full:?}"
            );
        }
    }

    #[test]
    fn embedded_cli_version_uses_format_cli_version() {
        // The build script exports one string. This ties that export to the
        // formatter, using the ref and hash this checkout actually resolved.
        assert_eq!(
            env!("ROCM_CLI_VERSION"),
            format_cli_version(
                env!("ROCM_CLI_VERSION_REF"),
                env!("ROCM_CLI_GIT_HASH"),
                env!("CARGO_PKG_VERSION"),
                option_env!("ROCM_CLI_VERSION_NIGHTLY"),
            )
        );
        assert_eq!(
            env!("ROCM_CLI_VERSION_NUMBER"),
            cli_version_number(
                env!("ROCM_CLI_VERSION_REF"),
                env!("CARGO_PKG_VERSION"),
                option_env!("ROCM_CLI_VERSION_NIGHTLY"),
            )
        );
    }

    /// The labelled prefix a release binary prints, `<version> (tag <tag>, commit `,
    /// is checked by release.yml in four places (the Linux and Windows
    /// "Check the release binary's version" steps and both wheel smoke
    /// tests), each written in its own shell. Derive the prefix from
    /// `format_cli_version`, so changing the format fails here instead of on
    /// the next tagged release.
    #[test]
    #[allow(
        clippy::literal_string_with_formatting_args,
        reason = "the `${...}` strings are shell variables as release.yml writes them"
    )]
    fn release_workflow_checks_the_prefix_format_cli_version_prints() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let workflow = fs::read_to_string(root.join(".github/workflows/release.yml"))
            .expect("reading release.yml")
            .replace("\r\n", "\n");
        let printed = format_cli_version("v1.2.3", "HASH", "0.1.0", None);
        let prefix = printed
            .strip_suffix("HASH)")
            .expect("the string ends with the hash");
        // Each form names the release and the tag the way its shell does.
        for (release, tag) in [
            ("${VERSION#v}", "${VERSION}"),
            ("${release}", "${VERSION}"),
            ("$($version.Substring(1))", "$version"),
            ("$release", "$tag"),
        ] {
            let expected = format!(
                "rocm-cli {}",
                prefix.replace("v1.2.3", tag).replace("1.2.3", release)
            );
            assert!(
                workflow.contains(&format!("\"{expected}\"")),
                "release.yml has no check for the prefix `{expected}`"
            );
        }
    }

    /// The release-tag grammar lives in three places: `release_version` here,
    /// the "Determine version" check in release.yml and `is_release_tag` in
    /// `xtask/src/smoke.rs` (`cargo xtask smoke`). The two copies must carry
    /// [`RELEASE_TAG_PATTERN`] and the [`RELEASE_VERSION_MAX_LEN`] bound
    /// verbatim, and the pattern must accept exactly what `release_version`
    /// accepts.
    #[test]
    fn release_tag_grammar_is_the_same_everywhere() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let read = |rel: &str| {
            fs::read_to_string(root.join(rel))
                .unwrap_or_else(|err| panic!("reading {rel}: {err}"))
                .replace("\r\n", "\n")
        };
        let tag_max = RELEASE_VERSION_MAX_LEN + 1;

        let workflow = read(".github/workflows/release.yml");
        let check = format!(
            r#"[[ "${{VERSION}}" =~ {RELEASE_TAG_PATTERN} ]] || [ "${{#VERSION}}" -gt {tag_max} ]"#
        );
        assert!(
            workflow.contains(&check),
            "release.yml's tag check is not `{check}`"
        );
        let smoke = read("xtask/src/smoke.rs");
        for needle in [
            format!(r#"const RELEASE_TAG_PATTERN: &str = r"{RELEASE_TAG_PATTERN}";"#),
            format!("const RELEASE_TAG_MAX_LEN: usize = {tag_max};"),
        ] {
            assert!(
                smoke.contains(&needle),
                "xtask/src/smoke.rs lacks `{needle}`"
            );
        }

        let pattern = regex::Regex::new(RELEASE_TAG_PATTERN).expect("pattern compiles");
        let at_limit = format!("v1.2.3-{}", "a".repeat(RELEASE_VERSION_MAX_LEN - 6));
        let over_limit = format!("{at_limit}a");
        assert_eq!(at_limit.len(), tag_max);
        for tag in [
            "v0.2.1",
            "v1.2.3-rc.1",
            "v1.2.3+build.5",
            "v1.2.3-rc.1+build.5",
            "v0.1.0-experimental.1",
            "v1.2.3-rc_1",
            "v1.2.3-rc 1",
            "v1.2.3-",
            "v1.2.3+",
            "v1.2",
            "v1.2.3.4",
            "v1.x.3",
            "vllm",
            "main",
            at_limit.as_str(),
            over_limit.as_str(),
        ] {
            let by_pattern = pattern.is_match(tag) && tag.len() <= tag_max;
            assert_eq!(
                release_version(tag).is_some(),
                by_pattern,
                "release_version and RELEASE_TAG_PATTERN disagree on {tag:?}"
            );
        }
        // The suffix rule is the problem report's: a release must never be
        // published as `unknown`.
        assert!(release_version("v1.2.3-rc_1").is_none());
        assert_eq!(
            release_version(&at_limit).map(str::len),
            Some(RELEASE_VERSION_MAX_LEN)
        );
    }
}
