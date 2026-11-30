// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Commit-trust enforcement: verify that every commit in a range is both
//! cryptographically signed and carries a DCO `Signed-off-by` trailer.
//!
//! The decision logic ([`evaluate_commits`]) is pure and operates on already
//! collected per-commit data so it can be unit-tested without git or network
//! access. The git/`gh` I/O lives at the edges ([`collect_commits`],
//! [`verified_via_github`]).

use std::process::Command;

use anyhow::{Context, Result, anyhow, bail};

/// Default base ref used when none is supplied on the command line and no
/// candidate base can be measured.
const DEFAULT_BASE: &str = "origin/main";

/// Remote namespace whose branches are also candidate bases, so a branch cut
/// from a `release/*` branch is not checked against that branch's own history.
const RELEASE_REF_PREFIX: &str = "refs/remotes/origin/release/";

/// Pick the candidate base with the fewest commits ahead of it. `candidates`
/// pairs a ref with its `<ref>..HEAD` commit count; the first of equal counts
/// wins, so listing [`DEFAULT_BASE`] first makes it the tie-break.
fn closest_base(candidates: &[(String, usize)]) -> Option<&str> {
    let mut best: Option<&(String, usize)> = None;
    for candidate in candidates {
        if best.is_none_or(|current| candidate.1 < current.1) {
            best = Some(candidate);
        }
    }
    best.map(|(name, _)| name.as_str())
}

/// The base for a push with no explicit `--base`: whichever of `origin/main`
/// and `origin/release/*` is closest to HEAD. Falls back to [`DEFAULT_BASE`]
/// when no candidate resolves (e.g. nothing fetched).
fn detect_base() -> String {
    let mut refs = vec![DEFAULT_BASE.to_string()];
    if let Ok(listing) = git(&[
        "for-each-ref",
        "--format=%(refname:short)",
        RELEASE_REF_PREFIX,
    ]) {
        refs.extend(
            listing
                .lines()
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_string),
        );
    }
    let candidates: Vec<(String, usize)> = refs
        .into_iter()
        .filter_map(|name| {
            let count = git(&["rev-list", "--count", &format!("{name}..HEAD")]).ok()?;
            Some((name, count.parse().ok()?))
        })
        .collect();
    closest_base(&candidates)
        .unwrap_or(DEFAULT_BASE)
        .to_string()
}

/// One commit's data, as gathered from git (and optionally GitHub), in the
/// structured form the pure decision logic consumes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitInfo {
    /// Abbreviated commit hash, for reporting.
    pub short_sha: String,
    /// First line of the commit message.
    pub subject: String,
    /// Whether the raw commit object carries a signature header (`gpgsig` or
    /// `gpgsig-sha256`), read by [`header_has_signature`].
    ///
    /// This, not `%G?`, decides whether a commit is signed: `%G?` reports
    /// whether git could *verify* the signature, and prints `N` for an SSH
    /// signature when `gpg.ssh.allowedSignersFile` is unset (git's default),
    /// exactly as it does for an unsigned commit.
    pub has_signature: bool,
    /// Signature status as reported by `git log --format=%G?`.
    ///
    /// Only `B` (bad signature) is acted on, and only when
    /// [`Self::has_signature`] is set; see that field for why `N` is not
    /// read as "unsigned".
    pub signature_status: char,
    /// Whether GitHub reports the signature as `verified` (strict mode only;
    /// `None` when strict mode is not in effect).
    pub github_verified: Option<bool>,
    /// Whether the message carries a `Signed-off-by` trailer.
    pub has_signoff: bool,
}

/// A single failed check for one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitFailure {
    pub short_sha: String,
    pub subject: String,
    /// Human-readable reason the commit failed.
    pub reason: String,
}

/// Pure decision logic: given the collected commits and whether strict
/// (GitHub "Verified") mode is requested, return the list of failures.
///
/// An empty input slice (empty commit range) yields no failures.
pub fn evaluate_commits(commits: &[CommitInfo], require_verified: bool) -> Vec<CommitFailure> {
    let mut failures = Vec::new();
    for commit in commits {
        if !commit.has_signoff {
            failures.push(CommitFailure {
                short_sha: commit.short_sha.clone(),
                subject: commit.subject.clone(),
                reason: "missing `Signed-off-by` trailer".to_string(),
            });
        }
        if require_verified {
            // Strict mode: GitHub must report the signature as verified.
            if commit.github_verified != Some(true) {
                failures.push(CommitFailure {
                    short_sha: commit.short_sha.clone(),
                    subject: commit.subject.clone(),
                    reason: "signature is not GitHub-\"Verified\"".to_string(),
                });
            }
        } else {
            // Default/local mode: a signature must be present and not bad.
            // Presence comes from the commit header, not `%G?` (see
            // `CommitInfo::has_signature`); of the `%G?` states only `B`
            // (bad) fails a present signature.
            if !commit.has_signature {
                failures.push(CommitFailure {
                    short_sha: commit.short_sha.clone(),
                    subject: commit.subject.clone(),
                    reason: "commit is not signed".to_string(),
                });
            } else if commit.signature_status == 'B' {
                failures.push(CommitFailure {
                    short_sha: commit.short_sha.clone(),
                    subject: commit.subject.clone(),
                    reason: "commit has a bad signature".to_string(),
                });
            }
        }
    }
    failures
}

/// Whether a commit message body contains a `Signed-off-by` trailer.
///
/// We accept any line that begins (ignoring leading whitespace) with the
/// case-insensitive `signed-off-by:` token. This is deliberately more lenient
/// than git's own trailer-block detection (which additionally requires the
/// trailer to sit in the final blank-line-separated paragraph): for a DCO
/// gate the looser match is sufficient and cannot miss a real trailer.
fn body_has_signoff(message: &str) -> bool {
    message.lines().any(|line| {
        line.trim_start()
            .to_ascii_lowercase()
            .starts_with("signed-off-by:")
    })
}

/// Whether a raw commit object (`git cat-file commit <sha>`) carries a
/// signature header.
///
/// Only the header block is read — it ends at the first blank line — so a
/// commit message that mentions `gpgsig` cannot pass for a signature. git
/// writes `gpgsig` for SHA-1 signatures (OpenPGP, SSH and X.509 alike) and
/// `gpgsig-sha256` for SHA-256 repositories.
fn header_has_signature(raw_commit: &str) -> bool {
    raw_commit
        .lines()
        .take_while(|line| !line.is_empty())
        .any(|line| line.starts_with("gpgsig ") || line.starts_with("gpgsig-sha256 "))
}

/// Run `git` with the given args and return trimmed stdout, failing on a
/// non-zero exit.
fn git(args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .args(args)
        .output()
        .with_context(|| format!("failed to run `git {}`", args.join(" ")))?;
    if !output.status.success() {
        bail!(
            "`git {}` failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// Collect the commits in `<base>..HEAD` into structured [`CommitInfo`] records.
///
/// When `require_verified` is set, each commit is additionally queried against
/// the GitHub API for its `verification.verified` status.
fn collect_commits(base: &str, require_verified: bool) -> Result<Vec<CommitInfo>> {
    collect_commits_with(&git, base, require_verified)
}

/// [`collect_commits`] with the `git` runner injected, so a test can run the
/// same git reads against a scratch repository with its own configuration.
fn collect_commits_with(
    git: &dyn Fn(&[&str]) -> Result<String>,
    base: &str,
    require_verified: bool,
) -> Result<Vec<CommitInfo>> {
    let range = format!("{base}..HEAD");
    // One line per commit: "<short-sha> <full-sha> <signature-status>". `%h` is
    // the abbreviated hash (for reporting), `%H` the full hash (for the API and
    // for fetching the message/subject separately to avoid delimiter ambiguity),
    // and `%G?` a single character.
    let listing = git(&["log", "--format=%h %H %G?", &range])?;

    let repo_slug = if require_verified {
        Some(github_repo_slug()?)
    } else {
        None
    };

    let mut commits = Vec::new();
    for line in listing.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.splitn(3, ' ');
        let (Some(short_sha), Some(full_sha), Some(status)) =
            (fields.next(), fields.next(), fields.next())
        else {
            return Err(anyhow!("unexpected `git log` line: {line:?}"));
        };
        let short_sha = short_sha.to_string();
        let signature_status = status.trim().chars().next().unwrap_or('N');

        let subject = git(&["log", "-1", "--format=%s", full_sha])?;
        let message = git(&["log", "-1", "--format=%B", full_sha])?;
        let raw_commit = git(&["cat-file", "commit", full_sha])?;

        let github_verified = match &repo_slug {
            Some(slug) => Some(verified_via_github(slug, full_sha)?),
            None => None,
        };

        commits.push(CommitInfo {
            short_sha,
            subject,
            has_signature: header_has_signature(&raw_commit),
            signature_status,
            github_verified,
            has_signoff: body_has_signoff(&message),
        });
    }
    Ok(commits)
}

/// Derive the `owner/repo` slug from `GITHUB_REPOSITORY` (set on GitHub-hosted
/// runners) or, failing that, from the `origin` remote URL.
fn github_repo_slug() -> Result<String> {
    if let Ok(slug) = std::env::var("GITHUB_REPOSITORY")
        && !slug.trim().is_empty()
    {
        return Ok(slug.trim().to_string());
    }
    let url = git(&["remote", "get-url", "origin"])?;
    parse_repo_slug(&url)
        .ok_or_else(|| anyhow!("could not derive owner/repo from origin URL {url:?}"))
}

/// Parse an `owner/repo` slug from a GitHub remote URL (HTTPS or SSH form).
fn parse_repo_slug(url: &str) -> Option<String> {
    let url = url.trim().trim_end_matches('/');
    let tail = url
        .rsplit_once("github.com/")
        .map(|(_, tail)| tail)
        .or_else(|| url.rsplit_once("github.com:").map(|(_, tail)| tail))?;
    let tail = tail.strip_suffix(".git").unwrap_or(tail);
    if tail.split('/').count() == 2 && !tail.contains(' ') {
        Some(tail.to_string())
    } else {
        None
    }
}

/// Query GitHub for whether a commit's signature is `verified`, via the
/// preinstalled, token-authenticated `gh` CLI.
fn verified_via_github(repo_slug: &str, full_sha: &str) -> Result<bool> {
    let endpoint = format!("/repos/{repo_slug}/commits/{full_sha}");
    let output = Command::new("gh")
        .args(["api", &endpoint, "--jq", ".commit.verification.verified"])
        .output()
        .context("failed to run `gh api` (is the GitHub CLI installed and authenticated?)")?;
    if !output.status.success() {
        bail!(
            "`gh api {endpoint}` failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    match stdout.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        // `null`/empty means the field was absent — typically because the commit
        // is not (yet) visible on GitHub. Surface that distinctly rather than
        // reporting it as an unverified signature.
        other => bail!(
            "`gh api {endpoint}` returned {other:?} for `verification.verified`; \
             the commit may not be pushed to GitHub yet"
        ),
    }
}

/// Remediation guidance printed when commits fail, tailored to the mode.
fn remediation(require_verified: bool) -> String {
    let mut text = String::from(
        "\nTo fix:\n\
         - Sign-off: amend with `git commit -s --amend` (one commit) or\n  \
           `git rebase --signoff <base>` (a range), then re-push.\n\
         - Signing: enable commit signing once, e.g. SSH signing:\n      \
           git config --global gpg.format ssh\n      \
           git config --global user.signingkey ~/.ssh/id_ed25519.pub\n      \
           git config --global commit.gpgsign true\n  \
           (or GPG: set `user.signingkey` to your GPG key id and\n   \
           `git config --global commit.gpgsign true`), then re-sign with\n   \
           `git rebase --exec 'git commit --amend --no-edit -S' <base>`.\n",
    );
    if require_verified {
        text.push_str(
            "- GitHub \"Verified\": register your signing key on GitHub\n  \
             (Settings > SSH and GPG keys) and make sure your committer email is\n  \
             a verified email on your GitHub account.\n",
        );
    }
    text
}

/// Entry point for the `verify-commits` subcommand.
pub fn run(base: Option<String>, require_verified: bool) -> Result<()> {
    let base = base.unwrap_or_else(|| {
        // In CI, prefer the PR base branch when GitHub provides it.
        std::env::var("GITHUB_BASE_REF")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .map_or_else(detect_base, |branch| format!("origin/{branch}"))
    });

    let commits = collect_commits(&base, require_verified)?;
    if commits.is_empty() {
        println!("verify-commits: no commits in {base}..HEAD; nothing to check.");
        return Ok(());
    }

    let failures = evaluate_commits(&commits, require_verified);
    if failures.is_empty() {
        println!(
            "verify-commits: all {} commit(s) in {base}..HEAD are signed and signed-off.",
            commits.len()
        );
        return Ok(());
    }

    eprintln!(
        "verify-commits: {} check(s) failed in {base}..HEAD:\n",
        failures.len()
    );
    for failure in &failures {
        eprintln!(
            "  {} {}\n    -> {}",
            failure.short_sha, failure.subject, failure.reason
        );
    }
    eprint!("{}", remediation(require_verified));
    bail!("commit signature/sign-off enforcement failed");
}

/// Entry point for the `--check-config` mode: assert that commit signing is
/// configured locally (used by the fast pre-commit hook).
pub fn check_config() -> Result<()> {
    // `--type=bool` normalizes git's truthy spellings (`true`/`1`/`yes`/`on`,
    // any case) to the literal `true`, matching what git itself treats as
    // "signing on". A plain `--get` would only catch the literal `true` and
    // wrongly report e.g. `commit.gpgsign = 1` as unconfigured.
    let gpgsign = git(&["config", "--type=bool", "--get", "commit.gpgsign"]).unwrap_or_default();
    let signingkey = git(&["config", "--get", "user.signingkey"]).unwrap_or_default();

    let signing_enabled = gpgsign.trim() == "true";
    let key_set = !signingkey.trim().is_empty();
    if signing_enabled && key_set {
        return Ok(());
    }

    eprintln!("verify-commits: commit signing is not configured.");
    if !signing_enabled {
        eprintln!("  -> `commit.gpgsign` is not set to `true`.");
    }
    if !key_set {
        eprintln!("  -> `user.signingkey` is not set.");
    }
    eprint!("{}", remediation(false));
    bail!("commit signing is not configured");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn commit(status: char, verified: Option<bool>, has_signoff: bool) -> CommitInfo {
        CommitInfo {
            short_sha: "abc1234".to_string(),
            subject: "example commit".to_string(),
            // A commit built from a `%G?` char alone carries a signature
            // header unless the char is `N`; tests for the case where the two
            // disagree build `CommitInfo` with `has_signature` set explicitly.
            has_signature: status != 'N',
            signature_status: status,
            github_verified: verified,
            has_signoff,
        }
    }

    #[test]
    fn empty_range_passes() {
        assert!(evaluate_commits(&[], false).is_empty());
        assert!(evaluate_commits(&[], true).is_empty());
    }

    #[test]
    fn signed_and_signed_off_passes_local() {
        let commits = [commit('G', None, true)];
        assert!(evaluate_commits(&commits, false).is_empty());
    }

    #[test]
    fn missing_signoff_fails() {
        let commits = [commit('G', None, false)];
        let failures = evaluate_commits(&commits, false);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].reason.contains("Signed-off-by"));
    }

    #[test]
    fn no_signature_fails_local() {
        let commits = [commit('N', None, true)];
        let failures = evaluate_commits(&commits, false);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].reason.contains("not signed"));
    }

    #[test]
    fn bad_signature_fails_local() {
        let commits = [commit('B', None, true)];
        let failures = evaluate_commits(&commits, false);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].reason.contains("bad signature"));
    }

    #[test]
    fn lenient_signature_states_pass_local() {
        // Local mode rejects a commit with no signature header, and a present
        // signature only when `%G?` reports it bad (`B`). Every other `%G?`
        // state — including expired (`X`/`Y`), revoked (`R`), and
        // can't-verify (`E`) keys — is intentionally accepted here; strict
        // mode (GitHub "Verified") is the gate that judges trust in CI.
        for status in ['G', 'U', 'E', 'X', 'Y', 'R'] {
            let commits = [commit(status, None, true)];
            assert!(
                evaluate_commits(&commits, false).is_empty(),
                "status {status:?} should pass in local mode"
            );
        }
    }

    #[test]
    fn unverifiable_present_signature_passes_local() {
        // An SSH-signed commit checked without `gpg.ssh.allowedSignersFile`
        // reads `N` from `%G?` although it carries a signature. Local mode
        // must not report it as unsigned.
        let commits = [CommitInfo {
            has_signature: true,
            ..commit('N', None, true)
        }];
        assert!(evaluate_commits(&commits, false).is_empty());
    }

    #[test]
    fn missing_signature_header_fails_local_whatever_g_reports() {
        // Presence is decided by the header alone: no header means unsigned
        // even if a `%G?` value suggested otherwise.
        let commits = [CommitInfo {
            has_signature: false,
            ..commit('G', None, true)
        }];
        let failures = evaluate_commits(&commits, false);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].reason.contains("not signed"));
    }

    // Header block of a real SSH-signed commit, as `git cat-file commit`
    // prints it (signature body shortened).
    const SSH_SIGNED_COMMIT: &str = "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n\
        parent 6acb5e33d454df260fa26be708e0f847c69cb3a8\n\
        author T <t@example.com> 1796030136 +0200\n\
        committer T <t@example.com> 1796030136 +0200\n\
        gpgsig -----BEGIN SSH SIGNATURE-----\n \
        U1NIU0lHAAAAAQAAADMAAAALc3NoLWVkMjU1MTkAAAAgS0tEuGdhpnWnaOt\n \
        -----END SSH SIGNATURE-----\n\
        \n\
        signed one\n";

    #[test]
    fn signature_header_detected_in_ssh_signed_commit() {
        assert!(header_has_signature(SSH_SIGNED_COMMIT));
    }

    #[test]
    fn signature_header_detected_for_sha256_repositories() {
        assert!(header_has_signature(
            "tree abc\nauthor A <a@example.com> 1 +0000\ngpgsig-sha256 -----BEGIN PGP SIGNATURE-----\n -----END PGP SIGNATURE-----\n\nmsg\n"
        ));
    }

    #[test]
    fn unsigned_commit_has_no_signature_header() {
        assert!(!header_has_signature(
            "tree abc\nauthor A <a@example.com> 1 +0000\ncommitter A <a@example.com> 1 +0000\n\nmsg\n"
        ));
    }

    #[test]
    fn gpgsig_in_message_body_is_not_a_signature() {
        assert!(!header_has_signature(
            "tree abc\nauthor A <a@example.com> 1 +0000\n\nmsg\n\ngpgsig -----BEGIN SSH SIGNATURE-----\n"
        ));
    }

    /// Run `git` in `repo` with the user's global and system configuration
    /// shut out, so what git reports does not depend on the machine.
    fn scratch_git(
        repo: &std::path::Path,
        global_config: &std::path::Path,
        args: &[&str],
        stdin: Option<&str>,
    ) -> Result<String> {
        use std::io::Write as _;
        use std::process::Stdio;
        let mut child = Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .env("GIT_CONFIG_GLOBAL", global_config)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_AUTHOR_NAME", "Dev")
            .env("GIT_AUTHOR_EMAIL", "dev@example.com")
            .env("GIT_AUTHOR_DATE", "1700000000 +0000")
            .env("GIT_COMMITTER_NAME", "Dev")
            .env("GIT_COMMITTER_EMAIL", "dev@example.com")
            .env("GIT_COMMITTER_DATE", "1700000000 +0000")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut pipe = child.stdin.take().expect("stdin is piped");
        pipe.write_all(stdin.unwrap_or_default().as_bytes())?;
        drop(pipe);
        let output = child.wait_with_output()?;
        if !output.status.success() {
            bail!(
                "`git {}` failed: {}",
                args.join(" "),
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    /// The reported bug end to end through the real git reads: in a
    /// repository with no `gpg.ssh.allowedSignersFile`, an SSH-signed commit
    /// and an unsigned one both read `N` from `%G?`, and only the unsigned one
    /// may fail.
    #[test]
    fn collect_commits_tells_an_unverifiable_ssh_signature_from_none() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let repo = dir.path().join("repo");
        let global_config = dir.path().join("empty-global-gitconfig");
        std::fs::write(&global_config, "")?;
        std::fs::create_dir(&repo)?;
        let run =
            |args: &[&str], stdin: Option<&str>| scratch_git(&repo, &global_config, args, stdin);

        run(&["init", "-q"], None)?;
        let tree = run(&["hash-object", "-t", "tree", "-w", "--stdin"], Some(""))?;
        let base = run(&["commit-tree", "-m", "base", &tree], None)?;
        let unsigned = run(
            &["commit-tree", "-p", &base, &tree],
            Some("unsigned\n\nSigned-off-by: Dev <dev@example.com>\n"),
        )?;
        // git cannot check an SSH signature without an allowed-signers file,
        // so the signature body is never read; the header is what matters.
        let signed_object = format!(
            "tree {tree}\nparent {unsigned}\n\
             author Dev <dev@example.com> 1700000000 +0000\n\
             committer Dev <dev@example.com> 1700000000 +0000\n\
             gpgsig -----BEGIN SSH SIGNATURE-----\n U1NIU0lHAAAAAQ==\n -----END SSH SIGNATURE-----\n\
             \nsigned\n\nSigned-off-by: Dev <dev@example.com>\n"
        );
        let signed = run(
            &["hash-object", "-t", "commit", "-w", "--stdin"],
            Some(&signed_object),
        )?;
        run(&["update-ref", "refs/heads/base", &base], None)?;
        run(&["update-ref", "HEAD", &signed], None)?;

        let commits = collect_commits_with(&|args| run(args, None), "base", false)?;
        let by_subject = |subject: &str| {
            commits
                .iter()
                .find(|commit| commit.subject == subject)
                .unwrap_or_else(|| panic!("commit {subject:?} collected: {commits:?}"))
        };
        assert_eq!(commits.len(), 2, "{commits:?}");
        let (signed_info, unsigned_info) = (by_subject("signed"), by_subject("unsigned"));
        // The fixture reproduces the bug's condition: `%G?` cannot tell them apart.
        assert_eq!(signed_info.signature_status, 'N');
        assert_eq!(unsigned_info.signature_status, 'N');
        assert!(signed_info.has_signature);
        assert!(!unsigned_info.has_signature);

        let failures = evaluate_commits(&commits, false);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert_eq!(failures[0].subject, "unsigned");
        assert!(failures[0].reason.contains("not signed"));
        Ok(())
    }

    #[test]
    fn unverified_fails_strict() {
        let commits = [commit('G', Some(false), true)];
        let failures = evaluate_commits(&commits, true);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].reason.contains("Verified"));
    }

    #[test]
    fn verified_and_signed_off_passes_strict() {
        let commits = [commit('G', Some(true), true)];
        assert!(evaluate_commits(&commits, true).is_empty());
    }

    #[test]
    fn strict_missing_github_verdict_fails() {
        // In strict mode a `None` verdict (the API was never consulted) must
        // not slip through as verified.
        let commits = [commit('G', None, true)];
        let failures = evaluate_commits(&commits, true);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].reason.contains("Verified"));
    }

    #[test]
    fn strict_ignores_local_signature_status() {
        // In strict mode the `%G?` char is irrelevant; only GitHub's verdict
        // and the sign-off matter.
        let commits = [commit('N', Some(true), true)];
        assert!(evaluate_commits(&commits, true).is_empty());
    }

    #[test]
    fn multiple_failures_reported_per_commit() {
        // Unsigned AND missing sign-off => two failures for one commit.
        let commits = [commit('N', None, false)];
        let failures = evaluate_commits(&commits, false);
        assert_eq!(failures.len(), 2);
    }

    #[test]
    fn signoff_detected_in_trailer() {
        assert!(body_has_signoff(
            "Subject\n\nBody text.\n\nSigned-off-by: Dev <dev@example.com>\n"
        ));
    }

    #[test]
    fn signoff_detection_is_case_insensitive() {
        assert!(body_has_signoff(
            "Subject\n\nsigned-off-by: Dev <dev@example.com>"
        ));
    }

    #[test]
    fn signoff_detected_with_leading_whitespace() {
        assert!(body_has_signoff(
            "Subject\n\n  Signed-off-by: Dev <dev@example.com>"
        ));
    }

    #[test]
    fn signoff_absent_is_detected() {
        assert!(!body_has_signoff("Subject\n\nNo trailer here."));
    }

    fn cands(items: &[(&str, usize)]) -> Vec<(String, usize)> {
        items.iter().map(|(n, c)| (n.to_string(), *c)).collect()
    }

    #[test]
    fn closest_base_prefers_release_branch_for_branch_cut_from_it() {
        let c = cands(&[("origin/main", 40), ("origin/release/v0.3.0", 1)]);
        assert_eq!(closest_base(&c), Some("origin/release/v0.3.0"));
    }

    #[test]
    fn closest_base_prefers_main_for_branch_cut_from_main() {
        let c = cands(&[("origin/main", 2), ("origin/release/v0.3.0", 30)]);
        assert_eq!(closest_base(&c), Some("origin/main"));
    }

    #[test]
    fn closest_base_ties_go_to_first_candidate() {
        let c = cands(&[("origin/main", 3), ("origin/release/v0.3.0", 3)]);
        assert_eq!(closest_base(&c), Some("origin/main"));
        assert_eq!(closest_base(&[]), None);
    }

    #[test]
    fn repo_slug_parsed_from_https_and_ssh() {
        assert_eq!(
            parse_repo_slug("https://github.com/ROCm/rocm-cli.git").as_deref(),
            Some("ROCm/rocm-cli")
        );
        assert_eq!(
            parse_repo_slug("git@github.com:ROCm/rocm-cli.git").as_deref(),
            Some("ROCm/rocm-cli")
        );
        assert_eq!(
            parse_repo_slug("https://github.com/ROCm/rocm-cli").as_deref(),
            Some("ROCm/rocm-cli")
        );
        assert_eq!(
            parse_repo_slug("ssh://git@github.com/ROCm/rocm-cli.git").as_deref(),
            Some("ROCm/rocm-cli")
        );
        assert_eq!(parse_repo_slug("https://example.com/not/github"), None);
    }
}
