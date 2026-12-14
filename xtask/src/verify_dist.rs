// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask verify-dist`: verify rocm-cli release dist assets before they are
//! published. For each archive it checks the asset name, the bundle contents
//! ([`crate::verify_dist_archive`]), the `.sha256` sidecar against the archive's
//! bytes, and the detached `.sig`; with `--require-exact-assets` it also rejects
//! stale publishable files in the directory.
//!
//! Which signing key a run verifies against, and whether it verifies at all, is
//! decided in [`crate::verify_dist_trust`]. `docs/release-trust.md` describes the
//! flags and what each guarantees.
//!
//! This is not `cargo xtask release-readiness`, the nightly GO/NO-GO summary in
//! [`crate::release_readiness`]; the two share only a word.
//!
//! This replaces a Python script (`scripts/release_readiness.py`). The checks,
//! their order and the messages for what passed are the script's, so the release
//! and nightly logs read as they always have: every line `run_with` writes starts
//! with `release readiness:`. The differences are deliberate:
//!
//! - The signature check runs in this process, through the code `cargo xtask
//!   verify` uses, so a run needs no `cargo` on the path to verify.
//! - `--self-test` and `--self-test-root` are gone; the cases are this module's
//!   tests, and run under `cargo test`.
//! - A failure is returned, and `main` prints it as `error: release readiness
//!   failed: ...` and exits 1; the script printed `release readiness failed: ...`
//!   without the `error: ` prefix and exited 1.
//! - A corrupt tar archive is rejected. The script stopped reading at an
//!   unreadable header that was not the archive's first and accepted the members
//!   before it, and ended a truncated gzip stream with a Python traceback.
//! - A checksum sidecar that is not UTF-8 text is a reported failure, with its
//!   path, where the script raised a decode error.
//! - A `.zip` whose central directory names one path in two records is rejected,
//!   as it was by the script's `infolist()` walk, but the message does not name
//!   the path: the `zip` crate keeps one record per name and reports only that a
//!   repeat exists (see [`crate::verify_dist_archive`]).
//! - A tar archive is read record by record, and a member's name and size are
//!   derived the way the script's Python `tarfile` derives them, not taken from
//!   the `tar` crate's own view of an entry (see [`crate::verify_dist_archive`]).
//!   Where the two cannot be made to agree the archive is rejected, which rejects
//!   some archives the script accepted: a pax global header that sets `path`,
//!   `size` or a `GNU.sparse.*` record, or that follows an entry's pax header or
//!   GNU long name; and an entry's pax header that repeats `path` or `size`, sets a
//!   `GNU.sparse.*` record, sets a `path` that a GNU long name contradicts, or sets
//!   a `size` other than the header's own. The script accepted these when the name
//!   or size they chose was harmless. A tar archive whose last record is a pax
//!   global header is rejected too, as the script's `tarfile` rejected it. So is a
//!   directory header that states a size, because `tarfile` reads the data blocks
//!   after one as headers where the gate skips them (the script rejected it when
//!   the blocks held an unsafe entry), and a GNU sparse entry, whose size
//!   `tarfile` takes from a field the gate does not read (the script accepted one
//!   whose size was harmless).
//! - Cases the crate's view got wrong are now read as `tarfile` reads them, so the
//!   gate no longer takes archives the script rejected: a pax header, GNU long name
//!   or GNU long link without GNU or ustar magic, or a Solaris `X` pax header, is
//!   applied to the next entry; a ustar `prefix` is joined to the name whatever the
//!   header's magic; a GNU long name ends at its first NUL; and an entry with a NUL
//!   type byte whose own header name ends in a slash is a directory, not a regular
//!   file.
//! - A member name must be one string to the script's Python, or the archive is
//!   rejected (the invariant in [`crate::verify_dist_archive`]): a tar or zip name
//!   that is not valid UTF-8 or holds a NUL, and a zip name that is neither ASCII
//!   nor flagged UTF-8, ends in a backslash, or belongs to an entry with a Unicode
//!   Path extra field. The gate used to judge a lossy or differently decoded copy,
//!   so it accepted a bundle split across two roots that differ in a non-UTF-8
//!   byte and a zip name repeated after a NUL, which the script rejected. It now
//!   also rejects some archives the script accepted: a bundle whose single root is
//!   not UTF-8, an unflagged non-ASCII zip name, and a name ending in a backslash.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result, anyhow, bail};
use regex::Regex;

use crate::verify_dist_archive::validate_archive_contents;
use crate::verify_dist_trust::{
    Env, REQUIRE_PRODUCTION_TRUST_ENV, REQUIRE_SIGNATURE_ENV, Verify, env_is_truthy,
    resolve_verification, validate_production_trust, verify_signature,
};

const ARCHIVE_SUFFIXES: [&str; 2] = [".tar.gz", ".zip"];

/// Arguments of `cargo xtask verify-dist`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory containing release archives.
    #[arg(long, default_value = "dist")]
    dist: PathBuf,
    /// Archive file name under --dist to validate. Repeat to check selected
    /// assets only.
    #[arg(long = "asset", action = clap::ArgAction::Append)]
    assets: Vec<String>,
    /// Require every archive to carry a detached signature that verifies against
    /// the release signing public key.
    #[arg(long)]
    require_signatures: bool,
    /// Verify detached signatures with this public key instead of the one named
    /// by ROCM_CLI_SIGNING_PUBLIC_KEY_PATH or ROCM_CLI_SIGNING_PUBLIC_KEY_PEM.
    #[arg(long)]
    public_key: Option<PathBuf>,
    /// Require explicit owner-provided production trust root inputs.
    #[arg(long)]
    require_production_trust: bool,
    /// Require rocm-cli release asset names such as
    /// rocm-cli-v1.2.3-linux-amd64.tar.gz.
    #[arg(long)]
    require_rocm_asset_names: bool,
    /// Reject stale publishable release files under --dist that are not named by
    /// --asset.
    #[arg(long)]
    require_exact_assets: bool,
}

/// What one release check is asked to enforce, after the flags and the
/// environment have been combined.
struct ReleaseCheck<'a> {
    assets: &'a [String],
    require_signatures: bool,
    verify: bool,
    public_key: Option<&'a Path>,
    require_production_trust: bool,
    require_rocm_asset_names: bool,
    require_exact_assets: bool,
}

pub fn run(args: &Args) -> Result<()> {
    let env = |name: &str| std::env::var_os(name);
    let mut verify = |archive: &Path, signature: &Path, key: Option<&Path>| {
        crate::signing::verify(key, archive, signature)
    };
    let stdout = std::io::stdout();
    run_with(args, &env, &mut verify, &mut stdout.lock())
}

/// The whole run, with the environment, the signature check and the output
/// injected, so a test drives it end to end.
fn run_with(args: &Args, env: Env, verify: Verify, out: &mut dyn Write) -> Result<()> {
    let outcome = (|| -> Result<Vec<String>> {
        let require_signatures =
            args.require_signatures || env_is_truthy(env, REQUIRE_SIGNATURE_ENV);
        let require_production_trust =
            args.require_production_trust || env_is_truthy(env, REQUIRE_PRODUCTION_TRUST_ENV);
        let key = resolve_verification(
            env,
            require_signatures,
            require_production_trust,
            args.public_key.as_deref(),
        )?;
        if let Some(key) = &key {
            // Printed now, not collected with the messages that are only written
            // on success: a run that fails verification is the one that most needs
            // to say which key it used.
            writeln!(
                out,
                "release readiness: signature verification key: {}",
                key.source
            )?;
            out.flush()?;
        }
        validate_release(
            &args.dist,
            &ReleaseCheck {
                assets: &args.assets,
                require_signatures,
                verify: key.is_some(),
                public_key: key.as_ref().and_then(|key| key.path.as_deref()),
                require_production_trust,
                require_rocm_asset_names: args.require_rocm_asset_names,
                require_exact_assets: args.require_exact_assets,
            },
            env,
            verify,
        )
    })();
    let messages = outcome.map_err(|error| anyhow!("release readiness failed: {error:#}"))?;
    for message in messages {
        writeln!(out, "release readiness: {message}")?;
    }
    writeln!(out, "release readiness: ok")?;
    Ok(())
}

/// The entries of a directory, each failure naming the path.
fn list_dir(dir: &Path) -> Result<fs::ReadDir> {
    fs::read_dir(dir).with_context(|| format!("failed to list {}", dir.display()))
}

fn read_file(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("failed to read {}", path.display()))
}

fn file_len(path: &Path) -> Result<u64> {
    Ok(fs::metadata(path)
        .with_context(|| format!("failed to read the size of {}", path.display()))?
        .len())
}

fn file_name_of(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn is_archive(name: &str) -> bool {
    let lower = name.to_lowercase();
    ARCHIVE_SUFFIXES
        .iter()
        .any(|suffix| lower.ends_with(suffix))
}

/// An asset named on the command line must be a plain archive file name, so it
/// cannot reach outside the dist directory.
fn validate_requested_asset_name(name: &str) -> Result<()> {
    if name.is_empty() || name == "." || name == ".." {
        bail!("asset name must be a file name, got: {name:?}");
    }
    if name.contains('/') || name.contains('\\') {
        bail!("asset name must not contain path separators: {name}");
    }
    if name.contains(':') {
        bail!("asset name must not contain drive or URI separators: {name}");
    }
    if Path::new(name)
        .file_name()
        .map(|plain| plain.to_string_lossy())
        != Some(name.into())
    {
        bail!("asset name must be a plain file name: {name}");
    }
    if !is_archive(name) {
        bail!("asset name is not a supported release archive: {name}");
    }
    Ok(())
}

/// The archive a publishable file belongs to: the archive itself, or the archive
/// a `.sha256` or `.sig` sidecar sits next to. `None` for anything else.
fn publishable_asset_base_name(name: &str) -> Option<String> {
    if is_archive(name) {
        return Some(name.to_owned());
    }
    let lower = name.to_lowercase();
    for sidecar_suffix in [".sha256", ".sig"] {
        if lower.ends_with(sidecar_suffix) {
            let base = &name[..name.len() - sidecar_suffix.len()];
            if is_archive(base) {
                return Some(base.to_owned());
            }
        }
    }
    None
}

/// With `--require-exact-assets`, the publishable files in `dist` must be exactly
/// the named archives and their sidecars: no stale archive, no orphan sidecar,
/// none missing.
fn validate_exact_dist_assets(
    dist: &Path,
    archives: &[PathBuf],
    expect_signatures: bool,
) -> Result<Vec<String>> {
    if !dist.is_dir() {
        bail!("dist directory does not exist: {}", dist.display());
    }
    let mut expected: BTreeSet<String> = BTreeSet::new();
    for archive in archives {
        let name = file_name_of(archive);
        expected.insert(format!("{name}.sha256"));
        if expect_signatures {
            expected.insert(format!("{name}.sig"));
        }
        expected.insert(name);
    }
    let mut publishable: BTreeSet<String> = BTreeSet::new();
    for entry in list_dir(dist)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let name = file_name_of(&path);
        if publishable_asset_base_name(&name).is_some() {
            publishable.insert(name);
        }
    }
    let extra: Vec<&str> = publishable
        .difference(&expected)
        .map(String::as_str)
        .collect();
    if !extra.is_empty() {
        bail!(
            "dist contains unverified publishable asset(s): {}",
            extra.join(", ")
        );
    }
    let missing: Vec<&str> = expected
        .difference(&publishable)
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        bail!(
            "dist is missing expected publishable asset(s): {}",
            missing.join(", ")
        );
    }
    Ok(vec![format!(
        "exact dist asset set ok: {} file(s)",
        expected.len()
    )])
}

/// `rocm-cli[-<version>|-nightly[-<date>-<sha>]]-<os>-amd64.<ext>`, with a
/// `.tar.gz` for Linux and a `.zip` for Windows.
fn validate_rocm_release_asset_name(name: &str) -> Result<()> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `the_asset_name_pattern_accepts_release_nightly_and_alias_names` \
                  compiles it on every test run"
    )]
    static ASSET_NAME: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^rocm-cli-(?:(?:v[0-9][A-Za-z0-9._+-]*|nightly(?:-[0-9]{8}-[0-9A-Fa-f]+)?)-)?(?P<os>linux|windows)-amd64(?P<suffix>\.tar\.gz|\.zip)$",
        )
        .expect("static pattern")
    });
    let Some(captures) = ASSET_NAME.captures(name) else {
        bail!("release archive name is not a supported rocm-cli asset name: {name}");
    };
    let (platform, suffix) = (&captures["os"], &captures["suffix"]);
    if platform == "linux" && suffix != ".tar.gz" {
        bail!("Linux release archive must be .tar.gz: {name}");
    }
    if platform == "windows" && suffix != ".zip" {
        bail!("Windows release archive must be .zip: {name}");
    }
    Ok(())
}

/// The digest and the optional recorded file name from a `sha256sum`-style sidecar.
fn parse_sha256_sidecar(path: &Path) -> Result<(String, Option<String>)> {
    if !path.is_file() {
        bail!("missing checksum sidecar: {}", path.display());
    }
    let text = String::from_utf8(read_file(path)?)
        .map_err(|_| anyhow!("checksum sidecar is not UTF-8 text: {}", path.display()))?;
    let Some(first) = text.lines().map(str::trim).find(|line| !line.is_empty()) else {
        bail!("checksum sidecar is empty: {}", path.display());
    };
    let mut parts = first.split_whitespace();
    let digest = parts.next().unwrap_or_default().to_lowercase();
    if digest.len() != 64
        || !digest
            .chars()
            .all(|ch| ch.is_ascii_digit() || ('a'..='f').contains(&ch))
    {
        bail!(
            "checksum sidecar does not start with a sha256 digest: {}",
            path.display()
        );
    }
    Ok((digest, parts.next().map(str::to_owned)))
}

fn sidecar_path(archive: &Path, suffix: &str) -> PathBuf {
    let mut name = archive.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Every check one archive goes through, in order, with the messages for the ones
/// that passed.
fn validate_archive(archive: &Path, check: &ReleaseCheck, verify: Verify) -> Result<Vec<String>> {
    let name = file_name_of(archive);
    let mut messages = Vec::new();
    if !archive.is_file() {
        bail!("missing archive: {}", archive.display());
    }
    if file_len(archive)? == 0 {
        bail!("archive is empty: {}", archive.display());
    }
    if check.require_rocm_asset_names {
        validate_rocm_release_asset_name(&name)?;
        messages.push(format!("asset name ok: {name}"));
    }
    messages.extend(validate_archive_contents(archive)?);

    let sidecar = sidecar_path(archive, ".sha256");
    let (expected, recorded_name) = parse_sha256_sidecar(&sidecar)?;
    let actual = rocm_core::crypto::sha256_hex(read_file(archive)?);
    if expected != actual {
        bail!("checksum mismatch for {name}: sidecar={expected} actual={actual}");
    }
    if let Some(recorded) = recorded_name
        && Path::new(&recorded)
            .file_name()
            .map(|plain| plain.to_string_lossy())
            != Some(name.as_str().into())
    {
        bail!(
            "checksum sidecar {} names {recorded}, expected {name}",
            file_name_of(&sidecar)
        );
    }
    messages.push(format!("checksum ok: {name}"));

    let signature = sidecar_path(archive, ".sig");
    if check.require_signatures || check.verify {
        if !signature.is_file() {
            bail!("missing signature sidecar: {}", signature.display());
        }
        if file_len(&signature)? == 0 {
            bail!("signature sidecar is empty: {}", signature.display());
        }
        messages.push(format!("signature present: {name}.sig"));
    }
    if check.verify {
        verify_signature(verify, archive, &signature, check.public_key)?;
        messages.push(format!("signature verified: {name}"));
    }
    Ok(messages)
}

/// The archives to check: the named assets under `dist`, or every archive there.
fn discover_archives(dist: &Path, asset_names: &[String]) -> Result<Vec<PathBuf>> {
    if !asset_names.is_empty() {
        let mut seen = BTreeSet::new();
        for name in asset_names {
            validate_requested_asset_name(name)?;
            if !seen.insert(name.as_str()) {
                bail!("asset name was requested more than once: {name}");
            }
        }
        return Ok(asset_names.iter().map(|name| dist.join(name)).collect());
    }
    if !dist.is_dir() {
        bail!("dist directory does not exist: {}", dist.display());
    }
    let mut archives = Vec::new();
    for entry in list_dir(dist)? {
        let path = entry?.path();
        if path.is_file() && is_archive(&file_name_of(&path)) {
            archives.push(path);
        }
    }
    archives.sort_by_key(|path| file_name_of(path));
    if archives.is_empty() {
        bail!("no release archives found in {}", dist.display());
    }
    Ok(archives)
}

/// Check every archive in a release, plus the exact asset set and the production
/// trust inputs when asked, returning the messages for what passed.
fn validate_release(
    dist: &Path,
    check: &ReleaseCheck,
    env: Env,
    verify: Verify,
) -> Result<Vec<String>> {
    let archives = discover_archives(dist, check.assets)?;
    let mut messages = Vec::new();
    if check.require_exact_assets {
        if check.assets.is_empty() {
            bail!("--require-exact-assets requires at least one --asset");
        }
        messages.extend(validate_exact_dist_assets(
            dist,
            &archives,
            check.require_signatures || check.verify,
        )?);
    }
    for archive in &archives {
        messages.extend(validate_archive(archive, check, verify)?);
    }
    if check.require_production_trust {
        messages.extend(validate_production_trust(env)?);
    }
    Ok(messages)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::verify_dist_archive::fixtures::{
        add_tar_file, create_test_tar, create_test_zip, finish_tar, new_tar,
    };
    use crate::verify_dist_trust::fixtures::env_of;
    use crate::verify_dist_trust::{SIGNING_PUBLIC_KEY_ENV, SIGNING_PUBLIC_KEY_PATH_ENV};

    const PLACEHOLDER_SIG: &[u8] = b"detached signature placeholder\n";
    const INLINE_PEM: &str = "-----BEGIN PUBLIC KEY-----\nself-test\n";

    /// Write the `sha256sum`-style sidecar for `archive`, recording `as_name`.
    fn write_sha(archive: &Path, as_name: Option<&str>) {
        let name = as_name.map_or_else(|| file_name_of(archive), str::to_owned);
        let digest = rocm_core::crypto::sha256_hex(fs::read(archive).expect("read archive"));
        fs::write(
            sidecar_path(archive, ".sha256"),
            format!("{digest}  {name}\n"),
        )
        .expect("sidecar");
    }

    fn write_placeholder_sig(archive: &Path) {
        fs::write(sidecar_path(archive, ".sig"), PLACEHOLDER_SIG).expect("sig");
    }

    /// An archive plus its sidecars, with a placeholder `.sig` (never verified).
    fn signed_linux(dist: &Path, name: &str) -> PathBuf {
        let archive = dist.join(name);
        create_test_tar(&archive, name.trim_end_matches(".tar.gz"));
        write_sha(&archive, None);
        write_placeholder_sig(&archive);
        archive
    }

    fn signed_windows(dist: &Path, name: &str) -> PathBuf {
        let archive = dist.join(name);
        create_test_zip(&archive, name.trim_end_matches(".zip"));
        write_sha(&archive, None);
        write_placeholder_sig(&archive);
        archive
    }

    fn names(archives: &[&PathBuf]) -> Vec<String> {
        archives
            .iter()
            .map(|archive| file_name_of(archive))
            .collect()
    }

    /// `validate_release` with signature presence required and no verification,
    /// the combination the flags can no longer produce on their own: it checks the
    /// presence half of the rule and the name, checksum and content rules around it.
    fn presence_check(assets: &[String]) -> ReleaseCheck<'_> {
        ReleaseCheck {
            assets,
            require_signatures: true,
            verify: false,
            public_key: None,
            require_production_trust: false,
            require_rocm_asset_names: false,
            require_exact_assets: false,
        }
    }

    fn release(dist: &Path, check: &ReleaseCheck) -> Result<Vec<String>> {
        let env = env_of(&[]);
        let mut verify = |_: &Path, _: &Path, _: Option<&Path>| Ok(());
        validate_release(dist, check, &env, &mut verify)
    }

    fn rejection(dist: &Path, check: &ReleaseCheck) -> String {
        format!(
            "{:#}",
            release(dist, check).expect_err("the release is rejected")
        )
    }

    #[test]
    fn a_dist_with_signatures_present_is_accepted() {
        let dir = tempfile::tempdir().expect("scratch");
        signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        signed_windows(dir.path(), "rocm-cli-test-windows-amd64.zip");
        let messages = release(dir.path(), &presence_check(&[])).expect("accepted");
        assert!(
            messages
                .contains(&"signature present: rocm-cli-test-linux-amd64.tar.gz.sig".to_owned())
        );
        assert!(messages.contains(&"checksum ok: rocm-cli-test-windows-amd64.zip".to_owned()));
    }

    #[test]
    fn an_exact_dist_with_signatures_present_is_accepted() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = signed_linux(dir.path(), "rocm-cli-v1.2.3-linux-amd64.tar.gz");
        let windows = signed_windows(dir.path(), "rocm-cli-v1.2.3-windows-amd64.zip");
        let assets = names(&[&linux, &windows]);
        let messages = release(
            dir.path(),
            &ReleaseCheck {
                require_rocm_asset_names: true,
                require_exact_assets: true,
                ..presence_check(&assets)
            },
        )
        .expect("accepted");
        assert!(
            messages.contains(&"exact dist asset set ok: 6 file(s)".to_owned()),
            "{messages:?}"
        );
    }

    #[test]
    fn a_stale_archive_or_an_orphan_sidecar_fails_the_exact_set() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = signed_linux(dir.path(), "rocm-cli-v1.2.3-linux-amd64.tar.gz");
        let windows = signed_windows(dir.path(), "rocm-cli-v1.2.3-windows-amd64.zip");
        let assets = names(&[&linux, &windows]);
        let exact = ReleaseCheck {
            require_rocm_asset_names: true,
            require_exact_assets: true,
            ..presence_check(&assets)
        };

        let stale = signed_linux(dir.path(), "rocm-cli-v9.9.9-linux-amd64.tar.gz");
        let text = rejection(dir.path(), &exact);
        assert!(
            text.contains("dist contains unverified publishable asset(s)")
                && text.contains("rocm-cli-v9.9.9-linux-amd64.tar.gz"),
            "{text}"
        );
        for suffix in ["", ".sha256", ".sig"] {
            fs::remove_file(sidecar_path(&stale, suffix)).expect("remove");
        }

        let orphan = dir.path().join("rocm-cli-v9.9.9-windows-amd64.zip.sha256");
        fs::write(
            &orphan,
            format!("{}  rocm-cli-v9.9.9-windows-amd64.zip\n", "0".repeat(64)),
        )
        .expect("orphan");
        assert!(rejection(dir.path(), &exact).contains("rocm-cli-v9.9.9-windows-amd64.zip.sha256"));
        fs::remove_file(&orphan).expect("remove");
        release(dir.path(), &exact).expect("clean again");
    }

    #[test]
    fn a_publishable_file_the_exact_set_expects_but_dist_lacks_is_named() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = signed_linux(dir.path(), "rocm-cli-v1.2.3-linux-amd64.tar.gz");
        let assets = [file_name_of(&linux)];
        let exact = ReleaseCheck {
            require_exact_assets: true,
            ..presence_check(&assets)
        };
        fs::remove_file(sidecar_path(&linux, ".sig")).expect("remove");
        // `validate_release` applies the exact-set rule before it checks any archive,
        // so the missing signature is reported by that rule, naming the file, and not
        // as the archive's own "missing signature sidecar".
        let text = rejection(dir.path(), &exact);
        assert!(
            text.contains("dist is missing expected publishable asset(s): rocm-cli-v1.2.3-linux-amd64.tar.gz.sig"),
            "{text}"
        );
        // And exact assets need at least one named asset.
        let unnamed = ReleaseCheck {
            require_exact_assets: true,
            ..presence_check(&[])
        };
        assert!(
            rejection(dir.path(), &unnamed)
                .contains("--require-exact-assets requires at least one --asset")
        );
    }

    #[test]
    fn the_asset_name_pattern_accepts_release_nightly_and_alias_names() {
        for good in [
            "rocm-cli-v1.2.3-linux-amd64.tar.gz",
            "rocm-cli-v1.2.3-windows-amd64.zip",
            "rocm-cli-v1.2.3-rc.1+build-linux-amd64.tar.gz",
            "rocm-cli-nightly-20260602-abcdef0-linux-amd64.tar.gz",
            "rocm-cli-nightly-windows-amd64.zip",
            "rocm-cli-linux-amd64.tar.gz",
            "rocm-cli-windows-amd64.zip",
        ] {
            validate_rocm_release_asset_name(good)
                .unwrap_or_else(|error| panic!("{good}: {error:#}"));
        }
        for (bad, needle) in [
            (
                "rocm-cli-test-linux-amd64.tar.gz",
                "not a supported rocm-cli asset name",
            ),
            (
                "rocm-cli-v1.2.3-linux-amd64.zip",
                "Linux release archive must be .tar.gz",
            ),
            (
                "rocm-cli-v1.2.3-windows-amd64.tar.gz",
                "Windows release archive must be .zip",
            ),
            (
                "rocm-cli-v1.2.3-linux-amd64.tar.gz\n",
                "not a supported rocm-cli asset name",
            ),
            (
                "feature-branch-linux-amd64.tar.gz",
                "not a supported rocm-cli asset name",
            ),
            (
                "rocm-cli-vx-linux-amd64.tar.gz",
                "not a supported rocm-cli asset name",
            ),
            (
                "rocm-cli-nightly-2026-abcdef0-linux-amd64.tar.gz",
                "not a supported rocm-cli asset name",
            ),
        ] {
            let error = validate_rocm_release_asset_name(bad).expect_err(bad);
            assert!(format!("{error:#}").contains(needle), "{bad}: {error:#}");
        }
    }

    #[test]
    fn valid_rocm_asset_names_are_accepted_for_selected_assets() {
        let dir = tempfile::tempdir().expect("scratch");
        let assets = [
            signed_linux(dir.path(), "rocm-cli-v1.2.3-linux-amd64.tar.gz"),
            signed_windows(dir.path(), "rocm-cli-v1.2.3-windows-amd64.zip"),
            signed_linux(
                dir.path(),
                "rocm-cli-nightly-20260602-abcdef0-linux-amd64.tar.gz",
            ),
            signed_windows(dir.path(), "rocm-cli-nightly-windows-amd64.zip"),
        ];
        let names = names(&assets.iter().collect::<Vec<_>>());
        let messages = release(
            dir.path(),
            &ReleaseCheck {
                require_rocm_asset_names: true,
                ..presence_check(&names)
            },
        )
        .expect("accepted");
        assert!(messages.contains(&"asset name ok: rocm-cli-nightly-windows-amd64.zip".to_owned()));
    }

    #[test]
    fn a_malformed_asset_name_fails_when_names_are_required() {
        let dir = tempfile::tempdir().expect("scratch");
        signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        let assets = ["rocm-cli-test-linux-amd64.tar.gz".to_owned()];
        let text = rejection(
            dir.path(),
            &ReleaseCheck {
                require_rocm_asset_names: true,
                ..presence_check(&assets)
            },
        );
        assert!(
            text.contains("not a supported rocm-cli asset name"),
            "{text}"
        );
    }

    #[test]
    fn a_missing_or_empty_signature_is_rejected_when_signatures_are_required() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        fs::remove_file(sidecar_path(&linux, ".sig")).expect("remove");
        assert!(rejection(dir.path(), &presence_check(&[])).contains("missing signature sidecar"));
        fs::write(sidecar_path(&linux, ".sig"), b"").expect("empty");
        assert!(rejection(dir.path(), &presence_check(&[])).contains("signature sidecar is empty"));
        // Without the requirement the sidecar is not looked at.
        let relaxed = ReleaseCheck {
            require_signatures: false,
            ..presence_check(&[])
        };
        release(dir.path(), &relaxed).expect("not required");
    }

    #[test]
    fn a_wrong_checksum_or_a_sidecar_naming_another_file_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        let sidecar = sidecar_path(&linux, ".sha256");

        fs::write(
            &sidecar,
            format!("{}  rocm-cli-test-linux-amd64.tar.gz\n", "0".repeat(64)),
        )
        .expect("bad");
        assert!(
            rejection(dir.path(), &presence_check(&[]))
                .contains("checksum mismatch for rocm-cli-test-linux-amd64.tar.gz")
        );

        write_sha(&linux, Some("other-name.tar.gz"));
        assert!(
            rejection(dir.path(), &presence_check(&[]))
                .contains("names other-name.tar.gz, expected rocm-cli-test-linux-amd64.tar.gz")
        );

        // A recorded path is compared by its last component, and a bare digest with
        // no name is accepted.
        write_sha(&linux, Some("some/dir/rocm-cli-test-linux-amd64.tar.gz"));
        release(dir.path(), &presence_check(&[])).expect("path form accepted");
        let digest = rocm_core::crypto::sha256_hex(fs::read(&linux).expect("read"));
        fs::write(&sidecar, format!("{digest}\n")).expect("bare");
        release(dir.path(), &presence_check(&[])).expect("bare digest accepted");

        let not_hex = format!("{}\n", "G".repeat(64));
        let too_long = format!("{}\n", "a".repeat(65));
        for (content, needle) in [
            ("", "checksum sidecar is empty"),
            ("\n  \n", "checksum sidecar is empty"),
            ("not-a-digest  x\n", "does not start with a sha256 digest"),
            // All hex, but not 64 characters: the length is checked on its own.
            ("abcdef  x\n", "does not start with a sha256 digest"),
            (too_long.as_str(), "does not start with a sha256 digest"),
            (not_hex.as_str(), "does not start with a sha256 digest"),
        ] {
            fs::write(&sidecar, content).expect("write");
            let text = rejection(dir.path(), &presence_check(&[]));
            assert!(text.contains(needle), "{content:?}: {text}");
        }
        fs::remove_file(&sidecar).expect("remove");
        assert!(rejection(dir.path(), &presence_check(&[])).contains("missing checksum sidecar"));
    }

    #[test]
    fn an_uppercase_digest_is_accepted() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        let digest = rocm_core::crypto::sha256_hex(fs::read(&linux).expect("read")).to_uppercase();
        fs::write(
            sidecar_path(&linux, ".sha256"),
            format!("{digest}  rocm-cli-test-linux-amd64.tar.gz\n"),
        )
        .expect("upper");
        release(dir.path(), &presence_check(&[])).expect("accepted");
    }

    #[test]
    fn two_top_level_directories_fail_the_release() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = dir.path().join("rocm-cli-test-linux-amd64.tar.gz");
        let mut builder = new_tar(&linux);
        add_tar_file(&mut builder, "bad-a", "bin/rocm", true);
        add_tar_file(&mut builder, "bad-b", "bin/rocmd", true);
        finish_tar(builder);
        write_sha(&linux, None);
        write_placeholder_sig(&linux);
        assert!(
            rejection(dir.path(), &presence_check(&[])).contains("exactly one top-level directory")
        );
    }

    #[test]
    fn a_missing_empty_or_duplicated_archive_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let missing = ["rocm-cli-test-linux-amd64.tar.gz".to_owned()];
        assert!(rejection(dir.path(), &presence_check(&missing)).contains("missing archive"));
        fs::write(dir.path().join(&missing[0]), b"").expect("empty");
        assert!(rejection(dir.path(), &presence_check(&missing)).contains("archive is empty"));
        let doubled = [missing[0].clone(), missing[0].clone()];
        assert!(
            rejection(dir.path(), &presence_check(&doubled)).contains("requested more than once")
        );
        assert!(
            rejection(&dir.path().join("nowhere"), &presence_check(&[]))
                .contains("dist directory does not exist")
        );
        let empty_dir = tempfile::tempdir().expect("scratch");
        assert!(
            rejection(empty_dir.path(), &presence_check(&[])).contains("no release archives found")
        );
    }

    #[test]
    fn a_missing_explicit_asset_among_present_ones_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        let assets = [
            "rocm-cli-test-linux-amd64.tar.gz".to_owned(),
            "missing-installer-alias.tar.gz".to_owned(),
        ];
        let text = rejection(dir.path(), &presence_check(&assets));
        assert!(
            text.contains("missing archive") && text.contains("missing-installer-alias.tar.gz"),
            "{text}"
        );
    }

    #[test]
    fn an_asset_name_that_is_not_a_plain_archive_file_name_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        for (asset, needle) in [
            (
                "../rocm-cli-linux-amd64.tar.gz",
                "must not contain path separators",
            ),
            (
                "sub\\rocm-cli-linux-amd64.tar.gz",
                "must not contain path separators",
            ),
            ("C:rocm-cli-linux-amd64.tar.gz", "drive or URI separators"),
            ("https:rocm.zip", "drive or URI separators"),
            ("", "must be a file name"),
            (".", "must be a file name"),
            ("..", "must be a file name"),
            (
                "rocm-cli-linux-amd64.tar.xz",
                "not a supported release archive",
            ),
        ] {
            let assets = [asset.to_owned()];
            let text = rejection(dir.path(), &presence_check(&assets));
            assert!(text.contains(needle), "{asset:?}: {text}");
        }
    }

    #[test]
    fn only_archives_and_their_sidecars_are_publishable() {
        for (name, base) in [
            ("a.tar.gz", Some("a.tar.gz")),
            ("a.ZIP", Some("a.ZIP")),
            ("a.tar.gz.sha256", Some("a.tar.gz")),
            ("a.zip.SIG", Some("a.zip")),
            ("notes.txt", None),
            ("a.sha256", None),
            ("a.tar.xz.sig", None),
        ] {
            assert_eq!(publishable_asset_base_name(name).as_deref(), base, "{name}");
        }
    }

    // --- production trust, through the release check ---

    #[test]
    fn production_trust_is_checked_only_when_required() {
        let dir = tempfile::tempdir().expect("scratch");
        signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        // Nothing is configured, so asking for production trust fails...
        let required = ReleaseCheck {
            require_production_trust: true,
            ..presence_check(&[])
        };
        assert!(rejection(dir.path(), &required).contains("production trust requires"));
        // ...and not asking does not look at it.
        release(dir.path(), &presence_check(&[])).expect("not required");
    }

    // --- the whole run ---

    struct Run {
        result: Result<()>,
        stdout: String,
        verified: Vec<(PathBuf, Option<PathBuf>)>,
    }

    /// Drive `run_with` end to end with a recording verifier.
    fn run_cli(dist: &Path, flags: &[&str], env: &[(&str, &str)], verification_fails: bool) -> Run {
        let mut argv = vec![
            "xtask",
            "verify-dist",
            "--dist",
            dist.to_str().expect("utf-8 path"),
        ];
        argv.extend_from_slice(flags);
        let cli = <crate::Cli as clap::Parser>::try_parse_from(argv).expect("the arguments parse");
        let crate::Command::VerifyDist(args) = cli.command else {
            panic!("expected verify-dist");
        };
        let env = env_of(env);
        let verified = RefCell::new(Vec::new());
        let mut verify = |archive: &Path, _signature: &Path, key: Option<&Path>| {
            verified
                .borrow_mut()
                .push((archive.to_path_buf(), key.map(Path::to_path_buf)));
            if verification_fails {
                bail!("stub: signature did not verify");
            }
            Ok(())
        };
        let mut out = Vec::new();
        let result = run_with(&args, &env, &mut verify, &mut out);
        Run {
            result,
            stdout: String::from_utf8(out).expect("utf-8 output"),
            verified: verified.into_inner(),
        }
    }

    fn gate_dist() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("scratch");
        signed_linux(dir.path(), "rocm-cli-test-linux-amd64.tar.gz");
        dir
    }

    fn error_text(run: &Run) -> String {
        format!("{:#}", run.result.as_ref().expect_err("the run fails"))
    }

    #[test]
    fn a_run_that_requires_signatures_with_no_key_refuses_and_says_why() {
        let dir = gate_dist();
        let run = run_cli(dir.path(), &["--require-signatures"], &[], false);
        let text = error_text(&run);
        // The reason matters, not just the failure: a run that skipped the gate and
        // failed for something unrelated would otherwise pass this.
        assert!(text.starts_with("release readiness failed: "), "{text}");
        assert!(
            text.contains("requires a release signing public key"),
            "{text}"
        );
        assert!(run.verified.is_empty());
    }

    #[test]
    fn a_named_key_file_that_is_not_there_stops_the_run_before_anything_is_verified() {
        let dir = gate_dist();
        let run = run_cli(
            dir.path(),
            &["--require-signatures"],
            &[(
                SIGNING_PUBLIC_KEY_PATH_ENV,
                "/nonexistent/configured-key.pem",
            )],
            false,
        );
        assert!(
            error_text(&run).contains("public key does not exist"),
            "{}",
            error_text(&run)
        );
        assert!(
            run.verified.is_empty(),
            "verification ran against a key that is not there"
        );
    }

    #[test]
    fn a_run_verifies_against_the_resolved_key_file_and_says_which_key_that_was() {
        let dir = gate_dist();
        let key_dir = tempfile::tempdir().expect("scratch");
        fs::write(key_dir.path().join("present-public-key.pem"), INLINE_PEM).expect("key");
        // Named with a `.` component, so that a path rewritten before it reaches the
        // verifier would differ from this one byte for byte.
        let key = key_dir.path().join(".").join("present-public-key.pem");
        assert_ne!(
            key.as_os_str(),
            key.canonicalize().expect("canonical").as_os_str()
        );
        let key_text = key.to_str().expect("utf-8 path");
        let run = run_cli(
            dir.path(),
            &["--require-signatures"],
            &[(SIGNING_PUBLIC_KEY_PATH_ENV, key_text)],
            false,
        );
        run.result.as_ref().expect("the run passes");
        assert_eq!(run.verified.len(), 1, "one archive, one verification");
        // The verifier must be handed the key the run reports, as named: when the key
        // is left out it falls back to the inline PEM and would check a different one.
        // `Path` equality ignores a `.` component, so the raw string is compared.
        assert_eq!(
            run.verified[0].1.as_deref().map(Path::as_os_str),
            Some(key.as_os_str())
        );
        assert!(
            run.stdout.contains(&format!(
                "release readiness: signature verification key: ${SIGNING_PUBLIC_KEY_PATH_ENV} ({key_text})\n"
            )),
            "{}",
            run.stdout
        );
        assert!(
            run.stdout.contains(
                "release readiness: signature verified: rocm-cli-test-linux-amd64.tar.gz\n"
            )
        );
        assert!(run.stdout.ends_with("release readiness: ok\n"));
    }

    #[test]
    fn the_key_line_is_written_even_when_verification_then_fails() {
        // docs/release-trust.md promises the line names the key the run used, and a
        // failed verification is when that matters most. Written with the messages
        // that only appear on success, it would be missing from exactly that run.
        let dir = gate_dist();
        let key_dir = tempfile::tempdir().expect("scratch");
        let key = key_dir.path().join("present-public-key.pem");
        fs::write(&key, INLINE_PEM).expect("key");
        let run = run_cli(
            dir.path(),
            &["--require-signatures"],
            &[(
                SIGNING_PUBLIC_KEY_PATH_ENV,
                key.to_str().expect("utf-8 path"),
            )],
            true,
        );
        let text = error_text(&run);
        assert!(text.contains("signature verification failed for rocm-cli-test-linux-amd64.tar.gz: stub: signature did not verify"), "{text}");
        assert_eq!(run.verified.len(), 1);
        assert!(
            run.stdout.contains("signature verification key:"),
            "{}",
            run.stdout
        );
        assert!(!run.stdout.contains("release readiness: ok"));
    }

    #[test]
    fn a_run_with_only_the_inline_pem_passes_no_key_file_and_names_the_pem() {
        // The source the release and nightly workflows actually use. The verifier
        // reads the PEM itself, so no key file exists to name.
        let dir = gate_dist();
        let run = run_cli(
            dir.path(),
            &["--require-signatures"],
            &[(SIGNING_PUBLIC_KEY_ENV, INLINE_PEM)],
            false,
        );
        run.result.as_ref().expect("the run passes");
        assert_eq!(run.verified.len(), 1);
        assert_eq!(
            run.verified[0].1, None,
            "an inline-PEM run named a key file"
        );
        assert!(
            run.stdout.contains(&format!(
                "release readiness: signature verification key: ${SIGNING_PUBLIC_KEY_ENV}\n"
            )),
            "{}",
            run.stdout
        );
    }

    #[test]
    fn a_key_in_the_environment_alone_does_not_make_a_run_verify() {
        let dir = gate_dist();
        let run = run_cli(
            dir.path(),
            &[],
            &[(SIGNING_PUBLIC_KEY_ENV, INLINE_PEM)],
            false,
        );
        run.result.as_ref().expect("a bare run is accepted");
        assert!(
            run.verified.is_empty(),
            "the PEM alone is no longer a trigger: {:?}",
            run.verified
        );
        assert!(!run.stdout.contains("signature verification key"));
        assert!(
            !run.stdout.contains("signature present"),
            "a bare run checks no signature"
        );
    }

    #[test]
    fn production_trust_and_a_named_public_key_each_make_the_run_verify() {
        let dir = gate_dist();
        let key_dir = tempfile::tempdir().expect("scratch");
        let key = key_dir.path().join("present-public-key.pem");
        fs::write(&key, INLINE_PEM).expect("key");
        let key_text = key.to_str().expect("utf-8 path");
        // `--require-production-trust` verifies, and then needs its own inputs.
        let run = run_cli(
            dir.path(),
            &["--require-production-trust"],
            &[(SIGNING_PUBLIC_KEY_PATH_ENV, key_text)],
            false,
        );
        assert_eq!(
            run.verified.len(),
            1,
            "the flag did not reach the verify decision"
        );
        assert!(
            error_text(&run).contains("production trust requires the runtime metadata public key")
        );
        // `--public-key` alone, with nothing in the environment.
        let run = run_cli(dir.path(), &["--public-key", key_text], &[], false);
        run.result.as_ref().expect("passes");
        assert_eq!(
            run.verified.len(),
            1,
            "--public-key did not reach the verify decision"
        );
        assert!(run.stdout.contains(&format!(
            "signature verification key: --public-key {key_text}"
        )));
    }

    #[test]
    fn a_named_public_key_does_not_satisfy_the_production_trust_inputs() {
        // `--public-key` resolves a key for verification with no variable set, but
        // the production trust check still requires the environment to name a
        // release signing key, as the script did. So the run verifies with the named
        // key and is then refused for the missing input.
        let dir = gate_dist();
        let key_dir = tempfile::tempdir().expect("scratch");
        let key = key_dir.path().join("present-public-key.pem");
        fs::write(&key, INLINE_PEM).expect("key");
        let run = run_cli(
            dir.path(),
            &[
                "--require-production-trust",
                "--public-key",
                key.to_str().expect("utf-8 path"),
            ],
            &[],
            false,
        );
        assert_eq!(run.verified.len(), 1, "the named key was used to verify");
        let text = error_text(&run);
        assert!(
            text.contains("production trust requires the release signing public key"),
            "{text}"
        );
    }

    #[test]
    fn a_crlf_terminated_sidecar_is_accepted() {
        // `Set-Content -Encoding ascii` in the Windows packaging steps writes CRLF
        // line endings.
        let dir = tempfile::tempdir().expect("scratch");
        let windows = signed_windows(dir.path(), "rocm-cli-test-windows-amd64.zip");
        let digest = rocm_core::crypto::sha256_hex(fs::read(&windows).expect("read"));
        fs::write(
            sidecar_path(&windows, ".sha256"),
            format!("{digest}  rocm-cli-test-windows-amd64.zip\r\n"),
        )
        .expect("crlf sidecar");
        release(dir.path(), &presence_check(&[])).expect("a CRLF sidecar is accepted");
        // A bare digest, with no recorded name, is read the same way.
        fs::write(sidecar_path(&windows, ".sha256"), format!("{digest}\r\n"))
            .expect("bare crlf sidecar");
        release(dir.path(), &presence_check(&[])).expect("a bare digest with CRLF is accepted");
    }

    #[test]
    fn the_environment_triggers_reach_the_gate_as_the_flags_do() {
        // The packaging steps of release.yml and nightly.yml set
        // `ROCM_CLI_REQUIRE_SIGNATURE: "1"`, and both workflows set
        // `ROCM_CLI_REQUIRE_PRODUCTION_TRUST` for the whole workflow from a
        // repository variable. Dropping either would stop a run with that variable set
        // from verifying: the consequence docs/release-trust.md spells out.
        let dir = gate_dist();
        let key_dir = tempfile::tempdir().expect("scratch");
        let key = key_dir.path().join("present-public-key.pem");
        fs::write(&key, INLINE_PEM).expect("key");
        let key_text = key.to_str().expect("utf-8 path");
        for trigger in [REQUIRE_SIGNATURE_ENV, REQUIRE_PRODUCTION_TRUST_ENV] {
            let run = run_cli(
                dir.path(),
                &[],
                &[(SIGNING_PUBLIC_KEY_PATH_ENV, key_text), (trigger, "1")],
                false,
            );
            assert_eq!(
                run.verified.len(),
                1,
                "{trigger}=1 did not make the run verify"
            );
        }
        // A falsy value is not a trigger.
        let run = run_cli(
            dir.path(),
            &[],
            &[
                (SIGNING_PUBLIC_KEY_PATH_ENV, key_text),
                (REQUIRE_SIGNATURE_ENV, "0"),
            ],
            false,
        );
        assert!(run.verified.is_empty());
    }

    #[test]
    fn repeated_asset_flags_each_name_one_archive() {
        let dir = tempfile::tempdir().expect("scratch");
        signed_linux(dir.path(), "rocm-cli-v1.2.3-linux-amd64.tar.gz");
        signed_windows(dir.path(), "rocm-cli-v1.2.3-windows-amd64.zip");
        let key_dir = tempfile::tempdir().expect("scratch");
        let key = key_dir.path().join("present-public-key.pem");
        fs::write(&key, INLINE_PEM).expect("key");
        let run = run_cli(
            dir.path(),
            &[
                "--require-signatures",
                "--asset",
                "rocm-cli-v1.2.3-linux-amd64.tar.gz",
                "--asset",
                "rocm-cli-v1.2.3-windows-amd64.zip",
                "--require-rocm-asset-names",
                "--require-exact-assets",
            ],
            &[(
                SIGNING_PUBLIC_KEY_PATH_ENV,
                key.to_str().expect("utf-8 path"),
            )],
            false,
        );
        run.result.as_ref().expect("passes");
        // Two archives, each with a checksum and a signature: the signatures are
        // part of the exact set because the run requires them.
        assert!(
            run.stdout
                .contains("release readiness: exact dist asset set ok: 6 file(s)\n"),
            "{}",
            run.stdout
        );
        assert_eq!(run.verified.len(), 2);
        assert!(
            run.stdout
                .contains("release readiness: asset name ok: rocm-cli-v1.2.3-windows-amd64.zip\n")
        );
    }

    /// A bundle staged, archived, checksummed and signed by the same functions
    /// `cargo xtask package` runs, from placeholder files and a generated key,
    /// passes `validate_release` with asset names, the exact asset set and signature
    /// verification all required, through the real [`crate::signing::verify`]; the
    /// same archive checked against a different public key is refused. It checks
    /// the versioned archive only: the workflow steps that copy it to the generic
    /// installer-facing name are not run here.
    #[test]
    fn a_bundle_built_by_xtask_package_passes_the_gate_that_follows_it() {
        let dir = tempfile::tempdir().expect("scratch");
        let dist = dir.path().join("dist");
        let (private_pem, public_pem) = rocm_core::generate_rsa_signing_keypair().expect("keypair");
        let platform = if cfg!(windows) { "windows" } else { "linux" };
        let dist_name = format!("rocm-cli-v1.2.3-{platform}-amd64");
        let archive =
            crate::package::build_signed_test_bundle(dir.path(), &dist, &dist_name, &private_pem);
        let key = dir.path().join("release-public.pem");
        fs::write(&key, &public_pem).expect("key");
        let archive_name = file_name_of(&archive);
        let args = [archive_name];

        let env = env_of(&[]);
        let mut verify = |archive: &Path, signature: &Path, key: Option<&Path>| {
            crate::signing::verify(key, archive, signature)
        };
        let messages = validate_release(
            &dist,
            &ReleaseCheck {
                assets: &args,
                require_signatures: true,
                verify: true,
                public_key: Some(&key),
                require_production_trust: false,
                require_rocm_asset_names: true,
                require_exact_assets: true,
            },
            &env,
            &mut verify,
        )
        .expect("a freshly packaged and signed bundle passes the release gate");
        assert!(
            messages
                .iter()
                .any(|m| m.starts_with("signature verified: ")),
            "{messages:?}"
        );

        // And a signature made with a different key does not.
        let (_, other_public) = rocm_core::generate_rsa_signing_keypair().expect("keypair");
        fs::write(&key, other_public).expect("other key");
        let error = validate_release(
            &dist,
            &ReleaseCheck {
                assets: &args,
                require_signatures: true,
                verify: true,
                public_key: Some(&key),
                require_production_trust: false,
                require_rocm_asset_names: true,
                require_exact_assets: true,
            },
            &env,
            &mut verify,
        )
        .expect_err("the wrong key does not verify");
        assert!(
            format!("{error:#}").contains("signature verification failed for"),
            "{error:#}"
        );
    }
}
