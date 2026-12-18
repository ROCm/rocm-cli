// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Build a release distribution bundle in pure Rust.
//!
//! Produces the same external artifact contract the former
//! `scripts/package-{linux,windows}-release` scripts did, from one
//! cross-platform command:
//!
//! * a top-level `<dist>/` directory holding `bin/rocm[.exe]`, `bin/rocmd[.exe]`,
//!   `README.md`, `LICENSE.TXT`, `THIRD_PARTY_NOTICES.txt`, and the platform
//!   installer (`install.sh` on Unix, `install.ps1` on Windows);
//! * an archive of that directory — `<dist>.tar.gz` on Unix, `<dist>.zip` on
//!   Windows — with the bundle directory as the single top-level entry, whose
//!   bytes depend only on the staged files and one timestamp (see
//!   [`archive`] and [`resolve_epoch`]);
//! * a `<archive>.sha256` sidecar in `sha256sum`/`Get-FileHash` syntax
//!   (`<lowercase-hex>  <archive-file-name>`, two spaces);
//! * a detached `<archive>.sig` when a signing key is configured.
//!
//! Signing inputs come from the environment for parity with the old scripts:
//! `ROCM_CLI_SIGNING_PRIVATE_KEY_PATH` (a PEM file) or
//! `ROCM_CLI_SIGNING_PRIVATE_KEY_PEM` (an inline PEM). Set
//! `ROCM_CLI_REQUIRE_SIGNATURE` to a truthy value to fail unless a key is
//! configured and a signature is produced.
//!
//! The archive timestamp is `SOURCE_DATE_EPOCH` when set, otherwise the commit
//! time of the checkout's `HEAD`; packaging fails if neither is available.

mod archive;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use rocm_core::sign_rsa_pkcs1_sha256_signature;

use crate::paths::{binary_name, release_binary_dir, workspace_root};

/// Files copied to the top level of the bundle directory, resolved relative to
/// the workspace root. The installer differs per platform; the rest are shared.
///
/// `THIRD_PARTY_NOTICES.txt` ships alongside `LICENSE.TXT` because the bundled
/// binaries statically link the third-party crates it attributes. Most of those
/// licenses (MIT, BSD, Apache-2.0) require their notice text to accompany the
/// distributed binary, so omitting it from the archive leaves the obligation
/// unmet no matter how current the copy in the repository is.
const SHARED_TOP_LEVEL_FILES: &[&str] = &["README.md", "LICENSE.TXT", "THIRD_PARTY_NOTICES.txt"];

/// Platform installer copied into the bundle. The bundle ships the installer for
/// the platform it targets, matching the archive format.
#[cfg(windows)]
const PLATFORM_INSTALLER: &str = "install.ps1";
#[cfg(not(windows))]
const PLATFORM_INSTALLER: &str = "install.sh";

/// Package the release binaries under `dist_name` into `output_dir`.
///
/// `output_dir` is resolved against the workspace root when relative.
/// `target_triple` selects `target/<triple>/release` binaries when set.
pub fn run(dist_name: &str, output_dir: &Path, target_triple: Option<&str>) -> Result<()> {
    let root = workspace_root()?;
    let output_root = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        root.join(output_dir)
    };
    let bin_dir = release_binary_dir(&root, target_triple);
    // Resolved before anything is staged, so a missing timestamp source fails
    // without leaving a half-built bundle behind.
    let source_date_epoch = source_date_epoch_value(std::env::var(SOURCE_DATE_EPOCH))?;
    let epoch = resolve_epoch(source_date_epoch, || head_commit_time(&root))?;

    let plan = BundlePlan::new(&root, &output_root, &bin_dir, dist_name);
    plan.stage()?;
    let archive = plan.archive(epoch)?;
    let checksum = write_checksum(&archive)?;

    let signature = sign_archive(&archive)?;

    report_created(&archive, &checksum, signature.as_deref());
    Ok(())
}

/// A resolved set of paths for one bundle, plus the staging/archiving steps.
struct BundlePlan {
    /// Workspace root — the source of `README.md`, `LICENSE.TXT`, and installer.
    root: PathBuf,
    /// Output directory holding the bundle directory and archive.
    output_root: PathBuf,
    /// Directory holding the built release binaries.
    bin_dir: PathBuf,
    /// Distribution name — the bundle directory name and archive stem.
    dist_name: String,
    /// The bundle directory: `<output_root>/<dist_name>`.
    bundle_dir: PathBuf,
    /// The archive path: `<output_root>/<dist_name>.<ext>`.
    archive_path: PathBuf,
}

impl BundlePlan {
    fn new(root: &Path, output_root: &Path, bin_dir: &Path, dist_name: &str) -> Self {
        let bundle_dir = output_root.join(dist_name);
        let archive_path = output_root.join(format!("{dist_name}{}", archive_suffix()));
        Self {
            root: root.to_path_buf(),
            output_root: output_root.to_path_buf(),
            bin_dir: bin_dir.to_path_buf(),
            dist_name: dist_name.to_string(),
            bundle_dir,
            archive_path,
        }
    }

    /// Create the bundle directory and copy the binaries, docs, and installer.
    ///
    /// The standalone `rocm-engine-*` binaries are intentionally not shipped:
    /// the first-party engines are compiled into `rocm` and run in-process; the
    /// standalone binaries are only an external plugin fallback.
    fn stage(&self) -> Result<()> {
        fs::create_dir_all(&self.output_root)
            .with_context(|| format!("failed to create {}", self.output_root.display()))?;
        if self.bundle_dir.exists() {
            fs::remove_dir_all(&self.bundle_dir)
                .with_context(|| format!("failed to clear {}", self.bundle_dir.display()))?;
        }
        // Remove any prior archive + sidecars so a stale artifact can't survive.
        for suffix in ["", ".sha256", ".sig"] {
            let path = with_suffix(&self.archive_path, suffix);
            if path.exists() {
                fs::remove_file(&path)
                    .with_context(|| format!("failed to remove {}", path.display()))?;
            }
        }

        let bundle_bin = self.bundle_dir.join("bin");
        fs::create_dir_all(&bundle_bin)
            .with_context(|| format!("failed to create {}", bundle_bin.display()))?;

        for binary in ["rocm", "rocmd"] {
            let file = binary_name(binary);
            copy_required(&self.bin_dir.join(&file), &bundle_bin.join(&file))?;
        }
        for file in SHARED_TOP_LEVEL_FILES {
            copy_required(&self.root.join(file), &self.bundle_dir.join(file))?;
        }
        copy_required(
            &self.root.join(PLATFORM_INSTALLER),
            &self.bundle_dir.join(PLATFORM_INSTALLER),
        )?;
        Ok(())
    }

    /// Archive the staged bundle directory into the platform archive format,
    /// with the bundle directory as the single top-level entry and every entry
    /// stamped with `epoch`.
    fn archive(&self, epoch: u64) -> Result<PathBuf> {
        // The tar layout lists directories as entries of their own, as
        // `tar -cf` over the bundle directory did; the zip layout lists files
        // only, as `Compress-Archive` did. Entries (and, for zip, the date) are
        // checked before the archive file exists, so a refusal leaves none.
        // A runtime branch rather than `#[cfg]`, so both arms are compiled
        // (and linted) on every platform.
        let zip = cfg!(windows);
        let entries = archive::bundle_entries(&self.bundle_dir, &self.dist_name, !zip)?;
        if zip {
            archive::zip_date_time(epoch)?;
        }
        let file = fs::File::create(&self.archive_path)
            .with_context(|| format!("failed to create {}", self.archive_path.display()))?;
        let out = std::io::BufWriter::new(file);
        if zip {
            archive::write_zip(&entries, epoch, out)?;
        } else {
            archive::write_targz(&entries, epoch, out)?;
        }
        Ok(self.archive_path.clone())
    }
}

/// The archive extension for the current platform.
const fn archive_suffix() -> &'static str {
    if cfg!(windows) { ".zip" } else { ".tar.gz" }
}

/// Append `suffix` to a path's file name, keeping it in the same directory.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

/// Copy `source` to `destination`, failing with a clear message if the source
/// file is missing (the old scripts hard-failed on a missing required file).
fn copy_required(source: &Path, destination: &Path) -> Result<()> {
    // Refuse a `..` traversal segment on either endpoint before any filesystem
    // access. The source is derived from an environment override (`ROCM_BIN_DIR`
    // / `CARGO_TARGET_DIR`) and the destination from the CLI `output_dir`/
    // `dist_name`; a `..` segment could escape the workspace or output tree. The
    // validated strings are what build the paths used below, so absolute
    // overrides stay valid — only `..` traversal is refused.
    let source = source.to_string_lossy();
    if source.contains("..") {
        bail!("refusing a source path with a `..` traversal segment: {source}");
    }
    let destination = destination.to_string_lossy();
    if destination.contains("..") {
        bail!("refusing a destination path with a `..` traversal segment: {destination}");
    }
    let source = Path::new(source.as_ref());
    let destination = Path::new(destination.as_ref());
    if !source.is_file() {
        bail!("required file not found: {}", source.display());
    }
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    fs::copy(source, destination).with_context(|| {
        format!(
            "failed to copy {} to {}",
            source.display(),
            destination.display()
        )
    })?;
    Ok(())
}

/// The environment variable that fixes the archive timestamp, in seconds since
/// the Unix epoch, as <https://reproducible-builds.org/specs/source-date-epoch/>
/// defines it.
const SOURCE_DATE_EPOCH: &str = "SOURCE_DATE_EPOCH";

/// The value of [`SOURCE_DATE_EPOCH`] from an environment read: `None` when it
/// is not set, an error when it is set but not valid Unicode.
fn source_date_epoch_value(read: Result<String, std::env::VarError>) -> Result<Option<String>> {
    match read {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error).context(format!("{SOURCE_DATE_EPOCH} is not valid")),
    }
}

/// The timestamp every archive entry records: `source_date_epoch` (the value of
/// [`SOURCE_DATE_EPOCH`]) when it is set and not empty, otherwise what
/// `commit_time` returns. A set value that is not a non-negative integer is an
/// error, not a reason to fall back.
fn resolve_epoch(
    source_date_epoch: Option<String>,
    commit_time: impl FnOnce() -> Result<u64>,
) -> Result<u64> {
    match source_date_epoch.as_deref().map(str::trim) {
        Some(value) if !value.is_empty() => value.parse::<u64>().with_context(|| {
            format!("{SOURCE_DATE_EPOCH}={value:?} is not a non-negative integer number of seconds")
        }),
        _ => commit_time().with_context(|| {
            format!(
                "set {SOURCE_DATE_EPOCH}, or package from a git checkout so the archive \
                 timestamp can be taken from the HEAD commit"
            )
        }),
    }
}

/// The committer time of `HEAD` in the checkout at `root`, in seconds since the
/// Unix epoch.
fn head_commit_time(root: &Path) -> Result<u64> {
    head_commit_time_with(root, Command::new("git"))
}

/// [`head_commit_time`], running `git` as `git`, so a test can hand in a
/// command carrying the environment a hook would export.
fn head_commit_time_with(root: &Path, mut git: Command) -> Result<u64> {
    // A pre-push hook exports GIT_DIR and friends; clear them so `root` alone
    // picks the repository. The ceiling stops git from walking above `root`
    // into an enclosing repository when `root` itself is not a checkout.
    crate::affected::scrub_git_env(&mut git);
    if let Some(parent) = root.parent() {
        git.env("GIT_CEILING_DIRECTORIES", parent);
    }
    let output = git
        .arg("-C")
        .arg(root)
        .args(["log", "-1", "--format=%ct", "HEAD"])
        .output()
        .context("failed to run git to read the HEAD commit time")?;
    if !output.status.success() {
        bail!(
            "git could not read the HEAD commit time: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.trim()
        .parse::<u64>()
        .with_context(|| format!("git printed an unexpected HEAD commit time: {text:?}"))
}

/// Write the SHA-256 sidecar in `sha256sum`/`Get-FileHash` syntax:
/// `<lowercase-hex>  <archive-file-name>` (two spaces): the form the installers
/// verify and `cargo xtask verify-dist` reads.
pub(crate) fn write_checksum(archive: &Path) -> Result<PathBuf> {
    let bytes =
        fs::read(archive).with_context(|| format!("failed to read {}", archive.display()))?;
    let hex = rocm_core::crypto::sha256_hex(&bytes);
    let file_name = archive
        .file_name()
        .context("archive path has no file name")?
        .to_string_lossy()
        .into_owned();
    let checksum_path = with_suffix(archive, ".sha256");
    fs::write(&checksum_path, format!("{hex}  {file_name}\n"))
        .with_context(|| format!("failed to write {}", checksum_path.display()))?;
    Ok(checksum_path)
}

/// Whether a string is truthy: `1`, `true`, `yes`, or `on` (case-insensitive).
/// This is a fixed allow-list of its own, not the installers' switch parser:
/// `install.sh` and `install.ps1` also accept `0`, `false`, `no` and `off`, and
/// refuse any other value, where this reads every other value as off.
pub(crate) fn is_truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Read a truthy environment flag using [`is_truthy`] semantics.
fn truthy_env(key: &str) -> bool {
    std::env::var(key).is_ok_and(|value| is_truthy(&value))
}

/// Resolve the signing private key PEM from the environment, if configured.
///
/// Prefers `ROCM_CLI_SIGNING_PRIVATE_KEY_PATH` (read from disk); falls back to
/// the inline `ROCM_CLI_SIGNING_PRIVATE_KEY_PEM`. Returns `None` when neither is
/// set, so an unsigned bundle is produced (unless a signature is required).
fn signing_private_key_pem() -> Result<Option<String>> {
    if let Some(path) = std::env::var_os("ROCM_CLI_SIGNING_PRIVATE_KEY_PATH") {
        let path = PathBuf::from(path);
        if !path.as_os_str().is_empty() {
            // Refuse a `..` traversal segment in the configured key path before
            // reading it. The validated string is what opens the file, so an
            // absolute key path anywhere stays valid — only `..` is refused.
            let path = path.to_string_lossy();
            if path.contains("..") {
                bail!("refusing a signing key path with a `..` traversal segment: {path}");
            }
            let pem = fs::read_to_string(Path::new(path.as_ref()))
                .with_context(|| format!("failed to read signing key {path}"))?;
            return Ok(Some(pem));
        }
    }
    if let Ok(pem) = std::env::var("ROCM_CLI_SIGNING_PRIVATE_KEY_PEM")
        && !pem.trim().is_empty()
    {
        return Ok(Some(pem));
    }
    Ok(None)
}

/// Sign the archive when a key is configured, honoring
/// `ROCM_CLI_REQUIRE_SIGNATURE`. Returns the signature path when one is written.
fn sign_archive(archive: &Path) -> Result<Option<PathBuf>> {
    let required = truthy_env("ROCM_CLI_REQUIRE_SIGNATURE");
    let private_pem = signing_private_key_pem()?;
    sign_archive_with(archive, private_pem, required)
}

/// Pure core of [`sign_archive`]: sign `archive` given an already-resolved
/// private-key PEM and whether a signature is required. Kept free of environment
/// reads so it is unit-testable without mutating process-global state.
fn sign_archive_with(
    archive: &Path,
    private_pem: Option<String>,
    required: bool,
) -> Result<Option<PathBuf>> {
    let Some(private_pem) = private_pem else {
        if required {
            bail!(
                "signature is required but ROCM_CLI_SIGNING_PRIVATE_KEY_PATH/PEM is not configured"
            );
        }
        return Ok(None);
    };

    let payload =
        fs::read(archive).with_context(|| format!("failed to read {}", archive.display()))?;
    let signature = sign_rsa_pkcs1_sha256_signature(&private_pem, &payload)
        .context("failed to sign the release archive")?;
    let signature_path = with_suffix(archive, ".sig");
    fs::write(&signature_path, signature)
        .with_context(|| format!("failed to write {}", signature_path.display()))?;

    if required && !signature_path.is_file() {
        bail!(
            "signature is required but {} was not produced",
            signature_path.display()
        );
    }
    Ok(Some(signature_path))
}

/// Print the `created:` block the release/nightly workflows read.
fn report_created(archive: &Path, checksum: &Path, signature: Option<&Path>) {
    println!("created:");
    println!("  {}", archive.display());
    println!("  {}", checksum.display());
    if let Some(signature) = signature {
        println!("  {}", signature.display());
    }
}

/// Give a placeholder file the execute bits a Linux bundle's executables carry.
#[cfg(test)]
#[cfg(unix)]
fn mark_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod");
}

/// A Windows file has no execute bit to set, and the gate checks none in a `.zip`
/// (`required_for_archive` in `verify_dist_archive.rs` lists no executables for one).
#[cfg(test)]
#[cfg(not(unix))]
const fn mark_executable(_path: &Path) {}

/// Stage, archive, checksum and sign a bundle with the functions [`run`] uses for
/// each step (signing through `sign_archive_with`, which `sign_archive` calls once
/// it has the key), from a scratch workspace of placeholder files, and return its
/// archive. The `verify-dist` tests check it.
#[cfg(test)]
pub(crate) fn build_signed_test_bundle(
    scratch: &Path,
    output_root: &Path,
    dist_name: &str,
    private_pem: &str,
) -> PathBuf {
    let root = scratch.join("ws");
    let bin_dir = root.join("target/release");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    for binary in ["rocm", "rocmd"] {
        let path = bin_dir.join(binary_name(binary));
        fs::write(&path, format!("{binary}-bytes")).expect("write binary");
        mark_executable(&path);
    }
    for name in SHARED_TOP_LEVEL_FILES {
        fs::write(root.join(name), format!("{name}-content")).expect("write top-level file");
    }
    let installer = root.join(PLATFORM_INSTALLER);
    fs::write(&installer, "installer-content").expect("write installer");
    mark_executable(&installer);

    let plan = BundlePlan::new(&root, output_root, &bin_dir, dist_name);
    plan.stage().expect("stage");
    let archive = plan.archive(1_700_000_000).expect("archive");
    write_checksum(&archive).expect("checksum");
    sign_archive_with(&archive, Some(private_pem.to_owned()), true)
        .expect("sign")
        .expect("signature path");
    archive
}

/// A Linux-shaped bundle (`bin/rocm`, `bin/rocmd`, the shared files and `install.sh`,
/// the executables marked) archived by [`archive::write_targz`], the writer that builds
/// the `.tar.gz` of a Linux release, on whatever host the test runs. Both archive
/// writers are compiled and tested on every platform, so this is the seam that lets a
/// test judge the tar headers on Windows too. `archive::entry_mode` looks only at the
/// entry's path, not at the staged file's on-disk permission bits (which
/// `mark_executable` is a no-op for on Windows), so `bin/rocm`, `bin/rocmd` and the
/// installer are recorded as executable in the archive on every host alike.
#[cfg(test)]
pub(crate) fn tar_bundle_from_package_code(output_root: &Path, dist_name: &str) -> PathBuf {
    let bundle = output_root.join(dist_name);
    for relative in ["bin/rocm", "bin/rocmd", "install.sh"] {
        let path = bundle.join(relative);
        fs::create_dir_all(path.parent().expect("parent")).expect("bundle dir");
        fs::write(&path, format!("{relative}-bytes")).expect("write file");
        mark_executable(&path);
    }
    for name in SHARED_TOP_LEVEL_FILES {
        fs::write(bundle.join(name), format!("{name}-content")).expect("write shared file");
    }
    let archive = output_root.join(format!("{dist_name}.tar.gz"));
    let entries = archive::bundle_entries(&bundle, dist_name, true).expect("entries");
    let file = fs::File::create(&archive).expect("create archive");
    archive::write_targz(&entries, 0, file).expect("archive");
    archive
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_uses_two_space_lowercase_hex_syntax() {
        let dir = tempfile::tempdir().expect("tempdir");
        let archive = dir.path().join("bundle.tar.gz");
        fs::write(&archive, b"hello world").expect("write archive");

        let checksum_path = write_checksum(&archive).expect("write checksum");
        let contents = fs::read_to_string(&checksum_path).expect("read checksum");

        // Known SHA-256 of "hello world".
        let expected_hex = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";
        assert_eq!(contents, format!("{expected_hex}  bundle.tar.gz\n"));
    }

    #[test]
    fn is_truthy_matches_the_script_vocabulary() {
        for value in ["1", "true", "TRUE", " Yes ", "on", "ON"] {
            assert!(is_truthy(value), "{value:?} should be truthy");
        }
        for value in ["0", "false", "no", "off", "", "  "] {
            assert!(!is_truthy(value), "{value:?} should be falsy");
        }
    }

    #[test]
    fn with_suffix_appends_to_file_name() {
        let base = Path::new("/tmp/out/rocm-cli.tar.gz");
        assert_eq!(
            with_suffix(base, ".sha256"),
            PathBuf::from("/tmp/out/rocm-cli.tar.gz.sha256")
        );
        assert_eq!(
            with_suffix(base, ".sig"),
            PathBuf::from("/tmp/out/rocm-cli.tar.gz.sig")
        );
    }

    #[test]
    fn archive_suffix_matches_platform() {
        if cfg!(windows) {
            assert_eq!(archive_suffix(), ".zip");
        } else {
            assert_eq!(archive_suffix(), ".tar.gz");
        }
    }

    #[test]
    fn copy_required_reports_missing_source() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("nope.txt");
        let dest = dir.path().join("dest.txt");
        let error = copy_required(&missing, &dest).unwrap_err();
        assert!(error.to_string().contains("required file not found"));
    }

    #[test]
    fn copy_required_rejects_parent_dir_traversal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("real.txt");
        fs::write(&source, b"data").expect("write source");
        let dest = dir.path().join("bin.txt");

        // A `..` in the source is refused before the file is even read.
        let via_source = Path::new("bundle/../../etc/passwd");
        let error = copy_required(via_source, &dest).unwrap_err();
        assert!(
            error.to_string().contains("traversal"),
            "unexpected error: {error}"
        );

        // A `..` in the destination is refused too, even with a real source.
        let via_dest = dir.path().join("out/../../escape.txt");
        let error = copy_required(&source, &via_dest).unwrap_err();
        assert!(
            error.to_string().contains("traversal"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn targz_bundle_produces_expected_layout() {
        use flate2::read::GzDecoder;

        let dir = tempfile::tempdir().expect("tempdir");
        let output_root = dir.path();
        let dist = "rocm-cli-test-amd64";
        let bundle = output_root.join(dist);
        fs::create_dir_all(bundle.join("bin")).expect("bundle bin");
        fs::write(bundle.join("bin/rocm"), b"binary").expect("rocm");
        fs::write(bundle.join("README.md"), b"readme").expect("readme");

        let archive = output_root.join(format!("{dist}.tar.gz"));
        let entries = archive::bundle_entries(&bundle, dist, true).expect("entries");
        let file = fs::File::create(&archive).expect("create archive");
        archive::write_targz(&entries, 0, file).expect("targz");
        assert!(archive.is_file());

        let file = fs::File::open(&archive).expect("open archive");
        let mut tar = tar::Archive::new(GzDecoder::new(file));
        let mut names: Vec<String> = tar
            .entries()
            .expect("entries")
            .map(|entry| {
                entry
                    .expect("entry")
                    .path()
                    .expect("path")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        // Every entry is nested under the `<dist>/` top-level directory.
        assert!(
            names
                .iter()
                .all(|name| name.starts_with(&format!("{dist}/"))),
            "entries must be under {dist}/: {names:?}"
        );
        assert!(names.iter().any(|name| name == &format!("{dist}/bin/rocm")));
        assert!(
            names
                .iter()
                .any(|name| name == &format!("{dist}/README.md"))
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn stage_then_checksum_and_sign_round_trips() {
        use rocm_core::{generate_rsa_signing_keypair, verify_rsa_pkcs1_sha256_signature};

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("ws");
        let bin_dir = root.join("target/release");
        fs::create_dir_all(&bin_dir).expect("bin dir");
        for name in ["rocm", "rocmd"] {
            fs::write(bin_dir.join(name), format!("{name}-bytes")).expect("write binary");
        }
        for name in [
            "README.md",
            "LICENSE.TXT",
            "THIRD_PARTY_NOTICES.txt",
            "install.sh",
        ] {
            fs::write(root.join(name), format!("{name}-content")).expect("write top-level");
        }

        let output_root = dir.path().join("out");
        let dist = "rocm-cli-round-trip-amd64";
        let plan = BundlePlan::new(&root, &output_root, &bin_dir, dist);
        plan.stage().expect("stage");
        // Staged layout matches the shipped bundle.
        assert!(output_root.join(dist).join("bin/rocm").is_file());
        assert!(output_root.join(dist).join("bin/rocmd").is_file());
        assert!(output_root.join(dist).join("install.sh").is_file());
        // Attribution for the statically linked third-party crates has to travel
        // with the binaries, not just live in the repository.
        assert!(
            output_root
                .join(dist)
                .join("THIRD_PARTY_NOTICES.txt")
                .is_file()
        );

        let archive = plan.archive(1_700_000_000).expect("archive");
        let checksum = write_checksum(&archive).expect("checksum");
        assert!(checksum.is_file());

        // Sign with a generated key and confirm the sidecar verifies.
        let (private_pem, public_pem) = generate_rsa_signing_keypair().expect("keypair");
        let signature = sign_archive_with(&archive, Some(private_pem), true)
            .expect("sign")
            .expect("signature path");
        let payload = fs::read(&archive).expect("read archive");
        let signature_bytes = fs::read(&signature).expect("read signature");
        verify_rsa_pkcs1_sha256_signature(&public_pem, &payload, &signature_bytes, "archive")
            .expect("signature verifies");
    }

    #[test]
    fn platform_installer_is_archived_executable() {
        assert!(archive::EXECUTABLE_TOP_LEVEL_FILES.contains(&PLATFORM_INSTALLER));
        assert_eq!(archive::entry_mode(PLATFORM_INSTALLER, false), 0o755);
    }

    #[test]
    fn source_date_epoch_wins_over_the_commit_time() {
        let epoch = resolve_epoch(Some(" 1700000000\n".to_owned()), || {
            panic!("the commit time must not be read when SOURCE_DATE_EPOCH is set")
        })
        .expect("epoch");
        assert_eq!(epoch, 1_700_000_000);
    }

    #[test]
    fn unset_or_empty_source_date_epoch_falls_back_to_the_commit_time() {
        assert_eq!(resolve_epoch(None, || Ok(42)).expect("epoch"), 42);
        assert_eq!(
            resolve_epoch(Some("  ".to_owned()), || Ok(42)).expect("epoch"),
            42
        );
    }

    #[test]
    fn malformed_source_date_epoch_is_an_error_not_a_fallback() {
        for value in ["-1", "1.5", "yesterday", "0x10"] {
            let error = resolve_epoch(Some(value.to_owned()), || {
                panic!("a malformed SOURCE_DATE_EPOCH must not fall back")
            })
            .unwrap_err();
            assert!(
                error.to_string().contains("SOURCE_DATE_EPOCH"),
                "{value:?}: {error}"
            );
        }
    }

    #[test]
    fn missing_timestamp_source_names_both_remedies() {
        let error = resolve_epoch(None, || bail!("not a git repository")).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("set SOURCE_DATE_EPOCH"), "{message}");
        assert!(message.contains("git checkout"), "{message}");
        assert!(message.contains("not a git repository"), "{message}");
    }

    #[test]
    fn head_commit_time_reads_the_committer_date() {
        let dir = tempfile::tempdir().expect("tempdir");
        repo_with_commit(dir.path(), 1_600_000_000);
        // The committer date, not the author date, and as seconds since the
        // epoch whatever the timezone it was recorded in.
        assert_eq!(
            head_commit_time(dir.path()).expect("commit time"),
            1_600_000_000
        );
    }

    #[test]
    fn source_date_epoch_value_reads_set_unset_and_invalid() {
        assert_eq!(
            source_date_epoch_value(Ok("5".to_owned())).expect("set"),
            Some("5".to_owned())
        );
        assert_eq!(
            source_date_epoch_value(Err(std::env::VarError::NotPresent)).expect("unset"),
            None
        );
        let invalid = std::env::VarError::NotUnicode(std::ffi::OsString::from("x"));
        let error = source_date_epoch_value(Err(invalid)).unwrap_err();
        assert!(error.to_string().contains("SOURCE_DATE_EPOCH"), "{error}");
    }

    /// A git repository with one empty commit dated `@<committer_time>`.
    fn repo_with_commit(dir: &Path, committer_time: u64) {
        let git = |args: &[&str]| {
            let mut git = Command::new("git");
            crate::affected::scrub_git_env(&mut git);
            let status = git
                .arg("-C")
                .arg(dir)
                .env("GIT_COMMITTER_DATE", format!("@{committer_time} +0300"))
                .env("GIT_AUTHOR_DATE", "@1500000000 +0000")
                // Keep the user's config (signing, hooks) out of the fixture.
                .env("GIT_CONFIG_GLOBAL", dir.join("no-such-gitconfig"))
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
                .args(args)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?}");
        };
        git(&["init", "-q"]);
        git(&["commit", "-q", "--allow-empty", "-m", "fixture"]);
    }

    #[test]
    fn head_commit_time_ignores_a_repository_a_hook_exported() {
        let outer = tempfile::tempdir().expect("outer repo");
        let inner = tempfile::tempdir().expect("inner repo");
        repo_with_commit(outer.path(), 1_111_111_111);
        repo_with_commit(inner.path(), 1_600_000_000);
        let mut hostile = Command::new("git");
        hostile
            .env("GIT_DIR", outer.path().join(".git"))
            .env("GIT_WORK_TREE", outer.path());
        assert_eq!(
            head_commit_time_with(inner.path(), hostile).expect("commit time"),
            1_600_000_000
        );
    }

    #[test]
    fn head_commit_time_does_not_use_an_enclosing_repository() {
        let outer = tempfile::tempdir().expect("outer repo");
        repo_with_commit(outer.path(), 1_600_000_000);
        let nested = outer.path().join("unpacked-source");
        fs::create_dir(&nested).expect("nested dir");
        assert!(head_commit_time(&nested).is_err());
    }

    /// Stage a bundle from a fake workspace into `out`, then give every staged
    /// file the mtime `mtime_secs`, so two plans differ only in mtimes.
    fn staged_plan(dir: &Path, out: &str, mtime_secs: u64) -> BundlePlan {
        let root = dir.join("ws");
        let bin_dir = root.join("target/release");
        fs::create_dir_all(&bin_dir).expect("bin dir");
        for name in ["rocm", "rocmd"] {
            let file = binary_name(name);
            fs::write(bin_dir.join(&file), format!("{name}-bytes")).expect("write binary");
        }
        for name in SHARED_TOP_LEVEL_FILES.iter().chain([&PLATFORM_INSTALLER]) {
            fs::write(root.join(name), format!("{name}-content")).expect("write top-level");
        }
        let plan = BundlePlan::new(&root, &dir.join(out), &bin_dir, "rocm-cli-plan-amd64");
        plan.stage().expect("stage");
        let mtime = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(mtime_secs);
        for entry in
            archive::bundle_entries(&plan.bundle_dir, &plan.dist_name, false).expect("entries")
        {
            if let archive::EntryKind::File(path) = entry.kind {
                fs::File::options()
                    .write(true)
                    .open(&path)
                    .expect("open staged")
                    .set_modified(mtime)
                    .expect("set mtime");
            }
        }
        plan
    }

    #[test]
    fn bundle_plan_archive_is_byte_identical_across_stagings() {
        let dir = tempfile::tempdir().expect("tempdir");
        let one = staged_plan(dir.path(), "one", 1_000_000_001);
        let two = staged_plan(dir.path(), "two", 1_800_000_001);
        let one = fs::read(one.archive(1_700_000_000).expect("archive one")).expect("read");
        let two = fs::read(two.archive(1_700_000_000).expect("archive two")).expect("read");
        assert_eq!(one, two);
    }

    /// The platform's archive keeps the layout its old packaging script had:
    /// directory entries in the tarball, files only in the zip.
    #[test]
    fn bundle_plan_archive_uses_the_platform_layout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let plan = staged_plan(dir.path(), "out", 1_000_000_001);
        let archive_path = plan.archive(1_700_000_000).expect("archive");
        let bin_dir_entry = format!("{}/bin/", plan.dist_name);
        // A runtime branch rather than `#[cfg]`, so both arms compile on every
        // platform.
        if cfg!(windows) {
            let file = fs::File::open(&archive_path).expect("open zip");
            let zip = zip::ZipArchive::new(file).expect("read zip");
            let names: Vec<String> = zip
                .file_names()
                .map(|name| name.expect("UTF-8 entry name").into_owned())
                .collect();
            assert!(!names.iter().any(|name| name.ends_with('/')), "{names:?}");
            assert!(!names.contains(&bin_dir_entry));
        } else {
            let file = fs::File::open(&archive_path).expect("open tar.gz");
            let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
            let names: Vec<String> = tar
                .entries()
                .expect("entries")
                .map(|entry| {
                    let entry = entry.expect("entry");
                    String::from_utf8_lossy(&entry.path_bytes()).into_owned()
                })
                .collect();
            assert!(names.contains(&bin_dir_entry), "{names:?}");
        }
    }

    #[test]
    fn required_signature_without_key_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let archive = dir.path().join("bundle.tar.gz");
        fs::write(&archive, b"bytes").expect("write archive");
        let error = sign_archive_with(&archive, None, true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("signature is required but ROCM_CLI_SIGNING_PRIVATE_KEY_PATH/PEM")
        );
    }

    #[test]
    fn no_key_and_not_required_yields_no_signature() {
        let dir = tempfile::tempdir().expect("tempdir");
        let archive = dir.path().join("bundle.tar.gz");
        fs::write(&archive, b"bytes").expect("write archive");
        assert!(sign_archive_with(&archive, None, false).unwrap().is_none());
    }
}
