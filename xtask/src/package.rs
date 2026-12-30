// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Build a release distribution bundle in pure Rust.
//!
//! Produces the release artifacts from one cross-platform command:
//!
//! * a top-level `<dist>/` directory holding `bin/<binary>[.exe]` for each
//!   binary named by `--binary` (`rocm` and `rocmd` by default), `README.md`,
//!   `LICENSE.TXT`, `THIRD_PARTY_NOTICES.txt`, and the platform installer
//!   (`install.sh` on Unix, `install.ps1` on Windows);
//! * an archive of that directory — `<dist>.tar.gz` on Unix, `<dist>.zip` on
//!   Windows — with the bundle directory as the single top-level entry;
//! * a `<archive>.sha256` sidecar in `sha256sum`/`Get-FileHash` syntax
//!   (`<lowercase-hex>  <archive-file-name>`, two spaces);
//! * a detached `<archive>.sig` when a signing key is configured.
//!
//! Signing inputs come from the environment:
//! `ROCM_CLI_SIGNING_PRIVATE_KEY_PATH` (a PEM file) or
//! `ROCM_CLI_SIGNING_PRIVATE_KEY_PEM` (an inline PEM). Set
//! `ROCM_CLI_REQUIRE_SIGNATURE` to a truthy value to fail unless a key is
//! configured and a signature is produced.

use std::fs;
use std::path::{Path, PathBuf};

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

/// The binaries a bundle holds unless `--binary` names others. `verify-dist`
/// checks a bundle for the same list, so both commands read it from here.
pub(crate) const DEFAULT_BINARIES: [&str; 2] = ["rocm", "rocmd"];

/// The artifact name `verify-dist` expects in a release asset name unless
/// `--artifact-name` gives another: `rocm-cli-<version>-linux-amd64.tar.gz`.
pub(crate) const DEFAULT_ARTIFACT_NAME: &str = "rocm-cli";

/// Whether `name` is usable as one path component and one regex literal: ASCII
/// letters, digits, `_`, `-` and `.`, starting with a letter or digit. Both
/// `--binary` and `--artifact-name` become part of a file name, so a separator
/// or `..` must not get in.
fn is_plain_name(name: &str) -> bool {
    name.chars()
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        && !name.contains("..")
}

/// Refuse a `--binary` list that is empty, repeats a name or holds one that is
/// not a plain file name.
pub(crate) fn validate_binaries(binaries: &[String]) -> Result<()> {
    if binaries.is_empty() {
        bail!("at least one --binary is required");
    }
    for (index, binary) in binaries.iter().enumerate() {
        if !is_plain_name(binary) {
            bail!(
                "--binary must be a plain file name (letters, digits, `_`, `-`, `.`): {binary:?}"
            );
        }
        if binaries[..index].contains(binary) {
            bail!("--binary {binary} is given more than once");
        }
    }
    Ok(())
}

/// Refuse an `--artifact-name` that is not a plain name.
pub(crate) fn validate_artifact_name(name: &str) -> Result<()> {
    if !is_plain_name(name) {
        bail!("--artifact-name must be a plain name (letters, digits, `_`, `-`, `.`): {name:?}");
    }
    Ok(())
}

/// Package the release binaries under `dist_name` into `output_dir`.
///
/// `output_dir` is resolved against the workspace root when relative.
/// `target_triple` selects `target/<triple>/release` binaries when set.
/// `binaries` are the names (without `.exe`) copied into the bundle's `bin/`.
pub fn run(
    dist_name: &str,
    output_dir: &Path,
    target_triple: Option<&str>,
    binaries: &[String],
) -> Result<()> {
    validate_binaries(binaries)?;
    let root = workspace_root()?;
    let output_root = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        root.join(output_dir)
    };
    let bin_dir = release_binary_dir(&root, target_triple);

    let plan = BundlePlan::new(&root, &output_root, &bin_dir, dist_name, binaries);
    plan.stage()?;
    let archive = plan.archive()?;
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
    /// The binaries copied into the bundle's `bin/`, without `.exe`.
    binaries: Vec<String>,
    /// The bundle directory: `<output_root>/<dist_name>`.
    bundle_dir: PathBuf,
    /// The archive path: `<output_root>/<dist_name>.<ext>`.
    archive_path: PathBuf,
}

impl BundlePlan {
    fn new(
        root: &Path,
        output_root: &Path,
        bin_dir: &Path,
        dist_name: &str,
        binaries: &[String],
    ) -> Self {
        let bundle_dir = output_root.join(dist_name);
        let archive_path = output_root.join(format!("{dist_name}{}", archive_suffix()));
        Self {
            root: root.to_path_buf(),
            output_root: output_root.to_path_buf(),
            bin_dir: bin_dir.to_path_buf(),
            dist_name: dist_name.to_string(),
            binaries: binaries.to_vec(),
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

        for binary in &self.binaries {
            let file = binary_name(binary);
            let staged = bundle_bin.join(&file);
            copy_required(&self.bin_dir.join(&file), &staged)?;
            ensure_executable(&staged)?;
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
    /// with the bundle directory as the single top-level entry.
    fn archive(&self) -> Result<PathBuf> {
        #[cfg(windows)]
        {
            zip_bundle(&self.bundle_dir, &self.archive_path, &self.dist_name)?;
        }
        #[cfg(not(windows))]
        {
            targz_bundle(&self.output_root, &self.dist_name, &self.archive_path)?;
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

/// Give a staged binary execute bits when it has none, and leave its other bits
/// alone, so a binary that came through a workflow artifact (which keeps no execute
/// bit) is bundled as executable as one straight from cargo, which already is.
/// `verify-dist` refuses a Linux bundle whose binary is not executable. A Windows
/// file has no such bit.
#[cfg_attr(
    not(unix),
    expect(
        clippy::missing_const_for_fn,
        reason = "without the Unix block there is nothing here that is not const; the Unix \
                  one reads and sets a file mode"
    )
)]
fn ensure_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mode = fs::metadata(path)
            .with_context(|| format!("failed to read the mode of {}", path.display()))?
            .permissions()
            .mode();
        if mode & 0o111 == 0 {
            fs::set_permissions(path, fs::Permissions::from_mode(mode | 0o111))
                .with_context(|| format!("failed to make {} executable", path.display()))?;
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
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

/// Build `<dist>.tar.gz` containing the bundle directory as its top-level entry,
/// mirroring `(cd output; tar -cf dist.tar dist) && gzip dist.tar`.
///
/// Built on Windows too under test, though `package` writes a zip there, so the
/// tar headers this writes are read on every host (`tar_bundle_from_package_code`).
#[cfg(any(not(windows), test))]
fn targz_bundle(output_root: &Path, dist_name: &str, archive_path: &Path) -> Result<()> {
    use flate2::Compression;
    use flate2::write::GzEncoder;

    let file = fs::File::create(archive_path)
        .with_context(|| format!("failed to create {}", archive_path.display()))?;
    let encoder = GzEncoder::new(file, Compression::default());
    let mut builder = tar::Builder::new(encoder);
    // Match the old script's relative layout: entries are `<dist>/...` because
    // the tar was created from within the output dir over the `<dist>` dir.
    builder
        .append_dir_all(dist_name, output_root.join(dist_name))
        .with_context(|| format!("failed to add {dist_name} to the tar archive"))?;
    let encoder = builder
        .into_inner()
        .context("failed to finalize the tar archive")?;
    encoder.finish().context("failed to finish gzip stream")?;
    Ok(())
}

/// Build `<dist>.zip` containing the bundle directory as its top-level entry,
/// mirroring PowerShell's `Compress-Archive -LiteralPath <dist-dir>`.
#[cfg(windows)]
fn zip_bundle(bundle_dir: &Path, archive_path: &Path, dist_name: &str) -> Result<()> {
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    let file = fs::File::create(archive_path)
        .with_context(|| format!("failed to create {}", archive_path.display()))?;
    let mut writer = zip::ZipWriter::new(file);
    let options = SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .unix_permissions(0o755);

    let mut entries = Vec::new();
    collect_files(bundle_dir, &mut entries)?;
    entries.sort();
    for absolute in entries {
        let relative = absolute.strip_prefix(bundle_dir).with_context(|| {
            format!(
                "collected {} outside the bundle dir {}",
                absolute.display(),
                bundle_dir.display()
            )
        })?;
        // Top-level entry is the `<dist>/...` bundle directory, with `/`
        // separators regardless of host, matching the tar layout.
        let name = format!("{dist_name}/{}", to_zip_path(relative));
        writer
            .start_file(name, options)
            .with_context(|| format!("failed to add {} to the zip archive", absolute.display()))?;
        let bytes = fs::read(&absolute)
            .with_context(|| format!("failed to read {}", absolute.display()))?;
        writer.write_all(&bytes).with_context(|| {
            format!(
                "failed to write {} into the zip archive",
                absolute.display()
            )
        })?;
    }
    writer
        .finish()
        .context("failed to finalize the zip archive")?;
    Ok(())
}

/// Recursively collect regular files under `dir` into `out`.
#[cfg(windows)]
fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("failed to read {}", dir.display()))? {
        let entry =
            entry.with_context(|| format!("failed to read an entry in {}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// Render a relative path with `/` separators for a zip entry name.
#[cfg(windows)]
fn to_zip_path(relative: &Path) -> String {
    relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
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
    binaries: &[String],
    private_pem: &str,
) -> PathBuf {
    let root = scratch.join("ws");
    let bin_dir = root.join("target/release");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    for binary in binaries {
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

    let plan = BundlePlan::new(&root, output_root, &bin_dir, dist_name, binaries);
    plan.stage().expect("stage");
    let archive = plan.archive().expect("archive");
    write_checksum(&archive).expect("checksum");
    sign_archive_with(&archive, Some(private_pem.to_owned()), true)
        .expect("sign")
        .expect("signature path");
    archive
}

/// The default binary list as the owned strings the commands take.
#[cfg(test)]
pub(crate) fn default_binaries() -> Vec<String> {
    DEFAULT_BINARIES
        .iter()
        .map(|name| (*name).to_owned())
        .collect()
}

/// A Linux-shaped bundle (`bin/<binary>` for each of `binaries`, the shared files and
/// `install.sh`, the executables marked) archived by [`targz_bundle`], the function that writes the
/// `.tar.gz` of a Linux release, on whatever host the test runs. [`BundlePlan`] picks
/// the archive format by host, so on Windows it would write a zip; this is the seam
/// that lets a test judge the tar headers there too. On Windows `mark_executable` does
/// nothing, so the archive has no execute bits.
#[cfg(test)]
pub(crate) fn tar_bundle_from_package_code(
    output_root: &Path,
    dist_name: &str,
    binaries: &[String],
) -> PathBuf {
    let bundle = output_root.join(dist_name);
    let files = binaries
        .iter()
        .map(|binary| format!("bin/{binary}"))
        .chain(["install.sh".to_owned()]);
    for relative in files {
        let path = bundle.join(&relative);
        fs::create_dir_all(path.parent().expect("parent")).expect("bundle dir");
        fs::write(&path, format!("{relative}-bytes")).expect("write file");
        mark_executable(&path);
    }
    for name in SHARED_TOP_LEVEL_FILES {
        fs::write(bundle.join(name), format!("{name}-content")).expect("write shared file");
    }
    let archive = output_root.join(format!("{dist_name}.tar.gz"));
    targz_bundle(output_root, dist_name, &archive).expect("archive");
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

    #[cfg(not(windows))]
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
        targz_bundle(output_root, dist, &archive).expect("targz");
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
        for name in DEFAULT_BINARIES {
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
        let plan = BundlePlan::new(&root, &output_root, &bin_dir, dist, &default_binaries());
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

        let archive = plan.archive().expect("archive");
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

    /// The bundle holds the binaries named, and only those: a `rocm` that sits in
    /// the binary directory is left out of a `rocm-dash` bundle, and a named binary
    /// that is not there stops the packaging.
    #[test]
    fn stage_copies_the_named_binaries_and_only_those() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("ws");
        let bin_dir = root.join("target/release");
        fs::create_dir_all(&bin_dir).expect("bin dir");
        for name in ["rocm", "rocm-dash"] {
            fs::write(bin_dir.join(binary_name(name)), format!("{name}-bytes"))
                .expect("write binary");
        }
        for name in SHARED_TOP_LEVEL_FILES.iter().chain(&[PLATFORM_INSTALLER]) {
            fs::write(root.join(name), format!("{name}-content")).expect("write top-level");
        }
        let output_root = dir.path().join("out");

        let dash = vec!["rocm-dash".to_owned()];
        let plan = BundlePlan::new(&root, &output_root, &bin_dir, "rocm-dash-test", &dash);
        plan.stage().expect("stage");
        let bundle_bin = output_root.join("rocm-dash-test/bin");
        assert!(bundle_bin.join(binary_name("rocm-dash")).is_file());
        assert!(!bundle_bin.join(binary_name("rocm")).exists());

        let missing = vec!["rocm-dash".to_owned(), "rocmd".to_owned()];
        let plan = BundlePlan::new(&root, &output_root, &bin_dir, "rocm-dash-test", &missing);
        let error = plan.stage().expect_err("rocmd is not built");
        assert!(
            format!("{error:#}").contains("required file not found"),
            "{error:#}"
        );
    }

    /// A binary that arrives without execute bits, as one downloaded from a workflow
    /// artifact does, is bundled executable; one that already has any is not touched.
    #[cfg(unix)]
    #[test]
    fn stage_gives_a_binary_without_execute_bits_its_execute_bits() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("ws");
        let bin_dir = root.join("target/release");
        fs::create_dir_all(&bin_dir).expect("bin dir");
        for (name, mode) in [("rocm", 0o644), ("rocmd", 0o700)] {
            let path = bin_dir.join(name);
            fs::write(&path, format!("{name}-bytes")).expect("write binary");
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("chmod");
        }
        for name in SHARED_TOP_LEVEL_FILES.iter().chain(&[PLATFORM_INSTALLER]) {
            fs::write(root.join(name), format!("{name}-content")).expect("write top-level");
        }
        let output_root = dir.path().join("out");
        let plan = BundlePlan::new(&root, &output_root, &bin_dir, "d", &default_binaries());
        plan.stage().expect("stage");

        let mode = |name: &str| {
            fs::metadata(output_root.join("d/bin").join(name))
                .expect("staged binary")
                .permissions()
                .mode()
                & 0o777
        };
        assert_eq!(mode("rocm"), 0o755);
        assert_eq!(mode("rocmd"), 0o700);
    }

    #[test]
    fn the_binary_list_must_be_plain_file_names_without_repeats() {
        let list = |names: &[&str]| {
            names
                .iter()
                .map(|name| (*name).to_owned())
                .collect::<Vec<_>>()
        };
        validate_binaries(&list(&["rocm", "rocmd"])).expect("the default list");
        validate_binaries(&list(&["rocm-dash", "a_b.c"])).expect("other plain names");
        for bad in [
            list(&[]),
            list(&[""]),
            list(&["../rocm"]),
            list(&["bin/rocm"]),
            list(&["rocm\\rocmd"]),
            list(&["rocm.exe", ".."]),
            list(&["-rocm"]),
            list(&["rocm", "rocm"]),
        ] {
            assert!(validate_binaries(&bad).is_err(), "{bad:?}");
        }
        validate_artifact_name("rocm-cli").expect("the default name");
        validate_artifact_name("rocm-dash").expect("another plain name");
        for bad in ["", "a/b", "..", "a b", "-x"] {
            assert!(validate_artifact_name(bad).is_err(), "{bad:?}");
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
