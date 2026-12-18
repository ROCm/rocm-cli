// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask wheel`: build the `rocm-cli` PyPI wheel from already-built
//! `rocm` and `rocmd` binaries, and check a built Linux wheel's `manylinux` tag.
//!
//! The wheel is a thin distribution channel: it carries no Python modules and no
//! console-script shims. The native binaries are placed in the wheel's
//! `.data/scripts/` directory so pip installs them verbatim into the
//! environment's `bin`/`Scripts` directory, keeping `std::env::current_exe()`
//! pointed at the real executable (the CLI re-execs itself and locates `rocmd`
//! as a sibling file). Only prebuilt binaries are packaged; this command never
//! invokes cargo. A real wheel is built, installed and run through `auditwheel`
//! only by the release workflow. To try one locally, build the binaries, then run
//! `cargo xtask wheel --bin-dir target/release --platform <linux-amd64|windows-amd64> --tag <tag>`,
//! install the wheel with `pip install --no-index` into a scratch virtual
//! environment, and run `rocm uninstall --dry-run --keep-config --keep-data --keep-cache`
//! from it: it must leave the pip-owned binaries alone.
//!
//! A release tag is mapped onto its PEP 440 version (`pep440_version_from_tag`), and a tag
//! with no PEP 440 spelling builds no wheel (`--skip-unmappable-tag` turns that into a
//! notice and exit 0). The wheel's `.sha256` sidecar is written by `package.rs`'s
//! `write_checksum`.
//!
//! Replaces the former `scripts/build_wheel.py`, preserving each of its checks.
//! Its `--self-test` is this module's unit tests. Where it differs from that
//! script, the difference is deliberate:
//!
//! * The platform is a `clap` value enum, so one type holds the closed set; the
//!   script checked a string against its platform table twice, in its argument
//!   parser (`choices=`) and again in `wheel_platform_tag`.
//! * `--check-manylinux` cannot be combined with the build arguments; the script
//!   ignored them.
//! * Digits in a tag, a version and the `manylinux` tag `auditwheel` reports are
//!   ASCII only. The script's `\d` also took other Unicode digits, which no
//!   release tag spells and `auditwheel` never emits.
//! * The `auditwheel` run goes through `rocm_core::process::run_with_timeout`
//!   with the script's ten-minute deadline.
//! * The wheel's zip entries are deflated by the `zip` crate, not Python's zlib,
//!   so a wheel's bytes differ from one the script wrote for the same inputs; its
//!   members, their contents and their attributes do not. Two builds of the same
//!   inputs by this command are byte-identical, which
//!   `consecutive_builds_are_byte_identical` pins.
//! * The `WHEEL` file's `Generator` line names this command.
//! * Errors print as `error: ...` and exit 1, like every xtask command, where the
//!   script printed `wheel build failed: ...`.

use std::borrow::Cow;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use regex::Regex;
use zip::write::SimpleFileOptions;

use crate::paths::workspace_root;

const DISTRIBUTION: &str = "rocm-cli";
const NORMALIZED_NAME: &str = "rocm_cli";
const GENERATOR: &str = "rocm-cli xtask wheel";
const SUMMARY: &str = "Command-line control plane for local ROCm AI inference (rocm, rocmd).";

const LINUX_TAG: &str = "manylinux_2_17_x86_64.manylinux2014_x86_64";
const WINDOWS_TAG: &str = "win_amd64";
const BINARY_STEMS: [&str; 2] = ["rocm", "rocmd"];
const LICENSE_FILES: [&str; 2] = ["LICENSE.TXT", "THIRD_PARTY_NOTICES.txt"];

/// Reproducible zip timestamp: the earliest value the zip format can encode.
const ZIP_YEAR: u16 = 1980;
const SCRIPT_MODE: u32 = 0o755;
const DATA_MODE: u32 = 0o644;
/// The regular-file bit. Without it pip installs the binaries without their
/// executable bit. The low 16 bits of the attributes are MS-DOS attributes and
/// stay zero, as conventional wheel writers leave them.
const S_IFREG: u32 = 0o100_000;

/// How long `auditwheel show` may run before it is killed.
const AUDITWHEEL_DEADLINE: Duration = Duration::from_mins(10);

/// The oldest glibc the Linux wheel's platform tag promises (`manylinux_2_17` is
/// `manylinux2014`). The tag is asserted by [`Platform::wheel_tag`] and verified,
/// not trusted, by [`check_manylinux_report`].
const MANYLINUX_GLIBC: (u64, u64) = (2, 17);

const DESCRIPTION: &str = "\
# rocm-cli

`rocm-cli` distributes the prebuilt ROCm AI command-line control plane as a
Python wheel. Installing it places two native executables on your `PATH`:

- `rocm` — the user-facing CLI: discover hardware, install and serve models,
  chat with a local endpoint, and inspect system health.
- `rocmd` — the background daemon the CLI supervises for long-running engine
  services.

The wheel contains no Python code. It is a delivery vehicle for the same native
binaries published on the GitHub release page, so `pip install rocm-cli` is
simply a convenient way to get them.

Supported platforms: Linux x86-64 (manylinux2014 or newer) and Windows x86-64.
No other platform wheels are published.

Source, issues, and documentation: https://github.com/ROCm/rocm-cli
";

/// The platforms a wheel is published for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Platform {
    LinuxAmd64,
    WindowsAmd64,
}

impl Platform {
    const fn wheel_tag(self) -> &'static str {
        match self {
            Self::LinuxAmd64 => LINUX_TAG,
            Self::WindowsAmd64 => WINDOWS_TAG,
        }
    }

    fn binary_names(self) -> Vec<String> {
        let suffix = match self {
            Self::LinuxAmd64 => "",
            Self::WindowsAmd64 => ".exe",
        };
        BINARY_STEMS
            .iter()
            .map(|stem| format!("{stem}{suffix}"))
            .collect()
    }
}

#[derive(clap::Args)]
pub struct WheelArgs {
    /// Directory holding the built rocm/rocmd binaries.
    #[arg(long, required_unless_present = "check_manylinux")]
    bin_dir: Option<PathBuf>,
    /// Platform to build the wheel for.
    #[arg(long, value_enum, required_unless_present = "check_manylinux")]
    platform: Option<Platform>,
    /// Release git tag, e.g. v0.1.0-rc.1.
    #[arg(long, conflicts_with = "version")]
    tag: Option<String>,
    /// Already-mapped PEP 440 version, e.g. 0.1.0rc1.
    #[arg(long)]
    version: Option<String>,
    /// Directory to write the wheel and its `.sha256` sidecar into. Defaults to
    /// `dist/wheels` under the workspace root.
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Directory holding the licence files to package. Defaults to the
    /// workspace root.
    #[arg(long)]
    repo_root: Option<PathBuf>,
    /// When --tag has no PEP 440 spelling (for example v0.1.0-preview.1), print
    /// a notice, write no wheel and exit 0 instead of failing. Any other error
    /// still fails.
    #[arg(long)]
    skip_unmappable_tag: bool,
    /// Verify the Linux wheel's binaries satisfy manylinux_2_17 with auditwheel,
    /// instead of building a wheel.
    #[arg(
        long,
        value_name = "WHEEL",
        conflicts_with_all = ["bin_dir", "platform", "tag", "version", "out_dir", "repo_root", "skip_unmappable_tag"]
    )]
    check_manylinux: Option<PathBuf>,
    /// auditwheel executable to run.
    #[arg(long, default_value = "auditwheel")]
    auditwheel: String,
}

/// The release tag has no PEP 440 spelling, so no wheel exists for it.
///
/// Kept apart from the other build errors because it is the one failure that is
/// not a defect: the release workflow accepts any `vX.Y.Z-<pre>` tag (a
/// `-preview.1`, for one), and PEP 440 cannot express most of them. Release CI
/// passes `--skip-unmappable-tag` so such a tag ships its archives without a
/// wheel instead of failing the whole release. Every other error still fails.
#[derive(Debug)]
struct UnmappableTag(String);

impl std::fmt::Display for UnmappableTag {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for UnmappableTag {}

/// Map a release git tag onto its PEP 440 version.
///
/// `vX.Y.Z` -> `X.Y.Z`, `-alpha.N`/`-experimental.N` -> `X.Y.ZaN`, `-beta.N` ->
/// `X.Y.ZbN`, `-rc.N` -> `X.Y.ZrcN`. Every other shape (nightly, staging and
/// `-preview.N` tags included) is an [`UnmappableTag`].
///
/// `-alpha.N` and `-experimental.N` intentionally collapse onto the same `aN`
/// form, because PEP 440 has one alpha marker and both tag spellings mean the
/// same thing here. The consequence is that only one of the two spellings may be
/// used per serial: pushing both `v1.2.3-experimental.1` and `v1.2.3-alpha.1`
/// produces the same wheel version twice, and PyPI refuses the second upload
/// because a released version can never be replaced.
fn pep440_version_from_tag(tag: &str) -> Result<String> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `tags_map_onto_pep440_versions` compiles it on every test run"
    )]
    static TAG: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^v?(?P<release>[0-9]+\.[0-9]+\.[0-9]+)(?:-(?P<kind>alpha|beta|rc|experimental)\.(?P<serial>[0-9]+))?$",
        )
        .expect("static pattern")
    });

    let tag = tag.trim();
    let Some(caps) = TAG.captures(tag) else {
        return Err(UnmappableTag(format!("tag is not a publishable release tag: {tag}")).into());
    };
    let release = &caps["release"];
    let Some(kind) = caps.name("kind") else {
        return Ok(release.to_string());
    };
    let marker = match kind.as_str() {
        "alpha" | "experimental" => "a",
        "beta" => "b",
        _ => "rc",
    };
    // The serial is kept as text with its leading zeros removed, so a serial of
    // any length maps the way an integer would.
    let serial = caps["serial"].trim_start_matches('0');
    let serial = if serial.is_empty() { "0" } else { serial };
    Ok(format!("{release}{marker}{serial}"))
}

/// Resolve the wheel version from a release tag or an already-mapped version.
fn resolve_version(tag: Option<&str>, version: Option<&str>) -> Result<String> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `explicit_versions_are_held_to_the_publishable_shape` compiles it on every test run"
    )]
    static PUBLISHABLE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?$").expect("static pattern")
    });

    // Every version this builder is allowed to emit is narrower than PEP 440, as
    // policy: local versions (`+local`) are illegal in a wheel filename, and this
    // project's release tags never spell a dev, post or epoch version, so a
    // version of that shape is a mistake rather than a release. `--version`
    // bypasses the tag mapper, so it is held to the same shape rather than
    // trusted. The wheel's version is the tag's: it is deliberately not compared
    // with `[workspace.package] version`, which every crate shares and which is
    // not bumped per release (see `build-support/version.rs`), and `rocm --version`
    // reports the tag, so the release job's smoke test is what ties the installed
    // binaries to the tag.
    let (resolved, source) = match (tag, version) {
        (Some(tag), None) => (pep440_version_from_tag(tag)?, format!("tag {tag}")),
        (None, Some(version)) => (version.to_string(), format!("version {version}")),
        _ => bail!("exactly one of --tag or --version is required"),
    };
    if !PUBLISHABLE.is_match(&resolved) {
        bail!(
            "{source} resolves to {resolved}, which is not a publishable wheel version \
             (expected X.Y.Z with an optional aN, bN, or rcN suffix; local, dev, post, and \
             epoch versions are refused)"
        );
    }
    Ok(resolved)
}

/// `sha256=` and the URL-safe, unpadded base64 of the SHA-256 digest: the form a
/// wheel's `RECORD` lists.
fn record_hash(data: &[u8]) -> Result<String> {
    let hex = rocm_core::crypto::sha256_hex(data);
    let digest = (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16))
        .collect::<Result<Vec<u8>, _>>()
        .context("the SHA-256 helper returned text that is not hex")?;
    Ok(format!("sha256={}", URL_SAFE_NO_PAD.encode(digest)))
}

fn metadata_text(version: &str) -> String {
    let mut lines = vec![
        "Metadata-Version: 2.4".to_string(),
        format!("Name: {DISTRIBUTION}"),
        format!("Version: {version}"),
        format!("Summary: {SUMMARY}"),
        "License-Expression: MIT".to_string(),
    ];
    lines.extend(
        LICENSE_FILES
            .iter()
            .map(|name| format!("License-File: {name}")),
    );
    lines.extend(
        [
            "Requires-Python: >=3.9",
            "Project-URL: Source, https://github.com/ROCm/rocm-cli",
            "Classifier: Environment :: Console",
            "Classifier: Intended Audience :: Developers",
            "Classifier: Operating System :: POSIX :: Linux",
            "Classifier: Operating System :: Microsoft :: Windows",
            "Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence",
            "Description-Content-Type: text/markdown",
            "",
        ]
        .map(String::from),
    );
    lines.push(DESCRIPTION.to_string());
    lines.join("\n")
}

fn wheel_text(platform_tag: &str) -> String {
    // The filename compresses a platform tag set with dots; the `WHEEL` file
    // lists each tag of the set on its own line.
    let mut text = format!("Wheel-Version: 1.0\nGenerator: {GENERATOR}\nRoot-Is-Purelib: false\n");
    for tag in platform_tag.split('.') {
        text.push_str("Tag: py3-none-");
        text.push_str(tag);
        text.push('\n');
    }
    text
}

/// One file of the wheel, in the order it is written.
struct Member {
    name: String,
    payload: Vec<u8>,
    mode: u32,
}

fn read_required(source: &Path, what: &str) -> Result<Vec<u8>> {
    if !source.is_file() {
        bail!("required {what} not found: {}", source.display());
    }
    fs::read(source).with_context(|| format!("failed to read {}", source.display()))
}

/// The wheel's files in stable write order, `RECORD` excluded.
fn collect_members(
    repo_root: &Path,
    bin_dir: &Path,
    platform: Platform,
    version: &str,
) -> Result<Vec<Member>> {
    let data_dir = format!("{NORMALIZED_NAME}-{version}.data/scripts");
    let dist_info = format!("{NORMALIZED_NAME}-{version}.dist-info");
    let mut members = Vec::new();

    for name in platform.binary_names() {
        members.push(Member {
            payload: read_required(&bin_dir.join(&name), "binary")?,
            name: format!("{data_dir}/{name}"),
            mode: SCRIPT_MODE,
        });
    }
    members.push(Member {
        name: format!("{dist_info}/METADATA"),
        payload: metadata_text(version).into_bytes(),
        mode: DATA_MODE,
    });
    members.push(Member {
        name: format!("{dist_info}/WHEEL"),
        payload: wheel_text(platform.wheel_tag()).into_bytes(),
        mode: DATA_MODE,
    });
    for name in LICENSE_FILES {
        members.push(Member {
            payload: read_required(&repo_root.join(name), "license file")?,
            name: format!("{dist_info}/licenses/{name}"),
            mode: DATA_MODE,
        });
    }
    Ok(members)
}

/// A CSV field, quoted only when it has to be.
fn csv_field(field: &str) -> Cow<'_, str> {
    if field.contains([',', '"', '\n', '\r']) {
        Cow::Owned(format!("\"{}\"", field.replace('"', "\"\"")))
    } else {
        Cow::Borrowed(field)
    }
}

/// The wheel's `RECORD`: one row per member, then the file's own row with empty
/// hash and size.
fn record_text(members: &[Member], record_name: &str) -> Result<String> {
    let mut rows = Vec::with_capacity(members.len() + 1);
    for member in members {
        rows.push(format!(
            "{},{},{}\n",
            csv_field(&member.name),
            record_hash(&member.payload)?,
            member.payload.len()
        ));
    }
    rows.push(format!("{},,\n", csv_field(record_name)));
    Ok(rows.concat())
}

fn file_options(mode: u32) -> Result<SimpleFileOptions> {
    let stamp = zip::DateTime::from_date_and_time(ZIP_YEAR, 1, 1, 0, 0, 0)
        .context("the fixed zip timestamp is out of range")?;
    Ok(SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .last_modified_time(stamp)
        .system(zip::System::Unix)
        .external_attributes((S_IFREG | mode) << 16))
}

/// Write the wheel and its `.sha256` sidecar and return the wheel path.
fn build_wheel(
    repo_root: &Path,
    bin_dir: &Path,
    platform: Platform,
    version: &str,
    out_dir: &Path,
) -> Result<PathBuf> {
    if !bin_dir.is_dir() {
        bail!("binary directory not found: {}", bin_dir.display());
    }
    let mut members = collect_members(repo_root, bin_dir, platform, version)?;
    let record_name = format!("{NORMALIZED_NAME}-{version}.dist-info/RECORD");
    let record = record_text(&members, &record_name)?.into_bytes();
    members.push(Member {
        name: record_name,
        payload: record,
        mode: DATA_MODE,
    });

    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create {}", out_dir.display()))?;
    let wheel_path = out_dir.join(format!(
        "{NORMALIZED_NAME}-{version}-py3-none-{}.whl",
        platform.wheel_tag()
    ));
    let file = fs::File::create(&wheel_path)
        .with_context(|| format!("failed to create {}", wheel_path.display()))?;
    let mut writer = zip::ZipWriter::new(file);
    for member in &members {
        writer
            .start_file(&member.name, file_options(member.mode)?)
            .with_context(|| format!("failed to add {} to the wheel", member.name))?;
        writer
            .write_all(&member.payload)
            .with_context(|| format!("failed to write {} into the wheel", member.name))?;
    }
    writer.finish().context("failed to finalize the wheel")?;
    crate::package::write_checksum(&wheel_path)?;
    Ok(wheel_path)
}

/// Judge `auditwheel show --json` output against the Linux wheel's tag.
///
/// Returns the platform tag auditwheel says the wheel's binaries need. Fails when
/// that tag needs a newer glibc than `manylinux_2_17`, when the binaries use CPU
/// extensions beyond the baseline, or when the report cannot be read as the object
/// this check understands: an unreadable report is a failed check, never a passed
/// one.
fn check_manylinux_report(report: &str) -> Result<String> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `manylinux_reports_are_judged_against_the_wheels_tag` compiles it on every test run"
    )]
    static MANYLINUX_TAG: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^(?:manylinux_(?P<major>[0-9]+)_(?P<minor>[0-9]+)|(?P<legacy>manylinux(?:1|2010|2014)))_x86_64$",
        )
        .expect("static pattern")
    });

    let data: serde_json::Value = serde_json::from_str(report)
        .map_err(|error| anyhow::anyhow!("auditwheel report is not JSON: {error}"))?;
    let Some(tag) = data.get("overall_tag").and_then(serde_json::Value::as_str) else {
        bail!("auditwheel report has no overall_tag");
    };
    let Some(caps) = MANYLINUX_TAG.captures(tag) else {
        bail!("auditwheel says the wheel needs {tag}, not manylinux");
    };
    // A number too long for `u64` can only be larger than the baseline.
    let number = |group: &str| {
        caps.name(group)
            .map_or(0, |found| found.as_str().parse().unwrap_or(u64::MAX))
    };
    let glibc = match caps.name("legacy").map(|found| found.as_str()) {
        Some("manylinux1") => (2, 5),
        Some("manylinux2010") => (2, 12),
        Some(_) => (2, 17),
        None => (number("major"), number("minor")),
    };
    if glibc > MANYLINUX_GLIBC {
        bail!("the wheel is tagged manylinux_2_17 but its binaries need {tag}");
    }
    if data.get("unsupported_isa") != Some(&serde_json::Value::Bool(false)) {
        bail!("auditwheel reports CPU extensions beyond the baseline");
    }
    Ok(tag.to_string())
}

/// The command that has `auditwheel` report, as JSON, what `wheel` needs.
fn auditwheel_command(auditwheel: &str, wheel: &Path) -> Command {
    let mut command = Command::new(auditwheel);
    command.args(["show", "--json"]).arg(wheel);
    command
}

/// Run `auditwheel show --json` on `wheel` and judge it.
fn check_manylinux(wheel: &Path, auditwheel: &str, deadline: Duration) -> Result<String> {
    let command = auditwheel_command(auditwheel, wheel);
    let output = rocm_core::process::run_with_timeout(command, deadline, "auditwheel")
        .with_context(|| format!("cannot run {auditwheel}"))?;
    if !output.status.success() {
        bail!(
            "auditwheel show failed ({}): {}",
            output
                .status
                .code()
                .map_or_else(|| output.status.to_string(), |code| code.to_string()),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    check_manylinux_report(&String::from_utf8_lossy(&output.stdout))
}

fn absolute(path: &Path) -> Result<PathBuf> {
    std::path::absolute(path).with_context(|| format!("failed to resolve {}", path.display()))
}

pub(crate) fn run(args: &WheelArgs) -> Result<()> {
    if let Some(wheel) = &args.check_manylinux {
        let tag = check_manylinux(wheel, &args.auditwheel, AUDITWHEEL_DEADLINE)?;
        let name = wheel.file_name().map_or_else(
            || wheel.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        println!("manylinux check: {name} needs {tag}");
        return Ok(());
    }
    // `bin_dir` and `platform` are required by the argument parser unless a
    // manylinux check was asked for, which returned above.
    let (Some(bin_dir), Some(platform)) = (&args.bin_dir, args.platform) else {
        bail!("--bin-dir and --platform are required");
    };
    let repo_root = match &args.repo_root {
        Some(root) => absolute(root)?,
        None => workspace_root()?,
    };
    let version = match resolve_version(args.tag.as_deref(), args.version.as_deref()) {
        Ok(version) => version,
        Err(error) if args.skip_unmappable_tag && error.is::<UnmappableTag>() => {
            println!("wheel skipped: {error}; no Python wheel is built for this tag");
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    let out_dir = match &args.out_dir {
        Some(dir) => absolute(dir)?,
        None => workspace_root()?.join("dist").join("wheels"),
    };
    let wheel = build_wheel(
        &repo_root,
        &absolute(bin_dir)?,
        platform,
        &version,
        &out_dir,
    )?;
    println!("wheel: {}", wheel.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Read as _;

    use clap::Parser;

    use super::*;

    /// A parser around [`WheelArgs`], so a test drives the same flags CI passes.
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: WheelArgs,
    }

    fn args(extra: &[&str]) -> Result<WheelArgs, clap::Error> {
        Cli::try_parse_from(std::iter::once("wheel").chain(extra.iter().copied()))
            .map(|cli| cli.args)
    }

    fn fake_repo(root: &Path) -> PathBuf {
        let repo = root.join("repo");
        fs::create_dir_all(&repo).expect("create the fake repository");
        for name in LICENSE_FILES {
            fs::write(repo.join(name), format!("{name} test content\n")).expect("write a licence");
        }
        repo
    }

    fn fake_binaries(dir: &Path, suffix: &str, magic: &[u8]) {
        fs::create_dir_all(dir).expect("create the binary directory");
        for stem in BINARY_STEMS {
            let mut payload = magic.to_vec();
            payload.extend_from_slice(stem.as_bytes());
            fs::write(dir.join(format!("{stem}{suffix}")), payload).expect("write a binary");
        }
    }

    fn open(path: &Path) -> zip::ZipArchive<fs::File> {
        zip::ZipArchive::new(fs::File::open(path).expect("open the wheel")).expect("read the wheel")
    }

    fn member_text(archive: &mut zip::ZipArchive<fs::File>, name: &str) -> String {
        let mut text = String::new();
        archive
            .by_name(name)
            .expect("the member exists")
            .read_to_string(&mut text)
            .expect("the member is text");
        text
    }

    fn member_names(archive: &zip::ZipArchive<fs::File>) -> std::collections::BTreeSet<String> {
        archive
            .file_names()
            .map(|name| name.expect("a readable name").into_owned())
            .collect()
    }

    #[test]
    fn tags_map_onto_pep440_versions() {
        for (tag, expected) in [
            ("v1.2.3", "1.2.3"),
            ("1.2.3", "1.2.3"),
            ("v1.2.3-alpha.4", "1.2.3a4"),
            ("v1.2.3-experimental.4", "1.2.3a4"),
            ("v1.2.3-beta.4", "1.2.3b4"),
            ("v1.2.3-rc.4", "1.2.3rc4"),
            ("v0.1.0-experimental.1", "0.1.0a1"),
            ("v0.3.0", "0.3.0"),
            ("v0.3.0-rc.1", "0.3.0rc1"),
            (" v1.2.3 \n", "1.2.3"),
            ("v1.2.3-rc.007", "1.2.3rc7"),
            ("v1.2.3-rc.0", "1.2.3rc0"),
            ("v1.2.3-rc.000", "1.2.3rc0"),
            (
                "v1.2.3-rc.99999999999999999999999",
                "1.2.3rc99999999999999999999999",
            ),
        ] {
            assert_eq!(
                pep440_version_from_tag(tag).expect("a mappable tag"),
                expected,
                "tag {tag:?}"
            );
        }
    }

    #[test]
    fn tags_without_a_pep440_spelling_are_unmappable_tag_errors() {
        for bad in [
            "nightly-20260804-abc1234",
            "staging-v1.2.3",
            "v1.2.3-experimental",
            "v1.2.3-alpha",
            "v1.2.3-pre.1",
            "v0.1.0-preview.1",
            "v1.2.3+build.5",
            "1.2",
            "v1.2.3.4",
            "",
        ] {
            let error = pep440_version_from_tag(bad).expect_err(bad);
            assert!(error.is::<UnmappableTag>(), "tag {bad:?} gave {error:#}");
        }
    }

    #[test]
    fn explicit_versions_are_held_to_the_publishable_shape() {
        for rejected in ["0.1.0+local", "0.1.0.dev1", "0.1.0.post1", "1!0.1.0"] {
            assert!(
                resolve_version(None, Some(rejected)).is_err(),
                "version {rejected} must be refused"
            );
        }
        assert_eq!(
            resolve_version(None, Some("0.1.0a1")).expect("a mapped pre-release"),
            "0.1.0a1"
        );
        assert_eq!(
            resolve_version(Some("v0.3.0"), None).expect("a release tag"),
            "0.3.0",
            "a release tag need not match the workspace version"
        );
        assert_eq!(
            resolve_version(Some("v0.1.0-experimental.1"), None).expect("a pre-release tag"),
            "0.1.0a1"
        );
        assert!(resolve_version(Some("v0.1.0"), Some("0.1.0")).is_err());
        assert!(resolve_version(None, None).is_err());
    }

    #[test]
    fn platforms_carry_their_wheel_tags_and_binary_names() {
        assert_eq!(Platform::WindowsAmd64.wheel_tag(), "win_amd64");
        assert_eq!(
            Platform::LinuxAmd64.wheel_tag(),
            "manylinux_2_17_x86_64.manylinux2014_x86_64"
        );
        assert_eq!(Platform::LinuxAmd64.binary_names(), ["rocm", "rocmd"]);
        assert_eq!(
            Platform::WindowsAmd64.binary_names(),
            ["rocm.exe", "rocmd.exe"]
        );
    }

    #[test]
    fn a_platform_outside_the_published_set_is_refused_when_parsing() {
        assert!(
            args(&[
                "--bin-dir",
                "b",
                "--platform",
                "darwin-arm64",
                "--tag",
                "v1.2.3"
            ])
            .is_err()
        );
        let parsed = args(&[
            "--bin-dir",
            "b",
            "--platform",
            "linux-amd64",
            "--tag",
            "v1.2.3",
        ])
        .expect("a published platform");
        assert_eq!(parsed.platform, Some(Platform::LinuxAmd64));
        let parsed = args(&[
            "--bin-dir",
            "b",
            "--platform",
            "windows-amd64",
            "--tag",
            "v1.2.3",
        ])
        .expect("a published platform");
        assert_eq!(parsed.platform, Some(Platform::WindowsAmd64));
    }

    #[test]
    fn the_manylinux_check_stands_alone() {
        assert!(args(&["--check-manylinux", "x.whl"]).is_ok());
        assert!(args(&["--check-manylinux", "x.whl", "--auditwheel", "aw"]).is_ok());
        assert!(
            args(&["--check-manylinux", "x.whl", "--bin-dir", "b"]).is_err(),
            "build arguments beside a manylinux check are refused"
        );
        assert!(args(&["--platform", "linux-amd64", "--tag", "v1.2.3"]).is_err());
        assert!(args(&["--bin-dir", "b", "--tag", "v1.2.3"]).is_err());
        assert!(
            args(&[
                "--bin-dir",
                "b",
                "--platform",
                "linux-amd64",
                "--tag",
                "v1",
                "--version",
                "1.0.0"
            ])
            .is_err()
        );
    }

    #[test]
    fn record_hashes_are_url_safe_unpadded_base64_of_the_digest() {
        // Known answers from Python's `hashlib` and `base64.urlsafe_b64encode`. The
        // empty input's hash has both a `-` and a `_`, which the standard
        // alphabet spells `+` and `/`.
        assert_eq!(
            record_hash(b"").expect("hash"),
            "sha256=47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU"
        );
        assert_eq!(
            record_hash(b"abc").expect("hash"),
            "sha256=ungWv48Bz-pBQUDeXa4iI7ADYaOWF3qctBD_YfIAFa0"
        );
    }

    #[test]
    fn csv_fields_are_quoted_only_when_they_have_to_be() {
        assert_eq!(csv_field("plain/path-1.0"), "plain/path-1.0");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(csv_field("two\nlines"), "\"two\nlines\"");
    }

    #[test]
    fn metadata_and_wheel_files_are_written_exactly() {
        assert_eq!(
            metadata_text("0.1.0a1"),
            "Metadata-Version: 2.4\nName: rocm-cli\nVersion: 0.1.0a1\n\
             Summary: Command-line control plane for local ROCm AI inference (rocm, rocmd).\n\
             License-Expression: MIT\nLicense-File: LICENSE.TXT\n\
             License-File: THIRD_PARTY_NOTICES.txt\nRequires-Python: >=3.9\n\
             Project-URL: Source, https://github.com/ROCm/rocm-cli\n\
             Classifier: Environment :: Console\nClassifier: Intended Audience :: Developers\n\
             Classifier: Operating System :: POSIX :: Linux\n\
             Classifier: Operating System :: Microsoft :: Windows\n\
             Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence\n\
             Description-Content-Type: text/markdown\n\n\
             # rocm-cli\n\n\
             `rocm-cli` distributes the prebuilt ROCm AI command-line control plane as a\n\
             Python wheel. Installing it places two native executables on your `PATH`:\n\n\
             - `rocm` — the user-facing CLI: discover hardware, install and serve models,\n  \
             chat with a local endpoint, and inspect system health.\n\
             - `rocmd` — the background daemon the CLI supervises for long-running engine\n  \
             services.\n\n\
             The wheel contains no Python code. It is a delivery vehicle for the same native\n\
             binaries published on the GitHub release page, so `pip install rocm-cli` is\n\
             simply a convenient way to get them.\n\n\
             Supported platforms: Linux x86-64 (manylinux2014 or newer) and Windows x86-64.\n\
             No other platform wheels are published.\n\n\
             Source, issues, and documentation: https://github.com/ROCm/rocm-cli\n"
        );
        assert_eq!(
            wheel_text(LINUX_TAG),
            "Wheel-Version: 1.0\nGenerator: rocm-cli xtask wheel\nRoot-Is-Purelib: false\n\
             Tag: py3-none-manylinux_2_17_x86_64\nTag: py3-none-manylinux2014_x86_64\n"
        );
        assert_eq!(
            wheel_text(WINDOWS_TAG),
            "Wheel-Version: 1.0\nGenerator: rocm-cli xtask wheel\nRoot-Is-Purelib: false\n\
             Tag: py3-none-win_amd64\n"
        );
    }

    /// Real `auditwheel show --json` reports (auditwheel 6.8.2, run in the
    /// `quay.io/pypa/manylinux2014_x86_64` image the release builds in, on a wheel
    /// made by the former `scripts/build_wheel.py`). Captured, not written by hand,
    /// so the keys the check reads are the real ones. This one is a program built
    /// on Ubuntu 24.04 (glibc 2.39) that calls `strlcpy`: the report this check has
    /// to reject.
    const REAL_REPORT_NEEDS_GLIBC_2_38: &str = r#"{
    "version": 1,
    "wheel": "rocm_cli-0.0.1rc1-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "pure": false,
    "overall_tag": "manylinux_2_38_x86_64",
    "sym_tag": "manylinux_2_38_x86_64",
    "pyfpe": false,
    "ucs2": false,
    "unsupported_isa": false,
    "versioned_symbols": {
        "libc.so.6": [
            "GLIBC_2.2.5",
            "GLIBC_2.34",
            "GLIBC_2.38",
            "GLIBC_2.4"
        ]
    },
    "external_libs": {},
    "policy_upgrades": {}
}"#;

    /// The same command on the `rocm` and `rocmd` the release container builds
    /// (`cargo build --release -p rocm -p rocmd`): the report it has to accept.
    const REAL_REPORT_RELEASE_BINARIES: &str = r#"{
    "version": 1,
    "wheel": "rocm_cli-0.0.1rc1-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "pure": false,
    "overall_tag": "manylinux_2_17_x86_64",
    "sym_tag": "manylinux_2_17_x86_64",
    "pyfpe": false,
    "ucs2": false,
    "unsupported_isa": false,
    "versioned_symbols": {
        "libc.so.6": [
            "GLIBC_2.10",
            "GLIBC_2.14",
            "GLIBC_2.15",
            "GLIBC_2.16",
            "GLIBC_2.2.5",
            "GLIBC_2.3",
            "GLIBC_2.3.2",
            "GLIBC_2.3.4",
            "GLIBC_2.4",
            "GLIBC_2.5",
            "GLIBC_2.6",
            "GLIBC_2.7",
            "GLIBC_2.9"
        ],
        "libdl.so.2": [
            "GLIBC_2.2.5"
        ],
        "libgcc_s.so.1": [
            "GCC_3.0",
            "GCC_3.3",
            "GCC_4.2.0"
        ],
        "libm.so.6": [
            "GLIBC_2.2.5"
        ],
        "libpthread.so.0": [
            "GLIBC_2.12",
            "GLIBC_2.2.5"
        ],
        "librt.so.1": [
            "GLIBC_2.2.5"
        ]
    },
    "external_libs": {},
    "policy_upgrades": {}
}"#;

    fn report(tag: &serde_json::Value, isa: &serde_json::Value) -> String {
        serde_json::json!({"overall_tag": tag, "unsupported_isa": isa}).to_string()
    }

    #[test]
    fn manylinux_reports_are_judged_against_the_wheels_tag() {
        let error = check_manylinux_report(REAL_REPORT_NEEDS_GLIBC_2_38)
            .expect_err("a glibc 2.38 report must be rejected");
        assert!(
            format!("{error:#}").contains("manylinux_2_38_x86_64"),
            "wrong rejection reason: {error:#}"
        );
        assert_eq!(
            check_manylinux_report(REAL_REPORT_RELEASE_BINARIES)
                .expect("the release binaries' report"),
            "manylinux_2_17_x86_64"
        );

        let no_isa = serde_json::Value::Bool(false);
        for good in [
            "manylinux_2_17_x86_64",
            "manylinux2014_x86_64",
            "manylinux_2_12_x86_64",
            "manylinux2010_x86_64",
            "manylinux_2_5_x86_64",
            "manylinux1_x86_64",
        ] {
            assert_eq!(
                check_manylinux_report(&report(&serde_json::json!(good), &no_isa))
                    .unwrap_or_else(|error| panic!("{good} must pass: {error:#}")),
                good
            );
        }
        // A binary built on a current glibc needs a tag newer than 2_17, which is
        // the failure this check exists to catch (`REAL_REPORT_NEEDS_GLIBC_2_38`).
        for bad in [
            serde_json::json!("manylinux_2_38_x86_64"),
            serde_json::json!("manylinux_2_18_x86_64"),
            serde_json::json!("manylinux_3_0_x86_64"),
            serde_json::json!("manylinux_2_99999999999999999999999_x86_64"),
            serde_json::json!("musllinux_1_2_x86_64"),
            serde_json::json!("manylinux_2_17_aarch64"),
            serde_json::json!("linux_x86_64"),
            serde_json::json!(""),
            serde_json::Value::Null,
            serde_json::json!(17),
        ] {
            assert!(
                check_manylinux_report(&report(&bad, &no_isa)).is_err(),
                "overall_tag {bad} must be rejected"
            );
        }
        assert!(
            check_manylinux_report(&report(
                &serde_json::json!("manylinux_2_17_x86_64"),
                &serde_json::Value::Bool(true)
            ))
            .is_err(),
            "unsupported ISA"
        );
        assert!(
            check_manylinux_report(&report(
                &serde_json::json!("manylinux_2_17_x86_64"),
                &serde_json::Value::Null
            ))
            .is_err(),
            "an ISA field that is not false"
        );
        assert!(
            check_manylinux_report(r#"{"overall_tag": "manylinux_2_17_x86_64"}"#).is_err(),
            "missing ISA field"
        );
        assert!(
            check_manylinux_report("The wheel is consistent").is_err(),
            "not JSON"
        );
        assert!(check_manylinux_report("[]").is_err(), "not an object");
    }

    #[test]
    fn a_missing_auditwheel_is_a_failed_check() {
        let error = check_manylinux(
            Path::new("x.whl"),
            "no-such-auditwheel-here",
            Duration::from_secs(30),
        )
        .expect_err("a program that is not there cannot pass the check");
        assert!(
            format!("{error:#}").contains("cannot run no-such-auditwheel-here"),
            "{error:#}"
        );
    }

    /// Where a stand-in `auditwheel` in `dir` writes the arguments it was run with.
    fn arguments_file(dir: &Path) -> PathBuf {
        dir.join("arguments.txt")
    }

    /// The arguments the stand-in in `dir` was last run with, one per element.
    /// The Unix stand-in writes one argument per line; the Windows one writes `%*`,
    /// the whole argument text, which the arguments these tests pass (no spaces in
    /// any of them) split on whitespace into the same elements.
    fn recorded_arguments(dir: &Path) -> Vec<String> {
        let text = fs::read_to_string(arguments_file(dir))
            .expect("the stand-in recorded the arguments it was run with");
        text.split_whitespace().map(str::to_string).collect()
    }

    /// Plant a stand-in `auditwheel` that records its arguments (see
    /// [`recorded_arguments`]), prints `stdout` and `stderr`, then exits with
    /// `code`, or that sleeps for 30 seconds when `sleeps` is given.
    fn stub_auditwheel(dir: &Path, stdout: &str, stderr: &str, code: i32, sleeps: bool) -> PathBuf {
        #[cfg(unix)]
        {
            let path = dir.join("auditwheel");
            let body = if sleeps {
                "#!/bin/sh\nsleep 30\n".to_string()
            } else {
                format!(
                    "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\n\
                     cat <<'STDOUT_END'\n{stdout}\nSTDOUT_END\n\
                     cat >&2 <<'STDERR_END'\n{stderr}\nSTDERR_END\nexit {code}\n",
                    arguments_file(dir).display()
                )
            };
            rocm_core::fake_executable::write_fake_executable(&path, body).expect("write the stub");
            path
        }
        #[cfg(windows)]
        {
            let path = dir.join("auditwheel.cmd");
            let body = if sleeps {
                "@echo off\r\nping -n 31 127.0.0.1 >NUL\r\n".to_string()
            } else {
                let stdout_file = dir.join("stub-stdout.txt");
                let stderr_file = dir.join("stub-stderr.txt");
                fs::write(&stdout_file, stdout).expect("write the stub's stdout");
                fs::write(&stderr_file, stderr).expect("write the stub's stderr");
                format!(
                    "@echo off\r\n>\"{}\" echo %*\r\n\
                     type \"{}\"\r\ntype \"{}\" 1>&2\r\nexit /b {code}\r\n",
                    arguments_file(dir).display(),
                    stdout_file.display(),
                    stderr_file.display()
                )
            };
            fs::write(&path, body).expect("write the stub");
            path
        }
    }

    /// The command is checked here without running anything, so this holds on every
    /// host. The Windows stand-in's own recording of the arguments runs only on the
    /// Windows CI job.
    #[test]
    fn auditwheel_is_asked_to_show_json_for_exactly_the_wheel_it_is_given() {
        let command = auditwheel_command("some-auditwheel", Path::new("dist/x.whl"));
        assert_eq!(command.get_program(), "some-auditwheel");
        let arguments: Vec<String> = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        assert_eq!(arguments, ["show", "--json", "dist/x.whl"]);
    }

    #[test]
    fn auditwheel_is_run_as_show_json_on_the_wheel_and_its_report_is_judged() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let stub = stub_auditwheel(dir.path(), REAL_REPORT_RELEASE_BINARIES, "", 0, false);
        let tag = check_manylinux(
            Path::new("x.whl"),
            &stub.to_string_lossy(),
            Duration::from_mins(1),
        )
        .expect("the release binaries' report passes through the runner");
        assert_eq!(tag, "manylinux_2_17_x86_64");
        assert_eq!(
            recorded_arguments(dir.path()),
            ["show", "--json", "x.whl"],
            "the program was run with the subcommand, the flag and the wheel, and nothing else"
        );

        let rejecting = stub_auditwheel(dir.path(), REAL_REPORT_NEEDS_GLIBC_2_38, "", 0, false);
        let error = check_manylinux(
            Path::new("x.whl"),
            &rejecting.to_string_lossy(),
            Duration::from_mins(1),
        )
        .expect_err("a report that needs a newer glibc fails the check");
        assert!(
            format!("{error:#}").contains("manylinux_2_38_x86_64"),
            "{error:#}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_auditwheel_killed_by_a_signal_fails_the_check_naming_the_signal() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let stub = dir.path().join("auditwheel");
        rocm_core::fake_executable::write_fake_executable(&stub, "#!/bin/sh\nkill -9 $$\n")
            .expect("write the stub");
        let error = check_manylinux(
            Path::new("x.whl"),
            &stub.to_string_lossy(),
            Duration::from_mins(1),
        )
        .expect_err("a killed auditwheel is a failed check");
        let text = format!("{error:#}");
        assert!(
            text.contains("auditwheel show failed (signal: 9"),
            "a signal has no exit code, so the status names it: {text}"
        );
    }

    #[test]
    fn an_auditwheel_that_exits_non_zero_fails_the_check_with_its_stderr() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let stub = stub_auditwheel(
            dir.path(),
            REAL_REPORT_RELEASE_BINARIES,
            "cannot read the wheel",
            3,
            false,
        );
        let error = check_manylinux(
            Path::new("x.whl"),
            &stub.to_string_lossy(),
            Duration::from_mins(1),
        )
        .expect_err("a failing auditwheel is a failed check, whatever it printed first");
        let text = format!("{error:#}");
        assert!(
            text.contains("auditwheel show failed (3)") && text.contains("cannot read the wheel"),
            "{text}"
        );
    }

    #[test]
    fn an_auditwheel_that_outruns_its_deadline_fails_the_check() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let stub = stub_auditwheel(dir.path(), "", "", 0, true);
        let started = std::time::Instant::now();
        let error = check_manylinux(
            Path::new("x.whl"),
            &stub.to_string_lossy(),
            Duration::from_secs(1),
        )
        .expect_err("a hung auditwheel is a failed check");
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the deadline did not stop it: {:?}",
            started.elapsed()
        );
        assert!(format!("{error:#}").contains("cannot run"), "{error:#}");
    }

    #[test]
    fn a_linux_wheel_has_the_expected_members_attributes_and_metadata() {
        let root = tempfile::tempdir().expect("scratch directory");
        let repo = fake_repo(root.path());
        let bin_dir = root.path().join("bin");
        fake_binaries(&bin_dir, "", b"\x7fELF fake ");
        let version = resolve_version(Some("v0.1.0-experimental.1"), None).expect("version");
        assert_eq!(version, "0.1.0a1");

        let wheel = build_wheel(
            &repo,
            &bin_dir,
            Platform::LinuxAmd64,
            &version,
            &root.path().join("out"),
        )
        .expect("the wheel builds");
        assert_eq!(
            wheel.file_name().and_then(|name| name.to_str()),
            Some("rocm_cli-0.1.0a1-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
        );
        let sidecar =
            fs::read_to_string(format!("{}.sha256", wheel.display())).expect("the sidecar");
        let digest = rocm_core::crypto::sha256_hex(fs::read(&wheel).expect("read the wheel"));
        assert_eq!(
            sidecar,
            format!(
                "{digest}  {}\n",
                wheel.file_name().expect("file name").to_string_lossy()
            ),
            "the sidecar's contents"
        );

        let dist_info = "rocm_cli-0.1.0a1.dist-info";
        let scripts = "rocm_cli-0.1.0a1.data/scripts";
        let expected: std::collections::BTreeSet<String> = [
            format!("{scripts}/rocm"),
            format!("{scripts}/rocmd"),
            format!("{dist_info}/METADATA"),
            format!("{dist_info}/WHEEL"),
            format!("{dist_info}/licenses/LICENSE.TXT"),
            format!("{dist_info}/licenses/THIRD_PARTY_NOTICES.txt"),
            format!("{dist_info}/RECORD"),
        ]
        .into_iter()
        .collect();
        let mut archive = open(&wheel);
        assert_eq!(member_names(&archive), expected);

        for name in [format!("{scripts}/rocm"), format!("{scripts}/rocmd")] {
            let entry = archive.by_name(&name).expect("a binary");
            let attributes = entry.external_attributes() >> 16;
            assert_eq!(attributes & 0o7777, 0o755, "{name} mode");
            assert_eq!(
                attributes & 0o170_000,
                0o100_000,
                "{name} is missing the regular-file bit"
            );
            assert_eq!(entry.system(), zip::System::Unix, "{name} creator system");
            let stamp = entry.last_modified().expect("a timestamp");
            assert_eq!(
                (
                    stamp.year(),
                    stamp.month(),
                    stamp.day(),
                    stamp.hour(),
                    stamp.minute(),
                    stamp.second()
                ),
                (1980, 1, 1, 0, 0, 0),
                "{name} has a non-fixed timestamp"
            );
        }
        let metadata_attributes = archive
            .by_name(&format!("{dist_info}/METADATA"))
            .expect("metadata")
            .external_attributes();
        assert_eq!((metadata_attributes >> 16) & 0o7777, 0o644);

        let wheel_meta = member_text(&mut archive, &format!("{dist_info}/WHEEL"));
        assert!(
            wheel_meta.contains("Root-Is-Purelib: false"),
            "{wheel_meta}"
        );
        for tag in ["manylinux_2_17_x86_64", "manylinux2014_x86_64"] {
            assert!(
                wheel_meta.contains(&format!("Tag: py3-none-{tag}\n")),
                "WHEEL is missing the {tag} tag line"
            );
        }
        let metadata = member_text(&mut archive, &format!("{dist_info}/METADATA"));
        for required in [
            "Metadata-Version: 2.4",
            "Name: rocm-cli",
            "Version: 0.1.0a1",
            "License-File: LICENSE.TXT",
            "License-File: THIRD_PARTY_NOTICES.txt",
        ] {
            assert!(
                metadata.contains(required),
                "METADATA is missing {required:?}"
            );
        }

        let record = member_text(&mut archive, &format!("{dist_info}/RECORD"));
        let rows: Vec<Vec<&str>> = record
            .lines()
            .map(|line| line.split(',').collect())
            .collect();
        assert_eq!(
            rows.iter()
                .map(|row| row[0].to_string())
                .collect::<std::collections::BTreeSet<_>>(),
            expected,
            "RECORD lists every member once"
        );
        for row in rows {
            assert_eq!(row.len(), 3, "{row:?}");
            if row[0] == format!("{dist_info}/RECORD") {
                assert!(
                    row[1].is_empty() && row[2].is_empty(),
                    "RECORD's own row must have empty fields"
                );
                continue;
            }
            let mut payload = Vec::new();
            archive
                .by_name(row[0])
                .expect("a member")
                .read_to_end(&mut payload)
                .expect("read it");
            assert_eq!(
                row[1],
                record_hash(&payload).expect("hash"),
                "RECORD hash for {}",
                row[0]
            );
            assert_eq!(
                row[2],
                payload.len().to_string(),
                "RECORD size for {}",
                row[0]
            );
        }
    }

    #[test]
    fn consecutive_builds_are_byte_identical() {
        let root = tempfile::tempdir().expect("scratch directory");
        let repo = fake_repo(root.path());
        let bin_dir = root.path().join("bin");
        fake_binaries(&bin_dir, "", b"\x7fELF fake ");
        let first = build_wheel(
            &repo,
            &bin_dir,
            Platform::LinuxAmd64,
            "0.1.0a1",
            &root.path().join("out-a"),
        )
        .expect("first build");
        let second = build_wheel(
            &repo,
            &bin_dir,
            Platform::LinuxAmd64,
            "0.1.0a1",
            &root.path().join("out-b"),
        )
        .expect("second build");
        assert_eq!(
            fs::read(first).expect("first wheel"),
            fs::read(second).expect("second wheel")
        );
    }

    #[test]
    fn a_windows_wheel_needs_exe_binaries_and_carries_the_windows_tag() {
        let root = tempfile::tempdir().expect("scratch directory");
        let repo = fake_repo(root.path());
        let empty = root.path().join("bin-win");
        fs::create_dir_all(&empty).expect("create the empty binary directory");
        let error = build_wheel(
            &repo,
            &empty,
            Platform::WindowsAmd64,
            "0.1.0a1",
            &root.path().join("out-win"),
        )
        .expect_err("a Windows wheel with missing binaries must fail");
        assert!(
            format!("{error:#}").contains("required binary not found"),
            "{error:#}"
        );

        // Binaries without the `.exe` suffix are not the Windows binaries.
        let linux_named = root.path().join("bin-linux-named");
        fake_binaries(&linux_named, "", b"MZ fake ");
        assert!(
            build_wheel(
                &repo,
                &linux_named,
                Platform::WindowsAmd64,
                "0.1.0a1",
                &root.path().join("out-x")
            )
            .is_err()
        );

        let ok = root.path().join("bin-win-ok");
        fake_binaries(&ok, ".exe", b"MZ fake ");
        let wheel = build_wheel(
            &repo,
            &ok,
            Platform::WindowsAmd64,
            "0.1.0a1",
            &root.path().join("out-win-ok"),
        )
        .expect("the Windows wheel builds");
        assert_eq!(
            wheel.file_name().and_then(|name| name.to_str()),
            Some("rocm_cli-0.1.0a1-py3-none-win_amd64.whl")
        );
        let mut archive = open(&wheel);
        let dist_info = "rocm_cli-0.1.0a1.dist-info";
        let scripts = "rocm_cli-0.1.0a1.data/scripts";
        let expected: std::collections::BTreeSet<String> = [
            format!("{scripts}/rocm.exe"),
            format!("{scripts}/rocmd.exe"),
            format!("{dist_info}/METADATA"),
            format!("{dist_info}/WHEEL"),
            format!("{dist_info}/licenses/LICENSE.TXT"),
            format!("{dist_info}/licenses/THIRD_PARTY_NOTICES.txt"),
            format!("{dist_info}/RECORD"),
        ]
        .into_iter()
        .collect();
        assert_eq!(member_names(&archive), expected);
        let wheel_meta = member_text(&mut archive, &format!("{dist_info}/WHEEL"));
        assert!(
            wheel_meta.contains("Tag: py3-none-win_amd64\n"),
            "{wheel_meta}"
        );
    }

    #[test]
    fn a_missing_binary_directory_or_licence_file_fails_the_build() {
        let root = tempfile::tempdir().expect("scratch directory");
        let repo = fake_repo(root.path());
        let bin_dir = root.path().join("bin");
        fake_binaries(&bin_dir, "", b"\x7fELF fake ");
        let error = build_wheel(
            &repo,
            &root.path().join("no-such-dir"),
            Platform::LinuxAmd64,
            "0.1.0",
            &root.path().join("o"),
        )
        .expect_err("no binary directory");
        assert!(
            format!("{error:#}").contains("binary directory not found"),
            "{error:#}"
        );

        fs::remove_file(repo.join("THIRD_PARTY_NOTICES.txt")).expect("remove a licence");
        let error = build_wheel(
            &repo,
            &bin_dir,
            Platform::LinuxAmd64,
            "0.1.0",
            &root.path().join("o"),
        )
        .expect_err("no licence file");
        assert!(
            format!("{error:#}").contains("required license file not found"),
            "{error:#}"
        );
    }

    #[test]
    fn a_tag_with_no_wheel_spelling_is_skipped_only_when_the_caller_opts_in() {
        let root = tempfile::tempdir().expect("scratch directory");
        let repo = fake_repo(root.path());
        let bin_dir = root.path().join("bin");
        fake_binaries(&bin_dir, "", b"\x7fELF fake ");
        let out_dir = root.path().join("out-skip");
        let common = |tag: &str, bin: &Path, skip: bool| {
            let mut argv = vec![
                "--bin-dir".to_string(),
                bin.display().to_string(),
                "--platform".to_string(),
                "linux-amd64".to_string(),
                "--repo-root".to_string(),
                repo.display().to_string(),
                "--out-dir".to_string(),
                out_dir.display().to_string(),
                "--tag".to_string(),
                tag.to_string(),
            ];
            if skip {
                argv.push("--skip-unmappable-tag".to_string());
            }
            let refs: Vec<&str> = argv.iter().map(String::as_str).collect();
            args(&refs).expect("the arguments parse")
        };

        run(&common("v0.1.0-preview.1", &bin_dir, true))
            .expect("an unmappable tag with the skip flag must succeed");
        assert!(
            !out_dir.exists() || fs::read_dir(&out_dir).expect("list").next().is_none(),
            "a skipped tag must not leave a wheel behind"
        );

        let error = run(&common("v0.1.0-preview.1", &bin_dir, false))
            .expect_err("an unmappable tag without the skip flag must fail");
        assert!(error.is::<UnmappableTag>(), "{error:#}");

        // The opt-in covers the tag shape only: a mappable tag whose binaries are
        // missing is a real release defect and still fails.
        let error = run(&common(
            "v0.1.0",
            &root.path().join("no-such-bin-dir"),
            true,
        ))
        .expect_err("the skip flag must not forgive a build failure");
        assert!(!error.is::<UnmappableTag>(), "{error:#}");

        // Nor does it forgive a version that fails for another reason than the tag's
        // shape: an explicit `--version` outside the publishable shape still fails.
        let unpublishable = args(&[
            "--bin-dir",
            &bin_dir.display().to_string(),
            "--platform",
            "linux-amd64",
            "--repo-root",
            &repo.display().to_string(),
            "--out-dir",
            &out_dir.display().to_string(),
            "--version",
            "0.1.0+local",
            "--skip-unmappable-tag",
        ])
        .expect("the arguments parse");
        let error = run(&unpublishable).expect_err("an unpublishable version is not skipped");
        assert!(!error.is::<UnmappableTag>(), "{error:#}");

        run(&common("v0.1.0", &bin_dir, true)).expect("a mappable tag builds with the flag set");
        assert!(
            out_dir
                .join("rocm_cli-0.1.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
                .is_file()
        );
    }
}
