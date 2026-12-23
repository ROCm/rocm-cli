// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask bump-pins`: keep the pinned Lemonade release current.
//!
//! `check` downloads the archives of the release `runtime-deps.toml` pins and
//! fails when either does not resolve, so a pin whose assets were taken down
//! reaches the team instead of surfacing as a failed install on a user's host.
//!
//! `propose` reads the upstream release list, and when a stable release newer
//! than the pin has both embeddable archives it records what a bump records
//! (see the pinned-versions section of `docs/engine-plugins.md`): the version
//! in `runtime-deps.toml`, the two archive digests, and the glibc and OpenSSL
//! versions the Linux `lemond` links against, read with `objdump -T`. It
//! rewrites those files and describes the change for a pull request; the
//! workflow (`.github/workflows/lemonade-pin-bump.yml`) commits and opens it.
//! What nothing can read from an archive (the install request and events
//! `backend_install.rs` follows) stays with the reviewer, and the pull request
//! text says so.
//!
//! The archive names and URLs come from `rocm_deps`, the functions the
//! downloader itself uses, so a check cannot request a name the engine never
//! would. Any failed download counts as unreachable, whatever the status.
//!
//! Drafts, release candidates and pre-releases are never proposed, and the
//! newest release is the highest version, not the latest publication, so a
//! patch release of an older line does not displace a newer line.

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use flate2::read::GzDecoder;
use regex::Regex;
use rocm_core::{DownloadRequest, download_file_streaming};
use rocm_deps::{LEMONADE_GITHUB_REPO, lemonade_archive_name, lemonade_download_url};
use semver::Version;
use serde::Deserialize;

use crate::paths;

/// The pin file, relative to the workspace root.
const PIN_FILE: &str = "runtime-deps.toml";

/// The source recording the archive digests and the Linux host needs.
const INSTALL_FILE: &str = "engines/lemonade/src/install.rs";

/// How long one archive download may take.
const FETCH_TIMEOUT: Duration = Duration::from_mins(10);

/// The newest releases read from the release list. The list is newest
/// published first, so a stable release is always among the latest hundred.
const RELEASES_PER_PAGE: u32 = 100;

/// An embeddable archive flavour: the host token and extension in its name.
#[derive(Clone, Copy)]
struct Platform {
    os_arch: &'static str,
    extension: &'static str,
}

/// The Linux archive, the one whose `lemond` the host-library check reads.
const LINUX: Platform = Platform {
    os_arch: "ubuntu-x64",
    extension: "tar.gz",
};

const WINDOWS: Platform = Platform {
    os_arch: "windows-x64",
    extension: "zip",
};

#[derive(clap::Args)]
pub(crate) struct Args {
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Download the archives of the pinned release and fail when one does not
    /// resolve.
    Check,
    /// When a newer stable Lemonade release exists, rewrite the pin, the
    /// archive digests and the Linux host needs to it. Exits 0 with nothing
    /// changed when the pin is current.
    Propose {
        /// Write the pull request text for the bump here.
        #[arg(long)]
        body_out: Option<PathBuf>,
        /// Append `bump`, `version` and `previous` lines here. Defaults to
        /// the file `GITHUB_OUTPUT` names, when it is set.
        #[arg(long)]
        github_output: Option<PathBuf>,
    },
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<Asset>,
}

#[derive(Deserialize)]
struct Asset {
    name: String,
    /// `sha256:<hex>`, when GitHub reports one for the asset.
    digest: Option<String>,
}

/// The release a bump would pin, with the digests GitHub reports for it.
#[derive(Debug, PartialEq, Eq)]
struct Newest {
    version: Version,
    linux_digest: Option<String>,
    windows_digest: Option<String>,
}

/// What the Linux `lemond` links against.
#[derive(Debug, PartialEq, Eq)]
struct LemondNeeds {
    glibc: String,
    openssl: String,
}

/// What a bump changed, for the pull request text and the workflow.
#[derive(Debug, PartialEq, Eq)]
struct Proposal {
    previous: Version,
    version: Version,
    linux_sha256: String,
    windows_sha256: String,
    needs: LemondNeeds,
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    UpToDate { pinned: Version, newest: Version },
    Proposed(Proposal),
}

/// The two effects the logic needs from the host, so tests run offline.
struct Io<'a> {
    /// Download `url` to `destination` and return its SHA-256 in lowercase hex.
    download: &'a dyn Fn(&str, &Path) -> Result<String>,
    /// The `objdump -T` listing of the binary at the path.
    objdump: &'a dyn Fn(&Path) -> Result<String>,
}

pub(crate) fn run(args: &Args) -> Result<()> {
    let root = paths::workspace_root()?;
    let work = tempfile::tempdir().context("failed to create a scratch directory")?;
    let io = Io {
        download: &download,
        objdump: &objdump,
    };
    match &args.mode {
        Mode::Check => check_pinned(&root, work.path(), &io),
        Mode::Propose {
            body_out,
            github_output,
        } => {
            let releases = list_releases()?;
            let outcome = propose(&root, &releases, work.path(), &io)?;
            report(&outcome);
            if let Outcome::Proposed(proposal) = &outcome
                && let Some(path) = body_out
            {
                fs::write(path, render_body(proposal))
                    .with_context(|| format!("failed to write {}", path.display()))?;
            }
            let output = github_output
                .clone()
                .or_else(|| std::env::var_os("GITHUB_OUTPUT").map(PathBuf::from));
            if let Some(path) = output {
                write_outputs(&path, &outcome)?;
            }
            Ok(())
        }
    }
}

fn download(url: &str, destination: &Path) -> Result<String> {
    let outcome = download_file_streaming(&DownloadRequest::new(url, destination, FETCH_TIMEOUT))?;
    Ok(outcome.sha256)
}

fn objdump(binary: &Path) -> Result<String> {
    let output = Command::new("objdump")
        .arg("-T")
        .arg(binary)
        .output()
        .context("failed to run `objdump` (binutils)")?;
    if !output.status.success() {
        bail!(
            "`objdump -T {}` failed: {}",
            binary.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn list_releases() -> Result<String> {
    let output = Command::new("gh")
        .args([
            "api",
            "-H",
            "Accept: application/vnd.github+json",
            &format!("repos/{LEMONADE_GITHUB_REPO}/releases?per_page={RELEASES_PER_PAGE}"),
        ])
        .output()
        .context("failed to run `gh`")?;
    if !output.status.success() {
        bail!(
            "could not list the {LEMONADE_GITHUB_REPO} releases: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    String::from_utf8(output.stdout).context("the release list is not UTF-8")
}

/// The version `runtime-deps.toml` pins for Lemonade.
fn pinned_version(pin_text: &str) -> Result<Version> {
    let doc: toml::Value = toml::from_str(pin_text).context("runtime-deps.toml is not TOML")?;
    let version = doc
        .get("runtime")
        .and_then(|runtime| runtime.get("lemonade"))
        .and_then(|lemonade| lemonade.get("version"))
        .and_then(toml::Value::as_str)
        .context("runtime-deps.toml has no runtime.lemonade.version")?;
    Version::parse(version).with_context(|| format!("the pinned {version:?} is not a version"))
}

/// The highest stable release that carries both embeddable archives.
fn newest_stable(releases: &[Release]) -> Option<Newest> {
    releases
        .iter()
        .filter(|release| !release.draft && !release.prerelease)
        .filter_map(|release| {
            let version = Version::parse(release.tag_name.strip_prefix('v')?).ok()?;
            if !version.pre.is_empty() {
                return None;
            }
            let digest_of = |platform: Platform| {
                let name = lemonade_archive_name(
                    &version.to_string(),
                    platform.os_arch,
                    platform.extension,
                );
                release
                    .assets
                    .iter()
                    .find(|asset| asset.name == name)
                    .map(|asset| asset.digest.clone())
            };
            Some(Newest {
                linux_digest: digest_of(LINUX)?,
                windows_digest: digest_of(WINDOWS)?,
                version,
            })
        })
        .max_by(|a, b| a.version.cmp(&b.version))
}

fn archive_url(version: &Version, platform: Platform) -> (String, String) {
    let name = lemonade_archive_name(&version.to_string(), platform.os_arch, platform.extension);
    (lemonade_download_url(&version.to_string(), &name), name)
}

/// Download one archive into `dir` and return its path and SHA-256.
fn fetch(
    io: &Io<'_>,
    version: &Version,
    platform: Platform,
    dir: &Path,
) -> Result<(PathBuf, String)> {
    let (url, name) = archive_url(version, platform);
    let path = dir.join(name);
    let sha256 = (io.download)(&url, &path).with_context(|| format!("could not fetch {url}"))?;
    Ok((path, sha256))
}

fn check_pinned(root: &Path, work: &Path, io: &Io<'_>) -> Result<()> {
    let pinned = pinned_version(&read(&root.join(PIN_FILE))?)?;
    let mut unreachable = Vec::new();
    for platform in [LINUX, WINDOWS] {
        if let Err(error) = fetch(io, &pinned, platform, work) {
            println!("::error title=Pinned Lemonade unreachable::{error:#}");
            unreachable.push(format!("{error:#}"));
        }
    }
    if !unreachable.is_empty() {
        bail!(
            "the pinned Lemonade {pinned} is unreachable:\n{}",
            unreachable.join("\n")
        );
    }
    println!("the pinned Lemonade {pinned} resolves for both archives");
    Ok(())
}

fn propose(root: &Path, releases_json: &str, work: &Path, io: &Io<'_>) -> Result<Outcome> {
    let pin_path = root.join(PIN_FILE);
    let install_path = root.join(INSTALL_FILE);
    let pin_text = read(&pin_path)?;
    let pinned = pinned_version(&pin_text)?;

    let releases: Vec<Release> =
        serde_json::from_str(releases_json).context("the release list is not the expected JSON")?;
    let Some(newest) = newest_stable(&releases) else {
        bail!("no stable {LEMONADE_GITHUB_REPO} release carries both embeddable archives");
    };
    if newest.version <= pinned {
        return Ok(Outcome::UpToDate {
            pinned,
            newest: newest.version,
        });
    }

    let (linux_path, linux_sha256) = fetch(io, &newest.version, LINUX, work)?;
    let (_, windows_sha256) = fetch(io, &newest.version, WINDOWS, work)?;
    for (platform, computed, published) in [
        (LINUX, &linux_sha256, &newest.linux_digest),
        (WINDOWS, &windows_sha256, &newest.windows_digest),
    ] {
        if let Some(published) = published
            && published.strip_prefix("sha256:") != Some(computed.as_str())
        {
            bail!(
                "the {} archive hashes to {computed}, but GitHub reports {published} for it",
                platform.os_arch
            );
        }
    }
    let needs = lemond_needs(&linux_path, io)?;

    let new_pin = rewrite_pin_file(&pin_text, &newest.version)?;
    let new_install = rewrite_install_source(
        &read(&install_path)?,
        &linux_sha256,
        &windows_sha256,
        &needs,
    )?;
    fs::write(&pin_path, new_pin).with_context(|| format!("failed to write {PIN_FILE}"))?;
    fs::write(&install_path, new_install)
        .with_context(|| format!("failed to write {INSTALL_FILE}"))?;
    Ok(Outcome::Proposed(Proposal {
        previous: pinned,
        version: newest.version,
        linux_sha256,
        windows_sha256,
        needs,
    }))
}

fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))
}

/// Read the glibc and OpenSSL versions the `lemond` in `archive` needs.
fn lemond_needs(archive: &Path, io: &Io<'_>) -> Result<LemondNeeds> {
    let file =
        fs::File::open(archive).with_context(|| format!("failed to open {}", archive.display()))?;
    let mut tarball = tar::Archive::new(GzDecoder::new(file));
    let extracted = archive.with_extension("lemond");
    let mut found = false;
    for entry in tarball.entries().context("failed to read the archive")? {
        let mut entry = entry.context("failed to read an archive entry")?;
        let is_lemond = entry.header().entry_type().is_file()
            && entry
                .path()?
                .file_name()
                .is_some_and(|name| name == "lemond");
        if is_lemond {
            entry
                .unpack(&extracted)
                .context("failed to extract lemond")?;
            found = true;
            break;
        }
    }
    if !found {
        bail!("{} contains no lemond", archive.display());
    }
    parse_needs(&(io.objdump)(&extracted)?)
}

#[expect(
    clippy::expect_used,
    reason = "a literal pattern; every one below is used by a test that runs on each test run"
)]
fn literal_pattern(pattern: &str) -> Regex {
    Regex::new(pattern).expect("a literal pattern is valid")
}

static GLIBC_VERSION: LazyLock<Regex> =
    LazyLock::new(|| literal_pattern(r"\bGLIBC_(\d+(?:\.\d+)+)\b"));

static OPENSSL_VERSION: LazyLock<Regex> =
    LazyLock::new(|| literal_pattern(r"\bOPENSSL_(\d+(?:\.\d+)+)\b"));

/// The newest `GLIBC_*` and `OPENSSL_*` versions an `objdump -T` listing names.
fn parse_needs(listing: &str) -> Result<LemondNeeds> {
    let newest = |pattern: &Regex, family: &str| -> Result<String> {
        pattern
            .captures_iter(listing)
            .map(|captures| captures[1].to_owned())
            .max_by_key(|version| numeric_parts(version))
            .with_context(|| format!("the lemond listing names no {family} version"))
    };
    Ok(LemondNeeds {
        glibc: newest(&GLIBC_VERSION, "GLIBC")?,
        openssl: newest(&OPENSSL_VERSION, "OPENSSL")?,
    })
}

/// `2.38` as `[2, 38]`, so versions order numerically (`2.4` below `2.38`).
fn numeric_parts(version: &str) -> Vec<u64> {
    version
        .split('.')
        .map(|part| part.parse().unwrap_or(0))
        .collect()
}

/// `text` with the Lemonade version in `[runtime.lemonade]` replaced, and
/// every other line, comments included, kept as it was.
fn rewrite_pin_file(text: &str, version: &Version) -> Result<String> {
    let mut in_table = false;
    let mut replaced = false;
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_table = trimmed == "[runtime.lemonade]";
        }
        if in_table && !replaced && trimmed.starts_with("version") && trimmed.contains('=') {
            let ending = if line.ends_with('\n') { "\n" } else { "" };
            write!(out, "version = \"{version}\"{ending}")?;
            replaced = true;
        } else {
            out.push_str(line);
        }
    }
    if !replaced {
        bail!("{PIN_FILE} has no version line under [runtime.lemonade]");
    }
    if pinned_version(&out)? != *version {
        bail!("{PIN_FILE} does not pin {version} after the rewrite");
    }
    Ok(out)
}

static WINDOWS_DIGEST: LazyLock<Regex> = LazyLock::new(|| {
    literal_pattern(r#"(const EMBEDDABLE_WINDOWS_SHA256: &str =\s*")[0-9a-f]{64}(")"#)
});

static LINUX_DIGEST: LazyLock<Regex> = LazyLock::new(|| {
    literal_pattern(r#"(const EMBEDDABLE_LINUX_SHA256: &str =\s*")[0-9a-f]{64}(")"#)
});

static LINUX_NEEDS: LazyLock<Regex> = LazyLock::new(|| {
    literal_pattern(
        r#"(?s)(const LINUX_LEMOND_NEEDS:.*?archive_sha256:\s*")[0-9a-f]{64}(".*?glibc:\s*")[^"]*(".*?openssl:\s*")[^"]*(")"#,
    )
});

/// `install.rs` with the two archive digests and the Linux host needs
/// replaced. A constant that is not found exactly once means the file changed
/// shape, which is an error rather than a partial bump.
fn rewrite_install_source(
    text: &str,
    linux_sha256: &str,
    windows_sha256: &str,
    needs: &LemondNeeds,
) -> Result<String> {
    let once =
        |text: &str, pattern: &Regex, what: &str, edit: &dyn Fn(&regex::Captures<'_>) -> String| {
            let count = pattern.find_iter(text).count();
            if count != 1 {
                bail!("{INSTALL_FILE} has {count} matches for {what}, not 1; update bump_pins.rs");
            }
            Ok(pattern
                .replace(text, |captures: &regex::Captures<'_>| edit(captures))
                .into_owned())
        };
    let text = once(text, &WINDOWS_DIGEST, "EMBEDDABLE_WINDOWS_SHA256", &|c| {
        format!("{}{windows_sha256}{}", &c[1], &c[2])
    })?;
    let text = once(&text, &LINUX_DIGEST, "EMBEDDABLE_LINUX_SHA256", &|c| {
        format!("{}{linux_sha256}{}", &c[1], &c[2])
    })?;
    once(&text, &LINUX_NEEDS, "LINUX_LEMOND_NEEDS", &|c| {
        format!(
            "{}{linux_sha256}{}{}{}{}{}",
            &c[1], &c[2], needs.glibc, &c[3], needs.openssl, &c[4]
        )
    })
}

fn report(outcome: &Outcome) {
    match outcome {
        Outcome::UpToDate { pinned, newest } => println!(
            "Lemonade {pinned} is pinned and {newest} is the newest stable release: nothing to bump"
        ),
        Outcome::Proposed(proposal) => println!(
            "Lemonade {} is newer than the pinned {}: pin and digests rewritten",
            proposal.version, proposal.previous
        ),
    }
}

/// Append the lines a workflow step reads with `steps.<id>.outputs`.
fn write_outputs(path: &Path, outcome: &Outcome) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    match outcome {
        Outcome::UpToDate { .. } => writeln!(file, "bump=false")?,
        Outcome::Proposed(proposal) => writeln!(
            file,
            "bump=true\nversion={}\nprevious={}",
            proposal.version, proposal.previous
        )?,
    }
    Ok(())
}

fn render_body(proposal: &Proposal) -> String {
    let Proposal {
        previous,
        version,
        linux_sha256,
        windows_sha256,
        needs,
    } = proposal;
    format!(
        "Pin Lemonade {version}, up from {previous}.\n\
         \n\
         Release notes: https://github.com/{LEMONADE_GITHUB_REPO}/releases/tag/v{version}\n\
         \n\
         Opened by the scheduled `bump-pins` job, which rewrote what a bump records:\n\
         \n\
         - `runtime-deps.toml`: the version\n\
         - `EMBEDDABLE_LINUX_SHA256` and `EMBEDDABLE_WINDOWS_SHA256` in \
         `engines/lemonade/src/install.rs`: `{linux_sha256}` and `{windows_sha256}`, as \
         downloaded and, where GitHub reports a digest for the asset, equal to it\n\
         - `LINUX_LEMOND_NEEDS` beside them: glibc {glibc}, OpenSSL {openssl}, from \
         `objdump -T lemond` on the Linux archive\n\
         \n\
         The job cannot check these, so a reviewer does before merging:\n\
         \n\
         - [ ] the release notes name nothing that breaks rocm-cli's use of Lemonade\n\
         - [ ] the `POST /api/v1/install` request and the `progress`, `complete` and `error` \
         events that `engines/lemonade/src/backend_install.rs` sends and follows are still \
         what this release speaks\n\
         - [ ] the checks below pass; a failing `linux_lemond_needs` test or host-library \
         test means this release needs more of the host than a supported Linux has\n\
         \n\
         The job opened this pull request with the workflow's token, so its checks do not \
         start by themselves: close and reopen the pull request to run them.\n",
        glibc = needs.glibc,
        openssl = needs.openssl,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const PIN_TOML: &str = "\
# Pinned versions.

[runtime.other]
version = \"1.0.0\"

[runtime.lemonade]
# Lemonade embeddable release.
version = \"2026.47.1\"
";

    const OLD_LINUX: &str = "ce6e044b8fa81040a9b0a7fdd8b41054629bdba905cb8a864fe04b0c9aa289a1";
    const OLD_WINDOWS: &str = "1bfa0673cc5e3a4c7ae69c0294331318eac2f200c2f525a478949000fc3070c7";

    fn install_source() -> String {
        format!(
            "const EMBEDDABLE_WINDOWS_SHA256: &str =\n    \"{OLD_WINDOWS}\";\n\
             const EMBEDDABLE_LINUX_SHA256: &str =\n    \"{OLD_LINUX}\";\n\
             pub(crate) const LINUX_LEMOND_NEEDS: LemondHostNeeds =\n    LemondHostNeeds {{\n        \
             archive_sha256: \"{OLD_LINUX}\",\n        glibc: \"2.38\",\n        openssl: \"3.0.0\",\n    }};\n"
        )
    }

    fn release(tag: &str, draft: bool, prerelease: bool, with_assets: bool) -> Release {
        let version = tag.trim_start_matches('v');
        let assets = if with_assets {
            [LINUX, WINDOWS]
                .iter()
                .map(|p| Asset {
                    name: lemonade_archive_name(version, p.os_arch, p.extension),
                    digest: None,
                })
                .collect()
        } else {
            Vec::new()
        };
        Release {
            tag_name: tag.to_owned(),
            draft,
            prerelease,
            assets,
        }
    }

    fn v(version: &str) -> Version {
        Version::parse(version).expect("a test version")
    }

    #[test]
    fn the_newest_stable_release_is_the_highest_version_with_both_archives() {
        let releases = [
            // Published first, but not stable or not complete.
            release("v2026.52.0", false, true, true),
            release("v2026.53.0", true, false, true),
            release("v2026.54.0", false, false, false),
            release("candidate-v2026.55.0", false, false, true),
            // Stable ones: the highest wins whatever the list order.
            release("v2026.50.10", false, false, true),
            release("v2026.51.5", false, false, true),
            release("v2026.49.2", false, false, true),
        ];
        let newest = newest_stable(&releases).expect("a stable release");
        assert_eq!(newest.version, v("2026.51.5"));
    }

    #[test]
    fn no_stable_release_is_none() {
        assert_eq!(
            newest_stable(&[release("v2026.52.0", false, true, true)]),
            None
        );
    }

    #[test]
    fn the_pin_file_rewrite_touches_only_the_lemonade_version() {
        let out = rewrite_pin_file(PIN_TOML, &v("2026.51.5")).expect("rewritten");
        assert_eq!(out, PIN_TOML.replace("2026.47.1", "2026.51.5"));
        assert!(
            out.contains("[runtime.other]\nversion = \"1.0.0\""),
            "{out}"
        );
    }

    #[test]
    fn a_pin_file_without_the_lemonade_version_is_refused() {
        assert!(rewrite_pin_file("[runtime.other]\nversion = \"1.0.0\"\n", &v("1.2.3")).is_err());
    }

    #[test]
    fn the_install_rewrite_records_digests_and_needs_and_nothing_else() {
        let needs = LemondNeeds {
            glibc: "2.39".to_owned(),
            openssl: "3.0.13".to_owned(),
        };
        let new_linux = "a".repeat(64);
        let new_windows = "b".repeat(64);
        let out = rewrite_install_source(&install_source(), &new_linux, &new_windows, &needs)
            .expect("rewritten");
        let expected = install_source()
            .replace(OLD_WINDOWS, &new_windows)
            .replace(OLD_LINUX, &new_linux)
            .replace("glibc: \"2.38\"", "glibc: \"2.39\"")
            .replace("openssl: \"3.0.0\"", "openssl: \"3.0.13\"");
        assert_eq!(out, expected);
    }

    #[test]
    fn an_install_source_that_changed_shape_is_refused() {
        let needs = LemondNeeds {
            glibc: "2.39".to_owned(),
            openssl: "3.0.13".to_owned(),
        };
        let renamed = install_source().replace("EMBEDDABLE_LINUX_SHA256", "LINUX_DIGEST");
        assert!(rewrite_install_source(&renamed, OLD_LINUX, OLD_WINDOWS, &needs).is_err());
        let doubled = format!("{}{}", install_source(), install_source());
        assert!(rewrite_install_source(&doubled, OLD_LINUX, OLD_WINDOWS, &needs).is_err());
    }

    /// Neither side can read the other (the Rust source here, the pins and
    /// constants there), so this holds the patterns to the real files.
    #[test]
    fn the_rewrites_match_the_repository_files() {
        let root = paths::workspace_root().expect("the workspace root");
        let pin = read(&root.join(PIN_FILE)).expect("the pin file");
        let version = pinned_version(&pin).expect("a pinned version");
        let next = Version::new(version.major, version.minor + 1, 0);
        assert!(rewrite_pin_file(&pin, &next).is_ok());
        let needs = LemondNeeds {
            glibc: "2.39".to_owned(),
            openssl: "3.0.13".to_owned(),
        };
        let install = read(&root.join(INSTALL_FILE)).expect("install.rs");
        assert!(rewrite_install_source(&install, OLD_LINUX, OLD_WINDOWS, &needs).is_ok());
    }

    #[test]
    fn needs_are_the_newest_versions_compared_numerically() {
        let listing = "\
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.4   memcpy
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.38  __isoc23_strtol
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.17  clock_gettime
0000000000000000      DF *UND*  0000000000000000  GLIBC_PRIVATE  __libc_thread
0000000000000000      DF *UND*  0000000000000000  GLIBCXX_3.4.32  _ZSt4cout
0000000000000000      DF *UND*  0000000000000000  OPENSSL_3.0.0  EVP_MD_fetch
0000000000000000      DF *UND*  0000000000000000  OPENSSL_3.0.13  SSL_new
";
        assert_eq!(
            parse_needs(listing).expect("needs"),
            LemondNeeds {
                glibc: "2.38".to_owned(),
                openssl: "3.0.13".to_owned(),
            }
        );
    }

    #[test]
    fn a_listing_without_a_family_is_refused() {
        assert!(parse_needs("GLIBC_2.38 memcpy").is_err());
    }

    /// A gzipped tar holding a `lemond` at the depth the real archives place it.
    fn archive_with_lemond() -> Vec<u8> {
        let mut builder = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_size(4);
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, "lemonade/bin/lemond", &b"ELF!"[..])
            .expect("append");
        let tarball = builder.into_inner().expect("tar");
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(&tarball).expect("gzip");
        encoder.finish().expect("gzip")
    }

    struct Fixture {
        root: tempfile::TempDir,
        work: tempfile::TempDir,
    }

    fn fixture() -> Fixture {
        let root = tempfile::tempdir().expect("a temp dir");
        fs::write(root.path().join(PIN_FILE), PIN_TOML).expect("pin file");
        let install = root.path().join(INSTALL_FILE);
        fs::create_dir_all(install.parent().expect("a parent")).expect("dirs");
        fs::write(install, install_source()).expect("install.rs");
        Fixture {
            root,
            work: tempfile::tempdir().expect("a temp dir"),
        }
    }

    fn releases_json(digest: Option<&str>) -> String {
        let asset = |p: Platform| {
            let name = lemonade_archive_name("2026.51.5", p.os_arch, p.extension);
            serde_json::json!({ "name": name, "digest": digest })
        };
        serde_json::json!([{
            "tag_name": "v2026.51.5",
            "draft": false,
            "prerelease": false,
            "assets": [asset(LINUX), asset(WINDOWS)],
        }])
        .to_string()
    }

    /// Downloads that write a real archive for Linux and bytes for Windows,
    /// recording each URL requested.
    fn fake_download(urls: &RefCell<Vec<String>>) -> impl Fn(&str, &Path) -> Result<String> + '_ {
        move |url, destination| {
            urls.borrow_mut().push(url.to_owned());
            let bytes = if url.contains("ubuntu-x64") {
                archive_with_lemond()
            } else {
                b"windows archive".to_vec()
            };
            fs::write(destination, &bytes)?;
            Ok(rocm_core::crypto::sha256_hex(&bytes))
        }
    }

    fn fake_objdump(_: &Path) -> Result<String> {
        Ok("GLIBC_2.38 a\nOPENSSL_3.0.0 b\n".to_owned())
    }

    #[test]
    fn a_newer_release_is_proposed_with_its_digests_and_needs() {
        let fx = fixture();
        let urls = RefCell::new(Vec::new());
        let download = fake_download(&urls);
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let outcome =
            propose(fx.root.path(), &releases_json(None), fx.work.path(), &io).expect("a proposal");
        let Outcome::Proposed(proposal) = outcome else {
            panic!("expected a proposal");
        };
        assert_eq!(proposal.previous, v("2026.47.1"));
        assert_eq!(proposal.version, v("2026.51.5"));
        assert_eq!(
            proposal.linux_sha256,
            rocm_core::crypto::sha256_hex(archive_with_lemond())
        );
        assert_eq!(proposal.needs.glibc, "2.38");
        // The names the downloader composes, under the release's own tag.
        assert_eq!(
            *urls.borrow(),
            [
                "https://github.com/lemonade-sdk/lemonade/releases/download/v2026.51.5/lemonade-embeddable-2026.51.5-ubuntu-x64.tar.gz",
                "https://github.com/lemonade-sdk/lemonade/releases/download/v2026.51.5/lemonade-embeddable-2026.51.5-windows-x64.zip",
            ]
        );
        let pin = read(&fx.root.path().join(PIN_FILE)).expect("pin file");
        assert!(pin.contains("version = \"2026.51.5\""));
        let install = read(&fx.root.path().join(INSTALL_FILE)).expect("install.rs");
        assert!(install.contains(&proposal.linux_sha256));
        assert!(!install.contains(OLD_LINUX));
        assert!(render_body(&proposal).contains("up from 2026.47.1"));
    }

    #[test]
    fn a_current_pin_changes_nothing_and_downloads_nothing() {
        let fx = fixture();
        let urls = RefCell::new(Vec::new());
        let download = fake_download(&urls);
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let json = releases_json(None).replace("2026.51.5", "2026.47.1");
        let outcome = propose(fx.root.path(), &json, fx.work.path(), &io).expect("an outcome");
        assert_eq!(
            outcome,
            Outcome::UpToDate {
                pinned: v("2026.47.1"),
                newest: v("2026.47.1"),
            }
        );
        assert!(urls.borrow().is_empty());
        assert_eq!(
            read(&fx.root.path().join(PIN_FILE)).expect("pin file"),
            PIN_TOML
        );
        assert_eq!(
            read(&fx.root.path().join(INSTALL_FILE)).expect("install.rs"),
            install_source()
        );
    }

    #[test]
    fn a_digest_github_disagrees_with_stops_the_bump() {
        let fx = fixture();
        let urls = RefCell::new(Vec::new());
        let download = fake_download(&urls);
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let wrong = format!("sha256:{}", "0".repeat(64));
        let result = propose(
            fx.root.path(),
            &releases_json(Some(&wrong)),
            fx.work.path(),
            &io,
        );
        assert!(result.is_err());
        assert_eq!(
            read(&fx.root.path().join(PIN_FILE)).expect("pin file"),
            PIN_TOML
        );
    }

    #[test]
    fn an_unreachable_pinned_archive_is_reported_by_url() {
        let fx = fixture();
        let download = |url: &str, _: &Path| -> Result<String> {
            if url.contains("windows-x64") {
                bail!("HTTP 404")
            }
            Ok("0".repeat(64))
        };
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let error = check_pinned(fx.root.path(), fx.work.path(), &io)
            .expect_err("the Windows archive does not resolve");
        let text = format!("{error:#}");
        assert!(
            text.contains("lemonade-embeddable-2026.47.1-windows-x64.zip"),
            "{text}"
        );
        assert!(!text.contains("ubuntu-x64"), "{text}");
    }

    #[test]
    fn a_pin_whose_archives_resolve_passes() {
        let fx = fixture();
        let download = |_: &str, _: &Path| -> Result<String> { Ok("0".repeat(64)) };
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        check_pinned(fx.root.path(), fx.work.path(), &io).expect("both resolve");
    }

    #[test]
    fn the_outputs_say_whether_to_open_a_pull_request() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("output");
        write_outputs(
            &path,
            &Outcome::UpToDate {
                pinned: v("1.0.0"),
                newest: v("1.0.0"),
            },
        )
        .expect("outputs");
        assert_eq!(read(&path).expect("outputs"), "bump=false\n");
    }
}
