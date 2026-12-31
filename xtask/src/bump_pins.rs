// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask bump-pins`: keep the pinned Lemonade release current.
//!
//! `check` downloads the archives of the release `runtimes/mise.lock` locks and
//! fails when either does not resolve or no longer hashes to the digest
//! recorded there, so a taken-down or re-uploaded asset reaches the team
//! instead of surfacing as a failed install on a user's host.
//!
//! `propose` reads the upstream release list, and when a stable release newer
//! than the pin has both embeddable archives it records what a bump records
//! (see the pinned-versions section of `docs/engine-plugins.md`): the version
//! in `runtimes/mise.toml`; the version, URLs and digests of both archives in
//! `runtimes/mise.lock`; and in `install.rs` the glibc and OpenSSL versions the
//! Linux `lemond` links against, read with `objdump -T`. It rewrites those
//! files in place and describes the change for a pull request. The weekly
//! runtime-deps-update workflow leaves Lemonade alone, so this is the only
//! command that moves its pin.
//!
//! The archive names and URLs come from `rocm_deps`; the host tokens in
//! [`LINUX`] and [`WINDOWS`] are the engine's own, held equal by
//! `the_rewrites_match_the_repository_files`. Any failed download counts as
//! unreachable, whatever the status.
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

use crate::deps::mise_lock::{self, LockedTool, MISE_CONFIG, MISE_LOCK, MiseConfig};
use crate::paths;

/// The source recording what the Linux `lemond` needs from the host.
pub(crate) const INSTALL_FILE: &str = "engines/lemonade/src/install.rs";

/// How long one archive download may take.
const FETCH_TIMEOUT: Duration = Duration::from_mins(10);

/// The most one archive download may transfer. The embeddable archives are tens
/// of megabytes; the cap only keeps an asset that was replaced with something
/// huge from filling the runner's disk.
const MAX_ARCHIVE_BYTES: u64 = 1024 * 1024 * 1024;

/// How many releases one request reads; GitHub lists them newest published
/// first and only this first page is read.
const RELEASES_PER_PAGE: u32 = 100;

/// An embeddable archive flavour: the host token and extension in its name,
/// and the platform `runtimes/mise.lock` locks it for.
#[derive(Clone, Copy)]
struct Platform {
    os_arch: &'static str,
    extension: &'static str,
    locked_as: &'static str,
}

/// The Linux archive, the one whose `lemond` the host-library check reads.
const LINUX: Platform = Platform {
    os_arch: "ubuntu-x64",
    extension: "tar.gz",
    locked_as: "linux-x64",
};

const WINDOWS: Platform = Platform {
    os_arch: "windows-x64",
    extension: "zip",
    locked_as: "windows-x64",
};

#[derive(clap::Args)]
pub(crate) struct Args {
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Download the archives of the pinned release and fail when one does not
    /// resolve or no longer hashes to its locked digest.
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

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
struct Asset {
    name: String,
    /// The asset's GitHub API URL, which `mise.lock` records as `url_api`.
    #[serde(rename = "url")]
    api_url: String,
    /// `sha256:<hex>`, when GitHub reports one for the asset.
    digest: Option<String>,
}

/// The release a bump would pin, with its two embeddable archives.
#[derive(Debug, PartialEq, Eq)]
struct Newest {
    version: Version,
    linux: Asset,
    windows: Asset,
}

/// What `mise.lock` records for one archive of the release a bump pins.
struct NewArchive<'a> {
    platform: Platform,
    sha256: &'a str,
    api_url: &'a str,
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

const fn download_request<'a>(url: &'a str, destination: &'a Path) -> DownloadRequest<'a> {
    let mut request = DownloadRequest::new(url, destination, FETCH_TIMEOUT);
    request.max_bytes = Some(MAX_ARCHIVE_BYTES);
    request
}

/// Download a release archive, capped, and return its SHA-256 in lowercase hex.
pub(crate) fn download(url: &str, destination: &Path) -> Result<String> {
    let outcome = download_file_streaming(&download_request(url, destination))?;
    Ok(outcome.sha256)
}

fn objdump(binary: &Path) -> Result<String> {
    // The listing needs no credential, and the binary is upstream's.
    let output = Command::new("objdump")
        .env_remove("GH_TOKEN")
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

/// Lemonade as `runtimes/mise.toml` and `runtimes/mise.lock` name it.
fn lemonade_tool() -> String {
    format!("github:{LEMONADE_GITHUB_REPO}")
}

/// The version `runtimes/mise.toml` pins for Lemonade.
fn pinned_version(config_text: &str) -> Result<Version> {
    let config =
        MiseConfig::parse(config_text).with_context(|| format!("invalid {MISE_CONFIG}"))?;
    let tool = lemonade_tool();
    let version = config
        .versions
        .get(&tool)
        .with_context(|| format!("{MISE_CONFIG} pins no version for {tool}"))?;
    Version::parse(version).with_context(|| format!("the pinned {version:?} is not a version"))
}

/// Lemonade's entry in `runtimes/mise.lock`.
fn locked_lemonade(lock_text: &str) -> Result<LockedTool> {
    let tool = lemonade_tool();
    mise_lock::parse_lock(lock_text)
        .with_context(|| format!("invalid {MISE_LOCK}"))?
        .remove(&tool)
        .with_context(|| format!("{MISE_LOCK} does not lock {tool}"))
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
            let archive = |platform: Platform| {
                let name = lemonade_archive_name(
                    &version.to_string(),
                    platform.os_arch,
                    platform.extension,
                );
                release
                    .assets
                    .iter()
                    .find(|asset| asset.name == name)
                    .cloned()
            };
            Some(Newest {
                linux: archive(LINUX)?,
                windows: archive(WINDOWS)?,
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
    let locked = locked_lemonade(&read(&root.join(MISE_LOCK))?)?;
    let pinned = Version::parse(&locked.version)
        .with_context(|| format!("the locked {:?} is not a version", locked.version))?;
    let mut problems = Vec::new();
    for platform in [LINUX, WINDOWS] {
        let recorded = &locked
            .platforms
            .get(platform.locked_as)
            .with_context(|| {
                format!(
                    "{MISE_LOCK} does not lock Lemonade for {}",
                    platform.locked_as
                )
            })?
            .sha256;
        match fetch(io, &pinned, platform, work) {
            Err(error) => problems.push(format!("{error:#}")),
            Ok((_, sha256)) if sha256 != *recorded => problems.push(format!(
                "{} hashes to {sha256}, but {MISE_LOCK} records {recorded} for {}",
                archive_url(&pinned, platform).1,
                platform.locked_as
            )),
            Ok(_) => {}
        }
    }
    if !problems.is_empty() {
        for problem in &problems {
            println!(
                "::error title=Pinned Lemonade does not resolve::{}",
                problem.replace('\n', " ")
            );
        }
        bail!(
            "the pinned Lemonade {pinned} does not resolve as recorded:\n{}",
            problems.join("\n")
        );
    }
    println!("the pinned Lemonade {pinned} resolves for both archives, at the recorded digests");
    Ok(())
}

fn propose(root: &Path, releases_json: &str, work: &Path, io: &Io<'_>) -> Result<Outcome> {
    let config_path = root.join(MISE_CONFIG);
    let lock_path = root.join(MISE_LOCK);
    let install_path = root.join(INSTALL_FILE);
    let config_text = read(&config_path)?;
    let pinned = pinned_version(&config_text)?;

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
        (LINUX, &linux_sha256, &newest.linux.digest),
        (WINDOWS, &windows_sha256, &newest.windows.digest),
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

    let new_config = rewrite_config(&config_text, &newest.version)?;
    let new_lock = rewrite_lock(
        &read(&lock_path)?,
        &newest.version,
        &[
            NewArchive {
                platform: LINUX,
                sha256: &linux_sha256,
                api_url: &newest.linux.api_url,
            },
            NewArchive {
                platform: WINDOWS,
                sha256: &windows_sha256,
                api_url: &newest.windows.api_url,
            },
        ],
    )?;
    refuse_a_lock_deps_check_would(&new_config, &new_lock)?;
    let new_install = rewrite_install_source(&read(&install_path)?, &linux_sha256, &needs)?;
    for (path, text) in [
        (&config_path, new_config),
        (&lock_path, new_lock),
        (&install_path, new_install),
    ] {
        fs::write(path, text).with_context(|| format!("failed to write {}", path.display()))?;
    }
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
    reason = "a literal pattern; `needs_are_the_newest_versions_compared_numerically` and `the_rewrites_match_the_repository_files` compile every one on each test run"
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

static CONFIG_VERSION: LazyLock<Regex> = LazyLock::new(|| {
    literal_pattern(&format!(
        r#"(?m)^("{}" = \{{ version = ")[^"]*(")"#,
        regex::escape(&lemonade_tool())
    ))
});

/// `text` with the one match of `pattern` replaced by what `edit` returns. No
/// match, or a second one, means the file changed shape, which is an error
/// rather than a partial bump.
fn replace_once(
    text: &str,
    pattern: &Regex,
    file: &str,
    what: &str,
    edit: impl Fn(&regex::Captures<'_>) -> String,
) -> Result<String> {
    let count = pattern.find_iter(text).count();
    if count != 1 {
        bail!("{file} has {count} matches for {what}, not 1; update bump_pins.rs");
    }
    Ok(pattern
        .replace(text, |captures: &regex::Captures<'_>| edit(captures))
        .into_owned())
}

/// `runtimes/mise.toml` with Lemonade's version replaced, and everything else,
/// comments included, kept as it was.
fn rewrite_config(text: &str, version: &Version) -> Result<String> {
    replace_once(
        text,
        &CONFIG_VERSION,
        MISE_CONFIG,
        "the Lemonade version",
        |c| format!("{}{version}{}", &c[1], &c[2]),
    )
}

/// `runtimes/mise.lock` with what it records for Lemonade replaced: the
/// version of each entry, and the URLs and digest of each archive. Every other
/// line stays as mise wrote it, `checksum_source` included: the digest now comes
/// from a download, but the mark only stops mise from reusing a cached file on
/// the digest's word.
fn rewrite_lock(text: &str, version: &Version, archives: &[NewArchive<'_>]) -> Result<String> {
    enum Table<'a> {
        Entry,
        Archive(&'a NewArchive<'a>),
        Other,
    }
    let tool = lemonade_tool();
    let mut table = Table::Other;
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        if line.starts_with('[') {
            table = if line == format!("[[tools.\"{tool}\"]]") {
                Table::Entry
            } else if let Some(archive) = archives.iter().find(|archive| {
                line == format!(
                    "[tools.\"{tool}\".\"platforms.{}\"]",
                    archive.platform.locked_as
                )
            }) {
                Table::Archive(archive)
            } else {
                Table::Other
            };
        }
        let key = line.split_once(" = ").map(|(key, _)| key);
        let value = match (&table, key) {
            (Table::Entry, Some("version")) => Some(format!("\"{version}\"")),
            (Table::Entry, Some("specifiers")) => Some(format!("[\"{version}\"]")),
            (Table::Archive(archive), Some("checksum")) => {
                Some(format!("\"sha256:{}\"", archive.sha256))
            }
            (Table::Archive(archive), Some("url")) => {
                Some(format!("\"{}\"", archive_url(version, archive.platform).0))
            }
            (Table::Archive(archive), Some("url_api")) => Some(format!("\"{}\"", archive.api_url)),
            _ => None,
        };
        match (key, value) {
            (Some(key), Some(value)) => writeln!(out, "{key} = {value}")?,
            _ => writeln!(out, "{line}")?,
        }
    }
    let locked = locked_lemonade(&out)?;
    let all_moved = locked.version == version.to_string()
        && archives.iter().all(|archive| {
            locked
                .platforms
                .get(archive.platform.locked_as)
                .is_some_and(|asset| asset.sha256 == archive.sha256)
        });
    if !all_moved {
        bail!(
            "{MISE_LOCK} does not lock Lemonade {version} after the rewrite; update bump_pins.rs"
        );
    }
    Ok(out)
}

/// Refuse to write a config and lock that `cargo xtask deps check` would
/// report on the pull request.
fn refuse_a_lock_deps_check_would(config_text: &str, lock_text: &str) -> Result<()> {
    let mut problems = mise_lock::problems(
        &MiseConfig::parse(config_text)?,
        &mise_lock::parse_lock(lock_text)?,
    );
    problems.extend(mise_lock::generator_problems(lock_text));
    if !problems.is_empty() {
        bail!(
            "the bump would not pass deps check: {}",
            problems.join("; ")
        );
    }
    Ok(())
}

static LINUX_NEEDS: LazyLock<Regex> = LazyLock::new(|| {
    literal_pattern(
        r#"(?s)(const LINUX_LEMOND_NEEDS:.*?archive_sha256:\s*")[0-9a-f]{64}(".*?glibc:\s*")[^"]*(".*?openssl:\s*")[^"]*(")"#,
    )
});

/// `install.rs` with the Linux host needs, and the digest of the archive they
/// were read from, replaced.
fn rewrite_install_source(text: &str, linux_sha256: &str, needs: &LemondNeeds) -> Result<String> {
    replace_once(
        text,
        &LINUX_NEEDS,
        INSTALL_FILE,
        "LINUX_LEMOND_NEEDS",
        |c| {
            format!(
                "{}{linux_sha256}{}{}{}{}{}",
                &c[1], &c[2], needs.glibc, &c[3], needs.openssl, &c[4]
            )
        },
    )
}

fn report(outcome: &Outcome) {
    match outcome {
        Outcome::UpToDate { pinned, newest } => println!(
            "Lemonade {pinned} is pinned and {newest} is the newest stable release: nothing to bump"
        ),
        Outcome::Proposed(proposal) => println!(
            "Lemonade {} is newer than the pinned {}: pin, lock and host needs rewritten",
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
         The workflow opened this pull request with its own token, so its checks do not start \
         by themselves: close and reopen the pull request to run them.\n\
         \n\
         Release notes: https://github.com/{LEMONADE_GITHUB_REPO}/releases/tag/v{version}\n\
         \n\
         It rewrote what a bump records:\n\
         \n\
         - `{MISE_CONFIG}`: the version\n\
         - `{MISE_LOCK}`: the version, the URLs, and the SHA-256 of the Linux \
         (`{linux_sha256}`) and Windows (`{windows_sha256}`) archives, as \
         downloaded and, where GitHub reports a digest for the asset, equal to it\n\
         - `LINUX_LEMOND_NEEDS` in `{INSTALL_FILE}`: glibc {glibc}, OpenSSL {openssl}, from \
         `objdump -T lemond` on the Linux archive\n\
         \n\
         It cannot check these, so a reviewer does before merging:\n\
         \n\
         - [ ] the release notes name nothing that breaks rocm-cli's use of Lemonade\n\
         - [ ] the `POST /api/v1/install` request and the `progress`, `complete` and `error` \
         events that `engines/lemonade/src/backend_install.rs` sends and follows are still \
         what this release speaks\n\
         - [ ] `the_pinned_lemond_runs_on_ubuntu_24_04` passes: when it fails, this release \
         needs more of the host than a supported Linux has\n\
         - [ ] where glibc or OpenSSL above differ from the old needs, the host floor stated \
         in `README.md`, `docs/wsl.md`, `docs/manual-testing.md` and \
         `.github/scripts/host-baseline.sh` says the same\n\
         - [ ] what `git grep {previous}` finds still holds for this release, in particular the \
         e2e expectations in `tests/e2e-cucumber/expectations.toml` that depend on what the \
         release bundles\n",
        glibc = needs.glibc,
        openssl = needs.openssl,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const CONFIG: &str = r#"
# Pins.
[settings]
lockfile = true
lockfile_platforms = ["linux-x64", "windows-x64"]

[tools]
# Lemonade embeddable release.
"github:lemonade-sdk/lemonade" = { version = "2026.47.1", platforms = { linux-x64 = { asset_pattern = "lemonade-embeddable-*-ubuntu-x64.tar.gz" } } }
"aqua:astral-sh/uv" = "0.13.6"
"#;

    const OLD_LINUX: &str = "ce6e044b8fa81040a9b0a7fdd8b41054629bdba905cb8a864fe04b0c9aa289a1";
    const OLD_WINDOWS: &str = "1bfa0673cc5e3a4c7ae69c0294331318eac2f200c2f525a478949000fc3070c7";

    /// The install source, with the needs of the release `CONFIG` pins.
    fn install_source() -> String {
        format!(
            "pub(crate) const LINUX_LEMOND_NEEDS: LemondHostNeeds =\n    LemondHostNeeds {{\n        \
             archive_sha256: \"{OLD_LINUX}\",\n        glibc: \"2.38\",\n        openssl: \"3.0.0\",\n    }};\n"
        )
    }

    fn api_url(id: &str) -> String {
        format!("https://api.github.com/repos/lemonade-sdk/lemonade/releases/assets/{id}")
    }

    /// `mise.lock` as mise writes it: uv, then Lemonade once per platform.
    fn lock_source(version: &str, linux: (&str, &str), windows: (&str, &str)) -> String {
        let uv = |platform: &str, file: &str| {
            format!(
                "[tools.\"aqua:astral-sh/uv\".\"platforms.{platform}\"]\n\
                 checksum = \"sha256:{}\"\n\
                 url = \"https://github.com/astral-sh/uv/releases/download/0.13.6/{file}\"\n\
                 url_api = \"https://api.github.com/repos/astral-sh/uv/releases/assets/1\"\n\
                 provenance = \"github-attestations\"\n\n",
                "c".repeat(64)
            )
        };
        let lemonade = |platform: Platform, (sha256, id): (&str, &str)| {
            let name = lemonade_archive_name(version, platform.os_arch, platform.extension);
            format!(
                "[[tools.\"github:lemonade-sdk/lemonade\"]]\n\
                 version = \"{version}\"\n\
                 backend = \"github:lemonade-sdk/lemonade\"\n\
                 specifiers = [\"{version}\"]\n\n\
                 [tools.\"github:lemonade-sdk/lemonade\".options]\n\
                 asset_pattern = \"lemonade-embeddable-*-{}.{}\"\n\n\
                 [tools.\"github:lemonade-sdk/lemonade\".\"platforms.{}\"]\n\
                 checksum = \"sha256:{sha256}\"\n\
                 checksum_source = \"mise-versions\"\n\
                 url = \"{}\"\n\
                 url_api = \"{}\"\n",
                platform.os_arch,
                platform.extension,
                platform.locked_as,
                lemonade_download_url(version, &name),
                api_url(id),
            )
        };
        format!(
            "# @generated\n\nlockfile_version = 3\n\n\
             [[tools.\"aqua:astral-sh/uv\"]]\nversion = \"0.13.6\"\nbackend = \"aqua:astral-sh/uv\"\n\
             specifiers = [\"0.13.6\"]\n\n{}{}{}\n{}",
            uv("linux-x64", "uv-x86_64-unknown-linux-gnu.tar.gz"),
            uv("windows-x64", "uv-x86_64-pc-windows-msvc.zip"),
            lemonade(LINUX, linux),
            lemonade(WINDOWS, windows),
        )
    }

    /// The lock of the release `CONFIG` pins.
    fn old_lock() -> String {
        lock_source("2026.47.1", (OLD_LINUX, "11"), (OLD_WINDOWS, "12"))
    }

    fn release(tag: &str, draft: bool, prerelease: bool, with_assets: bool) -> Release {
        let version = tag.trim_start_matches('v');
        let assets = if with_assets {
            [LINUX, WINDOWS]
                .iter()
                .map(|p| Asset {
                    name: lemonade_archive_name(version, p.os_arch, p.extension),
                    api_url: api_url("1"),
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

    /// `rocm-core` refuses a transfer over `max_bytes` (its own tests cover
    /// that); this pins that the archive downloads here set it.
    #[test]
    fn an_archive_download_is_capped() {
        let request = download_request("https://example.invalid/a.tar.gz", Path::new("a.tar.gz"));
        assert_eq!(request.max_bytes, Some(MAX_ARCHIVE_BYTES));
    }

    #[test]
    fn no_stable_release_is_none() {
        assert_eq!(
            newest_stable(&[release("v2026.52.0", false, true, true)]),
            None
        );
    }

    #[test]
    fn the_config_rewrite_touches_only_the_lemonade_version() {
        let out = rewrite_config(CONFIG, &v("2026.51.5")).expect("rewritten");
        assert_eq!(out, CONFIG.replace("2026.47.1", "2026.51.5"));
    }

    #[test]
    fn a_config_that_changed_shape_is_refused() {
        let gone = CONFIG.replace("github:lemonade-sdk/lemonade", "github:o/other");
        assert!(rewrite_config(&gone, &v("1.2.3")).is_err());
        assert!(rewrite_config(&format!("{CONFIG}{CONFIG}"), &v("1.2.3")).is_err());
    }

    fn new_archives<'a>(
        linux: (&'a str, &'a str),
        windows: (&'a str, &'a str),
    ) -> [NewArchive<'a>; 2] {
        [(LINUX, linux), (WINDOWS, windows)].map(|(platform, (sha256, api_url))| NewArchive {
            platform,
            sha256,
            api_url,
        })
    }

    /// The rewritten lock is the one mise would have written for the new
    /// release: every Lemonade value moves, on its own platform, and uv's
    /// entry keeps its version, digests and URLs.
    #[test]
    fn the_lock_rewrite_moves_every_lemonade_value_and_nothing_else() {
        let (linux, windows) = ("a".repeat(64), "b".repeat(64));
        let (linux_api, windows_api) = (api_url("21"), api_url("22"));
        let out = rewrite_lock(
            &old_lock(),
            &v("2026.51.5"),
            &new_archives((&linux, &linux_api), (&windows, &windows_api)),
        )
        .expect("rewritten");
        assert_eq!(
            out,
            lock_source("2026.51.5", (&linux, "21"), (&windows, "22"))
        );
    }

    /// A lock whose Lemonade tables this does not recognise is refused, never
    /// written with an old digest under the new version.
    #[test]
    fn a_lock_that_changed_shape_is_refused() {
        let (linux, windows) = ("a".repeat(64), "b".repeat(64));
        let api = api_url("21");
        let archives = new_archives((&linux, &api), (&windows, &api));
        for (from, to) in [
            // The digest is spelled so that no line is rewritten.
            ("checksum = ", "checksum= "),
            (
                "platforms.linux-x64\"]\nchecksum = \"sha256:ce",
                "platforms.linux-x64\" ]\nchecksum = \"sha256:ce",
            ),
        ] {
            let changed = old_lock().replace(from, to);
            assert_ne!(changed, old_lock(), "{from}");
            assert!(
                rewrite_lock(&changed, &v("2026.51.5"), &archives).is_err(),
                "{from}"
            );
        }
    }

    #[test]
    fn the_install_rewrite_records_the_needs_and_their_archive_and_nothing_else() {
        let needs = LemondNeeds {
            glibc: "2.39".to_owned(),
            openssl: "3.0.13".to_owned(),
        };
        let new_linux = "a".repeat(64);
        let out = rewrite_install_source(&install_source(), &new_linux, &needs).expect("rewritten");
        let expected = install_source()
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
        let renamed = install_source().replace("LINUX_LEMOND_NEEDS", "NEEDS");
        assert!(rewrite_install_source(&renamed, OLD_LINUX, &needs).is_err());
        let doubled = format!("{}{}", install_source(), install_source());
        assert!(rewrite_install_source(&doubled, OLD_LINUX, &needs).is_err());
    }

    /// Neither side can read the other (the Rust source here, the pins and
    /// constants there), so this holds the patterns to the real files.
    #[test]
    fn the_rewrites_match_the_repository_files() {
        let root = paths::workspace_root().expect("the workspace root");
        let config = read(&root.join(MISE_CONFIG)).expect("mise.toml");
        let version = pinned_version(&config).expect("a pinned version");
        let next = Version::new(version.major, version.minor + 1, 0);
        let config = rewrite_config(&config, &next).expect("mise.toml has the shape");
        let (linux, windows) = ("a".repeat(64), "b".repeat(64));
        let (linux_api, windows_api) = (api_url("21"), api_url("22"));
        let lock = rewrite_lock(
            &read(&root.join(MISE_LOCK)).expect("mise.lock"),
            &next,
            &new_archives((&linux, &linux_api), (&windows, &windows_api)),
        )
        .expect("mise.lock has the shape");
        refuse_a_lock_deps_check_would(&config, &lock).expect("the bump passes deps check");
        let needs = LemondNeeds {
            glibc: "2.39".to_owned(),
            openssl: "3.0.13".to_owned(),
        };
        let install = read(&root.join(INSTALL_FILE)).expect("install.rs");
        assert!(rewrite_install_source(&install, OLD_LINUX, &needs).is_ok());
        // The tokens `LINUX` and `WINDOWS` restate the engine's.
        for platform in [LINUX, WINDOWS] {
            let pair = format!("(\"{}\", \"{}\")", platform.os_arch, platform.extension);
            assert!(
                install.contains(&pair),
                "{INSTALL_FILE} does not name {pair}"
            );
        }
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
        assert!(parse_needs("OPENSSL_3.0.0 EVP_MD_fetch").is_err());
    }

    /// A gzipped tar holding a `lemond` below a directory: the extraction finds
    /// it by file name, wherever the archive roots it.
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
        fs::create_dir_all(root.path().join("runtimes")).expect("dirs");
        fs::write(root.path().join(MISE_CONFIG), CONFIG).expect("mise.toml");
        fs::write(root.path().join(MISE_LOCK), old_lock()).expect("mise.lock");
        let install = root.path().join(INSTALL_FILE);
        fs::create_dir_all(install.parent().expect("a parent")).expect("dirs");
        fs::write(install, install_source()).expect("install.rs");
        Fixture {
            root,
            work: tempfile::tempdir().expect("a temp dir"),
        }
    }

    /// Every file a bump rewrites still holds what the fixture put there.
    fn assert_unchanged(fx: &Fixture) {
        for (file, want) in [
            (MISE_CONFIG, CONFIG.to_owned()),
            (MISE_LOCK, old_lock()),
            (INSTALL_FILE, install_source()),
        ] {
            assert_eq!(
                read(&fx.root.path().join(file)).expect(file),
                want,
                "{file}"
            );
        }
    }

    /// The rules of the build that reads the lock apply too.
    #[test]
    fn a_lock_the_build_would_reject_is_refused() {
        refuse_a_lock_deps_check_would(CONFIG, &old_lock()).expect("a good lock");
        let newer = old_lock().replace("lockfile_version = 3", "lockfile_version = 4");
        let error = refuse_a_lock_deps_check_would(CONFIG, &newer).expect_err("refused");
        assert!(
            format!("{error:#}").contains("lockfile_version"),
            "{error:#}"
        );
    }

    /// A release list naming an asset outside Lemonade's repository would lock
    /// a `url_api` that `deps check` refuses, so no file is written.
    #[test]
    fn a_bump_deps_check_would_refuse_changes_nothing() {
        let fx = fixture();
        let urls = RefCell::new(Vec::new());
        let download = fake_download(&urls);
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let json = releases_json(None).replace("repos/lemonade-sdk/", "repos/evil/");
        let error = propose(fx.root.path(), &json, fx.work.path(), &io).expect_err("refused");
        assert!(format!("{error:#}").contains("url_api"), "{error:#}");
        assert_unchanged(&fx);
    }

    fn releases_json(digest: Option<&str>) -> String {
        releases_json_with(digest, digest)
    }

    /// The release list with the digest GitHub reports for each archive.
    fn releases_json_with(linux: Option<&str>, windows: Option<&str>) -> String {
        let asset = |p: Platform, id: &str, digest: Option<&str>| {
            let name = lemonade_archive_name("2026.51.5", p.os_arch, p.extension);
            serde_json::json!({ "name": name, "url": api_url(id), "digest": digest })
        };
        serde_json::json!([{
            "tag_name": "v2026.51.5",
            "draft": false,
            "prerelease": false,
            "assets": [asset(LINUX, "21", linux), asset(WINDOWS, "22", windows)],
        }])
        .to_string()
    }

    fn windows_bytes() -> Vec<u8> {
        b"windows archive".to_vec()
    }

    /// Downloads that write a real archive for Linux and bytes for Windows,
    /// recording each URL requested.
    fn fake_download(urls: &RefCell<Vec<String>>) -> impl Fn(&str, &Path) -> Result<String> + '_ {
        move |url, destination| {
            urls.borrow_mut().push(url.to_owned());
            let bytes = if url.contains("ubuntu-x64") {
                archive_with_lemond()
            } else {
                windows_bytes()
            };
            fs::write(destination, &bytes)?;
            Ok(rocm_core::crypto::sha256_hex(&bytes))
        }
    }

    /// Needs that differ from `install_source`, so a rewrite that kept the old
    /// ones would show.
    fn fake_objdump(_: &Path) -> Result<String> {
        Ok("GLIBC_2.39 a\nOPENSSL_3.0.13 b\n".to_owned())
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
        assert_eq!(proposal.needs.glibc, "2.39");
        assert_eq!(proposal.needs.openssl, "3.0.13");
        // The names the downloader composes, under the release's own tag.
        assert_eq!(
            *urls.borrow(),
            [
                "https://github.com/lemonade-sdk/lemonade/releases/download/v2026.51.5/lemonade-embeddable-2026.51.5-ubuntu-x64.tar.gz",
                "https://github.com/lemonade-sdk/lemonade/releases/download/v2026.51.5/lemonade-embeddable-2026.51.5-windows-x64.zip",
            ]
        );
        assert_eq!(
            read(&fx.root.path().join(MISE_CONFIG)).expect("mise.toml"),
            CONFIG.replace("2026.47.1", "2026.51.5")
        );
        assert_eq!(
            read(&fx.root.path().join(MISE_LOCK)).expect("mise.lock"),
            lock_source(
                "2026.51.5",
                (&proposal.linux_sha256, "21"),
                (&proposal.windows_sha256, "22")
            )
        );
        let install = read(&fx.root.path().join(INSTALL_FILE)).expect("install.rs");
        assert!(install.contains(&proposal.linux_sha256));
        assert!(!install.contains(OLD_LINUX));
        assert!(install.contains("glibc: \"2.39\""), "{install}");
        assert!(install.contains("openssl: \"3.0.13\""), "{install}");
        let body = render_body(&proposal);
        assert!(
            body.contains("Pin Lemonade 2026.51.5, up from 2026.47.1."),
            "{body}"
        );
        assert!(body.contains("glibc 2.39, OpenSSL 3.0.13"), "{body}");
        assert!(body.contains("git grep 2026.47.1"), "{body}");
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
        assert_unchanged(&fx);
    }

    /// A bump the digest GitHub reports for one archive disagrees with changes
    /// nothing, whichever archive it is.
    #[test]
    fn a_digest_github_disagrees_with_stops_the_bump() {
        let right_linux = format!(
            "sha256:{}",
            rocm_core::crypto::sha256_hex(archive_with_lemond())
        );
        let right_windows = format!("sha256:{}", rocm_core::crypto::sha256_hex(windows_bytes()));
        let wrong = format!("sha256:{}", "0".repeat(64));
        for (linux, windows, named) in [
            (&wrong, &right_windows, "ubuntu-x64"),
            (&right_linux, &wrong, "windows-x64"),
        ] {
            let fx = fixture();
            let urls = RefCell::new(Vec::new());
            let download = fake_download(&urls);
            let io = Io {
                download: &download,
                objdump: &fake_objdump,
            };
            let error = propose(
                fx.root.path(),
                &releases_json_with(Some(linux), Some(windows)),
                fx.work.path(),
                &io,
            )
            .expect_err("a digest mismatch");
            let text = format!("{error:#}");
            assert!(text.contains(named), "{text}");
            assert!(text.contains("GitHub reports"), "{text}");
            assert_unchanged(&fx);
        }
    }

    #[test]
    fn digests_github_reports_and_the_download_matches_are_accepted() {
        let fx = fixture();
        let urls = RefCell::new(Vec::new());
        let download = fake_download(&urls);
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let linux = format!(
            "sha256:{}",
            rocm_core::crypto::sha256_hex(archive_with_lemond())
        );
        let windows = format!("sha256:{}", rocm_core::crypto::sha256_hex(windows_bytes()));
        let outcome = propose(
            fx.root.path(),
            &releases_json_with(Some(&linux), Some(&windows)),
            fx.work.path(),
            &io,
        )
        .expect("matching digests");
        assert!(matches!(outcome, Outcome::Proposed(_)));
    }

    /// Downloads that yield the digests `old_lock` records.
    fn recorded_digests(url: &str, _: &Path) -> Result<String> {
        Ok(if url.contains("ubuntu-x64") {
            OLD_LINUX
        } else {
            OLD_WINDOWS
        }
        .to_owned())
    }

    #[test]
    fn an_unreachable_pinned_archive_is_reported_by_url() {
        let fx = fixture();
        let download = |url: &str, destination: &Path| -> Result<String> {
            if url.contains("windows-x64") {
                bail!("HTTP 404")
            }
            recorded_digests(url, destination)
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
    fn a_pinned_archive_that_no_longer_hashes_to_its_digest_is_reported() {
        let fx = fixture();
        let download = |url: &str, destination: &Path| -> Result<String> {
            if url.contains("ubuntu-x64") {
                return Ok("0".repeat(64));
            }
            recorded_digests(url, destination)
        };
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let error = check_pinned(fx.root.path(), fx.work.path(), &io)
            .expect_err("the Linux archive was replaced");
        let text = format!("{error:#}");
        assert!(
            text.contains("lemonade-embeddable-2026.47.1-ubuntu-x64.tar.gz"),
            "{text}"
        );
        assert!(text.contains(OLD_LINUX), "{text}");
        assert!(!text.contains("windows-x64"), "{text}");
    }

    #[test]
    fn both_failing_archives_are_reported_together() {
        let fx = fixture();
        let download = |_: &str, _: &Path| -> Result<String> { bail!("HTTP 404") };
        let io = Io {
            download: &download,
            objdump: &fake_objdump,
        };
        let error = check_pinned(fx.root.path(), fx.work.path(), &io).expect_err("both fail");
        let text = format!("{error:#}");
        assert!(
            text.contains("ubuntu-x64") && text.contains("windows-x64"),
            "{text}"
        );
    }

    #[test]
    fn a_pin_whose_archives_resolve_at_the_recorded_digests_passes() {
        let fx = fixture();
        let io = Io {
            download: &recorded_digests,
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

        // What the workflow reads after a bump, appended to what is there.
        let proposal = Proposal {
            previous: v("1.0.0"),
            version: v("1.1.0"),
            linux_sha256: "a".repeat(64),
            windows_sha256: "b".repeat(64),
            needs: LemondNeeds {
                glibc: "2.39".to_owned(),
                openssl: "3.0.13".to_owned(),
            },
        };
        write_outputs(&path, &Outcome::Proposed(proposal)).expect("outputs");
        assert_eq!(
            read(&path).expect("outputs"),
            "bump=false\nbump=true\nversion=1.1.0\nprevious=1.0.0\n"
        );
    }
    /// The `run:` script of the workflow step named `name`, dedented.
    #[cfg(target_os = "linux")]
    fn workflow_step_script(workflow: &str, name: &str) -> String {
        let lines: Vec<&str> = workflow.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.trim() == format!("- name: {name}"))
            .unwrap_or_else(|| panic!("the workflow has a step `{name}`"));
        let indent = |line: &str| line.len() - line.trim_start().len();
        let run = lines[at..]
            .iter()
            .position(|line| line.trim() == "run: |")
            .map(|offset| at + offset)
            .expect("the step runs a script");
        let run_indent = indent(lines[run]);
        let body: Vec<&str> = lines[run + 1..]
            .iter()
            .copied()
            .take_while(|line| line.trim().is_empty() || indent(line) > run_indent)
            .collect();
        let pad = body
            .iter()
            .filter(|line| !line.trim().is_empty())
            .map(|line| indent(line))
            .min()
            .expect("the script is not empty");
        body.iter()
            .map(|line| line.get(pad..).unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// What the "Open the pull request" step did, against a `gh` that records
    /// each call and answers from canned replies.
    #[cfg(target_os = "linux")]
    struct OpenRun {
        status: i32,
        stderr: String,
        calls: Vec<String>,
        payload: Option<String>,
    }

    /// Run the step's script in a checkout with two changed files. `proposed`
    /// is what `gh pr list --state all` prints, `probe` how the branch lookup
    /// answers (`ok`, `404`, or anything else for an API failure), and
    /// `superseded` what the open-pull-request listing prints.
    #[cfg(target_os = "linux")]
    fn open_the_pull_request(proposed: &str, probe: &str, superseded: &str) -> OpenRun {
        let workflow = fs::read_to_string(
            paths::workspace_root()
                .expect("the workspace root")
                .join(".github/workflows/lemonade-pin-bump.yml"),
        )
        .expect("the workflow");
        let script = workflow_step_script(&workflow, "Open the pull request");
        let dir = tempfile::tempdir().expect("a temp dir");
        let (bin, repo) = (dir.path().join("bin"), dir.path().join("repo"));
        fs::create_dir_all(&bin).expect("bin");
        fs::create_dir_all(&repo).expect("repo");
        rocm_core::fake_executable::write_fake_executable(
            &bin.join("gh"),
            "#!/bin/sh\n\
             echo \"$*\" >> \"$STUB_DIR/calls\"\n\
             case \"$*\" in\n\
             'pr list'*'--state all'*) echo \"$PROPOSED\" ;;\n\
             'pr list'*) echo \"$SUPERSEDED\" ;;\n\
             'pr create'*) echo https://github.com/owner/repo/pull/9 ;;\n\
             'api graphql'*) cp \"$PWD/payload.json\" \"$STUB_DIR/payload.json\" ;;\n\
             'api repos/'*'/git/ref/heads/'*)\n\
               case \"$PROBE\" in\n\
               ok) ;;\n\
               404) echo 'gh: Not Found (HTTP 404)' >&2; exit 1 ;;\n\
               *) echo 'gh: Forbidden (HTTP 403)' >&2; exit 1 ;;\n\
               esac ;;\n\
             esac\n",
        )
        .expect("plant gh stub");
        let git = |args: &[&str]| {
            let mut git = Command::new("git");
            // A hook run from a linked worktree exports `GIT_DIR`, which would
            // point this fixture's git at the repository being pushed.
            crate::affected::scrub_git_env(&mut git);
            let status = git
                .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
                .args(args)
                .current_dir(&repo)
                .status()
                .expect("git runs");
            assert!(status.success(), "git {args:?}");
        };
        git(&["init", "-q"]);
        fs::create_dir_all(repo.join("engines/lemonade/src")).expect("dirs");
        fs::create_dir_all(repo.join("runtimes")).expect("dirs");
        fs::write(repo.join(MISE_CONFIG), "old\n").expect("pin");
        fs::write(repo.join(INSTALL_FILE), "old\n").expect("install");
        git(&["add", "."]);
        git(&["commit", "-q", "-m", "base"]);
        fs::write(repo.join(MISE_CONFIG), "new pin\n").expect("pin");
        fs::write(repo.join(INSTALL_FILE), "new install\n").expect("install");
        fs::write(dir.path().join("body.md"), "body\n").expect("body");

        let path = format!(
            "{}:{}",
            bin.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let mut bash = Command::new("bash");
        // The script runs git in the fixture repository, not the pushed one.
        crate::affected::scrub_git_env(&mut bash);
        let out = bash
            .arg("-c")
            .arg(&script)
            .current_dir(&repo)
            .env("PATH", path)
            .env("STUB_DIR", dir.path())
            .env("PROPOSED", proposed)
            .env("PROBE", probe)
            .env("SUPERSEDED", superseded)
            .env("GH_REPO", "owner/repo")
            .env("BASE", "main")
            .env("VERSION", "2026.51.5")
            .env("PREVIOUS", "2026.47.1")
            .env("RUNNER_TEMP", dir.path())
            .output()
            .expect("bash runs");
        OpenRun {
            status: out.status.code().expect("an exit status"),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            calls: fs::read_to_string(dir.path().join("calls"))
                .unwrap_or_default()
                .lines()
                .map(str::to_owned)
                .collect(),
            payload: fs::read_to_string(dir.path().join("payload.json")).ok(),
        }
    }

    #[cfg(target_os = "linux")]
    fn made_a_call(run: &OpenRun, fragment: &str) -> bool {
        run.calls.iter().any(|call| call.contains(fragment))
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_bump_that_has_a_pull_request_is_not_proposed_again() {
        let run = open_the_pull_request("1", "ok", "");
        assert_eq!(run.status, 0, "{}", run.stderr);
        assert!(!made_a_call(&run, "--method"), "{:?}", run.calls);
        assert!(!made_a_call(&run, "pr create"), "{:?}", run.calls);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_branch_a_failed_run_left_is_replaced_not_trusted() {
        let run = open_the_pull_request("0", "ok", "");
        assert_eq!(run.status, 0, "{}", run.stderr);
        let delete = run
            .calls
            .iter()
            .position(|call| {
                call.contains("--method DELETE") && call.contains("bump/lemonade-2026.51.5")
            })
            .expect("the stale branch is deleted");
        let create = run
            .calls
            .iter()
            .position(|call| call.contains("--method POST") && call.contains("git/refs"))
            .expect("the branch is created again");
        assert!(delete < create, "{:?}", run.calls);
        assert!(made_a_call(&run, "pr create"), "{:?}", run.calls);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_branch_lookup_stops_the_run_instead_of_reading_as_absent() {
        let run = open_the_pull_request("0", "403", "");
        assert_ne!(run.status, 0);
        assert!(run.stderr.contains("HTTP 403"), "{}", run.stderr);
        assert!(!made_a_call(&run, "--method"), "{:?}", run.calls);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_new_bump_commits_every_changed_file_and_closes_only_what_it_supersedes() {
        let run = open_the_pull_request("0", "404", "7\n9\n");
        assert_eq!(run.status, 0, "{}", run.stderr);
        assert!(!made_a_call(&run, "--method DELETE"), "{:?}", run.calls);
        let payload: serde_json::Value =
            serde_json::from_str(run.payload.as_deref().expect("the commit was sent"))
                .expect("JSON");
        let input = &payload["variables"]["input"];
        assert_eq!(input["branch"]["branchName"], "bump/lemonade-2026.51.5");
        let additions = input["fileChanges"]["additions"]
            .as_array()
            .expect("additions");
        let mut paths: Vec<&str> = additions
            .iter()
            .map(|addition| addition["path"].as_str().expect("a path"))
            .collect();
        paths.sort_unstable();
        assert_eq!(paths, [INSTALL_FILE, MISE_CONFIG]);
        let pin = additions
            .iter()
            .find(|addition| addition["path"] == MISE_CONFIG)
            .expect("the pin file");
        assert_eq!(pin["contents"], "bmV3IHBpbgo=", "base64 of the new file");
        let body = input["message"]["body"].as_str().expect("a body");
        assert!(
            body.lines().any(|line| line.starts_with("Signed-off-by: ")),
            "{body}"
        );
        // The new pull request is #9; #7 is closed and #9 is left alone.
        assert!(made_a_call(&run, "pr close 7"), "{:?}", run.calls);
        assert!(!made_a_call(&run, "pr close 9"), "{:?}", run.calls);
    }

    /// The `--jq` filters that pick the pull requests, run on listings.
    #[cfg(target_os = "linux")]
    #[test]
    fn only_this_repositorys_own_single_commit_bump_pull_requests_are_superseded() {
        if !crate::workflow_contract::tests::tool_available_or_skip(
            "jq",
            "only_this_repositorys_own_single_commit_bump_pull_requests_are_superseded",
        ) {
            return;
        }
        let workflow = fs::read_to_string(
            paths::workspace_root()
                .expect("the workspace root")
                .join(".github/workflows/lemonade-pin-bump.yml"),
        )
        .expect("the workflow");
        let script = workflow_step_script(&workflow, "Open the pull request");
        let filter = |after: &str| {
            let start = script.find(after).expect("the script has the call");
            let rest = &script[start..];
            let from = rest.find("--jq '").expect("a jq filter") + "--jq '".len();
            let len = rest[from..].find('\'').expect("the filter ends");
            rest[from..from + len].to_owned()
        };
        let run_jq = |filter: &str, input: &str| {
            use std::io::Write as _;
            let mut child = Command::new("jq")
                .args(["-r", filter])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("jq is installed");
            child
                .stdin
                .take()
                .expect("stdin")
                .write_all(input.as_bytes())
                .expect("write");
            let out = child.wait_with_output().expect("jq runs");
            assert!(out.status.success(), "{filter}");
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        let pr = |number: u32, head: &str, cross: bool, commits: usize| {
            serde_json::json!({
                "number": number,
                "headRefName": head,
                "isCrossRepository": cross,
                "commits": vec![serde_json::json!({}); commits],
            })
        };
        let listing = serde_json::json!([
            pr(1, "bump/lemonade-2026.50.0", false, 1),
            pr(2, "bump/lemonade-2026.50.1", false, 3),
            pr(3, "bump/lemonade-2026.50.2", true, 1),
            pr(4, "feat/other", false, 1),
        ])
        .to_string();
        assert_eq!(run_jq(&filter("superseded=$("), &listing), "1\n");

        let own = |cross: bool| serde_json::json!([{ "isCrossRepository": cross }]).to_string();
        let proposed = filter("proposed=$(");
        assert_eq!(run_jq(&proposed, &own(false)), "1\n");
        assert_eq!(run_jq(&proposed, &own(true)), "0\n");
    }
}
