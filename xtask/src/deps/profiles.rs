// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `runtimes/profiles.toml`: the Python runtime stacks and the policy their
//! locks must satisfy.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

/// Workspace-relative path of the profile file.
pub(crate) const PROFILES_FILE: &str = "runtimes/profiles.toml";

/// Workspace-relative directory every lock is written to. Fixed rather than
/// configurable: `deps lock` deletes whatever in it no profile produces, and
/// the CI gate, the update workflow's commit step and `.gitattributes` all
/// name it.
pub(crate) const LOCK_DIR: &str = "runtimes/locks";

/// A workspace-relative path as it is spelled in messages, docs and git:
/// `/`-separated on every OS. `Path::join` uses `\\` on Windows, which would
/// print `runtimes/locks\\pylock…`.
pub(crate) fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Operating systems a profile can be locked for.
pub(crate) const KNOWN_OSES: [&str; 2] = ["linux", "windows"];

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Profiles {
    pub(crate) policy: Policy,
    #[serde(default)]
    pub(crate) profile: BTreeMap<String, Profile>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub(crate) struct Policy {
    pub(crate) uv_config: PathBuf,
    pub(crate) vendor_hosts: Vec<String>,
    pub(crate) vendor_packages: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Profile {
    /// ROCm line every `+rocm…` build in this profile's locks must belong to.
    /// Without one, `deps check` refuses any `+rocm…` build in its locks.
    pub(crate) rocm: Option<String>,
    /// Python version the profile is resolved for (`3.14`).
    pub(crate) python: String,
    pub(crate) requirements: Vec<String>,
    /// OS -> uv `--python-platform`.
    pub(crate) platforms: BTreeMap<String, String>,
}

impl Profiles {
    pub(crate) fn load(root: &Path) -> Result<Self> {
        let path = root.join(PROFILES_FILE);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid {}", path.display()))
    }

    pub(crate) fn parse(text: &str) -> Result<Self> {
        let profiles: Self = toml::from_str(text)?;
        profiles.validate()?;
        Ok(profiles)
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.profile.is_empty(), "no [profile.<name>] tables");
        for (name, profile) in &self.profile {
            ensure!(
                !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
                "profile name {name:?} must be lowercase letters, digits and `-` \
                 (it becomes part of a pylock.<name>.toml file name)"
            );
            ensure!(
                !profile.platforms.is_empty(),
                "profile.{name} has no platforms"
            );
            for (os, platform) in &profile.platforms {
                ensure!(
                    KNOWN_OSES.contains(&os.as_str()),
                    "profile.{name} names unknown os {os:?}"
                );
                // `deps check` accepts x86-64 wheels only, as rocm-cli supports
                // x86-64 hosts only; any other platform would fail every wheel.
                ensure!(
                    platform.starts_with("x86_64-"),
                    "profile.{name} resolves {os} for {platform:?}; only x86_64 platforms are supported"
                );
            }
            ensure!(
                !profile.requirements.is_empty(),
                "profile.{name} has no requirements"
            );
            for requirement in &profile.requirements {
                let parsed = Requirement::parse(requirement)
                    .with_context(|| format!("profile.{name} requirement {requirement:?}"))?;
                // `deps check` refuses such a build in the lock, but only
                // after a re-lock has downloaded every wheel.
                let built_for = parsed.local.as_deref().and_then(local_rocm_line);
                ensure!(
                    built_for.is_none() || built_for == profile.rocm,
                    "profile.{name} requirement {requirement:?} pins a build for ROCm {}, \
                     but the profile names {}",
                    built_for.unwrap_or_default(),
                    profile
                        .rocm
                        .as_ref()
                        .map_or_else(|| "no ROCm line".to_owned(), |line| format!("ROCm {line}"))
                );
            }
        }
        for pattern in &self.policy.vendor_packages {
            ensure!(
                !pattern.strip_suffix('*').unwrap_or(pattern).contains('*'),
                "vendor-packages entry {pattern:?}: `*` is only a wildcard at the end"
            );
        }
        Ok(())
    }

    /// Lock file path for a profile and OS, relative to the workspace root.
    pub(crate) fn lock_path(profile: &str, os: &str) -> PathBuf {
        Path::new(LOCK_DIR).join(lock_file_name(profile, os))
    }

    /// Every entry in [`LOCK_DIR`] that no profile produces — files, dotfiles
    /// and directories alike — as workspace-relative paths in a stable order;
    /// none when the directory does not exist. `deps check` reports exactly
    /// these and `deps lock` removes exactly these, so the two cannot disagree.
    pub(crate) fn stray_lock_entries(&self, root: &Path) -> Result<Vec<PathBuf>> {
        let expected: BTreeSet<PathBuf> = self
            .targets()
            .map(|(name, _, os, _)| Self::lock_path(name, os))
            .collect();
        let dir = root.join(LOCK_DIR);
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(err).with_context(|| format!("failed to read {}", dir.display()));
            }
        };
        let mut strays = Vec::new();
        for entry in entries {
            let entry = entry.with_context(|| format!("failed to read {}", dir.display()))?;
            let relative = Path::new(LOCK_DIR).join(entry.file_name());
            if !expected.contains(&relative) {
                strays.push(relative);
            }
        }
        strays.sort();
        Ok(strays)
    }

    /// Hex SHA-256 of every input the `(name, os)` lock is resolved from: the
    /// profile's Python version, the platform it is resolved for, its
    /// requirements (in a fixed order), its ROCm line, the policy's
    /// `vendor-packages` (also in a fixed order) and the text of `uv.toml`.
    /// `deps lock` records it in the lock's header and `deps check` recomputes
    /// it, so an edit to any of them is caught offline even when the old lock
    /// still happens to satisfy the requirements. `policy.vendor-hosts` is not
    /// hashed: it decides which indexes' projects are exempt from the cutoff,
    /// and an edit to it that changes a lock is caught by the `runtime-locks`
    /// re-lock, not offline. Nor is the pinned uv: hashing it would call every
    /// lock stale on each uv bump, including the ones the new uv resolves to
    /// the same packages, and that same re-lock runs on every uv bump.
    pub(crate) fn inputs_digest(&self, name: &str, os: &str, uv_config: &str) -> String {
        let profile = &self.profile[name];
        let mut requirements = profile.requirements.clone();
        requirements.sort();
        let mut input = format!(
            "python={}\nplatform={}\n",
            profile.python,
            profile.platforms.get(os).map_or("", String::as_str)
        );
        for requirement in requirements {
            let _ = writeln!(input, "requirement={requirement}");
        }
        // Both shape the lock too: `rocm` is the line every `+rocm` build
        // must belong to, and `vendor-packages` decides which packages are
        // exempt from the cutoff, so an edit to either makes the lock stale.
        let _ = writeln!(input, "rocm={}", profile.rocm.as_deref().unwrap_or(""));
        let mut vendor_packages = self.policy.vendor_packages.clone();
        vendor_packages.sort();
        for pattern in vendor_packages {
            let _ = writeln!(input, "vendor-package={pattern}");
        }
        // Line endings normalised, so a CRLF checkout digests the same.
        let _ = write!(input, "uv.toml=\n{}", uv_config.replace("\r\n", "\n"));
        rocm_core::crypto::sha256_hex(&input)
    }

    /// Every `(profile, os)` pair that must have a lock, in a stable order.
    pub(crate) fn targets(&self) -> impl Iterator<Item = (&str, &Profile, &str, &str)> {
        self.profile.iter().flat_map(|(name, profile)| {
            profile
                .platforms
                .iter()
                .map(move |(os, platform)| (name.as_str(), profile, os.as_str(), platform.as_str()))
        })
    }

    pub(crate) fn is_vendor_package(&self, name: &str) -> bool {
        let name = normalize_name(name);
        self.policy.vendor_packages.iter().any(|pattern| {
            let pattern = normalize_name(pattern);
            match pattern.strip_suffix('*') {
                Some(prefix) => name.starts_with(prefix),
                None => name == pattern,
            }
        })
    }
}

/// `pylock.<profile>-<os>.toml` — the PEP 751 named-lock form uv accepts
/// (`pylock.<name>.toml`, `<name>` without dots).
pub(crate) fn lock_file_name(profile: &str, os: &str) -> String {
    format!("pylock.{profile}-{os}.toml")
}

/// PEP 503 normalised project name.
pub(crate) fn normalize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut last_sep = false;
    for c in name.chars() {
        if matches!(c, '-' | '_' | '.') {
            if !last_sep {
                out.push('-');
            }
            last_sep = true;
        } else {
            out.push(c.to_ascii_lowercase());
            last_sep = false;
        }
    }
    out
}

/// The ROCm line a version was built for, from its local segment:
/// `2.13.0+rocm10.1.0` and `3.8.0+git669b31ac.rocm10.1.0` both give `10.1.0`.
pub(crate) fn rocm_line(version: &str) -> Option<String> {
    local_rocm_line(version.split_once('+')?.1)
}

/// [`rocm_line`] of a local segment alone. Compared as PEP 440 normalises it:
/// in lower case, with `-` and `_` read as `.`, so `+ROCM10.2.0` or
/// `+git1-rocm10.2.0` cannot pass as a build with no ROCm line.
fn local_rocm_line(local: &str) -> Option<String> {
    let local = local.to_ascii_lowercase().replace(['-', '_'], ".");
    // `rocm` must open a dot-separated segment and be followed by a digit.
    let at = std::iter::once(0)
        .chain(local.match_indices('.').map(|(i, _)| i + 1))
        .find(|&i| {
            local[i..]
                .strip_prefix("rocm")
                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        })?;
    let rest = &local[at + "rocm".len()..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(rest.len());
    Some(rest[..end].trim_end_matches('.').to_owned())
}

/// The subset of PEP 508 a profile may use: `name[extras]==version`, where the
/// version may end in `.*` or carry an exact local tag (`==2.13.0+rocm10.1.0`),
/// never both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Requirement {
    /// Normalised name.
    pub(crate) name: String,
    /// The public version, without `.*` or the local tag.
    pub(crate) version: String,
    /// `true` for `==X.Y.*`.
    pub(crate) prefix: bool,
    /// The local tag of `==X.Y.Z+tag`, lowercased as PEP 440 normalises it.
    pub(crate) local: Option<String>,
}

impl Requirement {
    pub(crate) fn parse(text: &str) -> Result<Self> {
        let (head, version) = text.split_once("==").context(
            "only `name==version`, `name==version.*` and `name==version+local` are supported",
        )?;
        // `name` or `name[extra,...]`, with nothing after the closing `]`.
        let name = match head.trim().split_once('[') {
            None => head.trim(),
            Some((name, extras)) => {
                let extras = extras
                    .strip_suffix(']')
                    .with_context(|| format!("malformed extras in {text:?}"))?;
                ensure!(
                    !extras.is_empty()
                        && extras.split(',').all(|extra| {
                            !extra.is_empty()
                                && extra.chars().all(|c| {
                                    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
                                })
                        }),
                    "malformed extras in {text:?}"
                );
                name.trim()
            }
        };
        let version = version.trim();
        // The line is written into uv's requirements file, so no whitespace
        // may split it and the name must start and end alphanumeric (PEP 508);
        // otherwise `-r` or `--pre` could pass as a package name.
        ensure!(
            !text.contains(char::is_whitespace),
            "requirement {text:?} contains whitespace"
        );
        ensure!(
            super::pylock::is_valid_name(name),
            "malformed package name {name:?}"
        );
        ensure!(
            !version.is_empty() && !version.contains([';', ',', ' ', '<', '>', '!', '~', '=']),
            "malformed version {version:?}: no markers or ranges"
        );
        // A local tag pins one build exactly; PEP 440 allows it only with `==`
        // and no `.*`, so `==2.13.*+rocm10.1.0` is refused below.
        let (version, local) = match version.split_once('+') {
            None => (version, None),
            Some((public, local)) => {
                ensure!(
                    !local.is_empty()
                        && local.split('.').all(|segment| {
                            !segment.is_empty()
                                && segment.chars().all(|c| c.is_ascii_alphanumeric())
                        }),
                    "malformed local version {local:?}: dot-separated letters and digits only"
                );
                (public, Some(local.to_ascii_lowercase()))
            }
        };
        let (version, prefix) = match version.strip_suffix(".*") {
            Some(stem) => (stem, true),
            None => (version, false),
        };
        ensure!(
            !(prefix && local.is_some()),
            "a local version pins one build, so it cannot follow `.*`"
        );
        ensure!(
            !version.contains('*'),
            "`*` is only allowed as a trailing `.*`"
        );
        // An allow-list: the version is written into uv's requirements file,
        // so a newline or tab could otherwise smuggle in a uv option.
        ensure!(
            version
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.'),
            "malformed version {version:?}: only letters, digits and `.` are allowed"
        );
        ensure!(
            version.starts_with(|c: char| c.is_ascii_digit()),
            "malformed version {version:?}: it must start with a digit"
        );
        Ok(Self {
            name: normalize_name(name),
            version: version.to_owned(),
            prefix,
            local,
        })
    }

    /// The specifier as a profile writes it, after the name: `==2.13.*`,
    /// `==2.11.0.2` or `==2.13.0+rocm10.1.0`.
    pub(crate) fn specifier(&self) -> String {
        match (&self.local, self.prefix) {
            (Some(local), _) => format!("=={}+{local}", self.version),
            (None, true) => format!("=={}.*", self.version),
            (None, false) => format!("=={}", self.version),
        }
    }

    /// Whether a locked version satisfies this requirement. Without a local
    /// tag in the requirement, the locked version's local segment
    /// (`+rocm10.1.0`) is ignored, as PEP 440 does; with one, it must be that
    /// tag exactly (compared case-insensitively, as PEP 440 normalises it).
    pub(crate) fn matches(&self, locked: &str) -> bool {
        let (public, locked_local) = locked
            .split_once('+')
            .map_or((locked, None), |(public, local)| (public, Some(local)));
        if let Some(local) = &self.local {
            return public == self.version
                && locked_local.is_some_and(|tag| tag.eq_ignore_ascii_case(local));
        }
        if !self.prefix {
            return public == self.version;
        }
        public == self.version
            || public.strip_prefix(&self.version).is_some_and(|rest| {
                // `0.29.*` admits `0.29.1.dev0`, `0.29rc1` and `0.29rc1.dev0`,
                // never `0.290` or `0.29adventure`: what follows the prefix
                // starts with `.`, or is a pre-, post- or dev-release marker
                // whose number (or none) ends the version or is followed by
                // `.`. This tells a series apart; it is not a PEP 440 parser.
                rest.starts_with('.')
                    || ["a", "b", "rc", "dev", "post"].iter().any(|marker| {
                        rest.strip_prefix(marker).is_some_and(|after| {
                            let tail = after.trim_start_matches(|c: char| c.is_ascii_digit());
                            tail.is_empty() || tail.starts_with('.')
                        })
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
[policy]
uv-config = "runtimes/uv.toml"
vendor-hosts = ["vendor.example"]
vendor-packages = ["rocm", "rocm-sdk-*"]

[profile.p]
rocm = "10.1.0"
python = "3.14"
requirements = ["rocm[libraries]==10.1.0", "torch==2.13.*"]

[profile.p.platforms]
linux = "x86_64-manylinux_2_28"
windows = "x86_64-pc-windows-msvc"
"#;

    #[test]
    fn rocm_lines_are_read_from_local_versions() {
        for version in [
            "2.13.0+rocm10.1.0",
            "3.8.0+git669b31ac.rocm10.1.0",
            "0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002",
            // PEP 440 reads these as the first two.
            "2.13.0+ROCM10.1.0",
            "3.8.0+git669b31ac-rocm10.1.0",
            "3.8.0+git669b31ac_Rocm10-1-0",
        ] {
            assert_eq!(rocm_line(version).as_deref(), Some("10.1.0"), "{version}");
        }
        for version in [
            "2.13.0",
            "1.0+cu128",
            "1.0+rocmx",
            // `rocm` inside a segment rather than opening one is not a ROCm tag.
            "1.0+introcm10.1.0",
        ] {
            assert_eq!(rocm_line(version), None, "{version}");
        }
    }

    /// Caught when the profile is edited, not after a re-lock.
    #[test]
    fn a_pin_for_another_rocm_line_than_the_profiles_is_refused() {
        let pinned = MINIMAL.replace("torch==2.13.*", "torch==2.13.0+rocm10.1.0");
        Profiles::parse(&pinned).expect("the profile's own line");
        let err = Profiles::parse(&pinned.replace("+rocm10.1.0", "+rocm10.2.0")).unwrap_err();
        assert!(
            format!("{err:#}")
                .contains("pins a build for ROCm 10.2.0, but the profile names ROCm 10.1.0"),
            "{err:#}"
        );
        let err = Profiles::parse(&pinned.replace("rocm = \"10.1.0\"\n", "")).unwrap_err();
        assert!(
            format!("{err:#}").contains("the profile names no ROCm line"),
            "{err:#}"
        );
    }

    #[test]
    fn a_vendor_pattern_with_a_wildcard_before_its_end_is_refused() {
        for bad in ["ro*cm", "*rocm", "rocm-*-*"] {
            let text = MINIMAL.replace("\"rocm-sdk-*\"", &format!("{bad:?}"));
            assert!(Profiles::parse(&text).is_err(), "{bad}");
        }
    }

    /// PEP 503: runs of `-`, `_` and `.` become one `-`, case folded.
    #[test]
    fn names_are_normalized_like_pep_503() {
        assert_eq!(normalize_name("Torch_Audio"), "torch-audio");
        assert_eq!(normalize_name("a-_.b"), "a-b");
        assert_eq!(normalize_name("a__b..c"), "a-b-c");
    }

    /// Whether a profile's pin takes the builds an installer's own pin takes: the
    /// same series, or one build inside the installer's series.
    fn agrees(profile: &Requirement, installer: &Requirement) -> bool {
        if profile.prefix {
            installer.prefix && profile.version == installer.version
        } else {
            installer.matches(&profile.version)
        }
    }

    #[test]
    fn a_pin_agrees_with_its_own_series_only() {
        let agree = |profile: &str, installer: &str| {
            agrees(
                &Requirement::parse(profile).unwrap(),
                &Requirement::parse(installer).unwrap(),
            )
        };
        assert!(agree("a==2.13.0+rocm10.1.0", "a==2.13.*"));
        assert!(agree("a==2.13.*", "a==2.13.*"));
        assert!(agree("a==2.11.0.2+rocm10.1.0", "a==2.11.0.2"));
        assert!(!agree("a==2.14.0+rocm10.1.0", "a==2.13.*"));
        assert!(!agree("a==2.11.0.3+rocm10.1.0", "a==2.11.0.2"));
        // A wider or narrower series, or a series where the installer pins one
        // release, is not the same choice.
        assert!(!agree("a==2.*", "a==2.13.*"));
        assert!(!agree("a==2.13.*", "a==2.*"));
        assert!(!agree("a==2.11.*", "a==2.11.0.2"));
        assert!(!agree("a==2.11.0.2.*", "a==2.11.0.2"));
    }

    fn assert_pinned_like(name: &str, profile: &Profile, installer: &str, source: &str) {
        let installer = Requirement::parse(installer).unwrap();
        let pinned = profile
            .requirements
            .iter()
            .map(|r| Requirement::parse(r).unwrap())
            .find(|parsed| parsed.name == installer.name)
            .unwrap_or_else(|| panic!("{name} does not require {}", installer.name));
        assert!(
            agrees(&pinned, &installer),
            "{name} pins {0}{1}, but {source} pins {0}{2}",
            installer.name,
            pinned.specifier(),
            installer.specifier()
        );
    }

    /// Until the installers read the locks, each profile's torch stack is
    /// written a second time in `rocm_core::torch_stack`, which `rocm install
    /// sdk` and the vLLM adapter both read.
    #[test]
    fn every_profile_pins_the_torch_stack_the_installers_use() {
        let root = crate::paths::workspace_root().unwrap();
        for (name, profile) in &Profiles::load(&root).unwrap().profile {
            let rocm = profile.rocm.as_deref().unwrap();
            let stack = rocm_core::torch_stack::torch_stack_for(rocm)
                .unwrap_or_else(|| panic!("no torch stack for {name}'s ROCm {rocm}"));
            for (package, pin) in stack.packages() {
                assert_pinned_like(
                    name,
                    profile,
                    &pin.requirement(package),
                    "rocm_core::torch_stack",
                );
            }
        }
    }

    /// The same for the packages only the vLLM adapter installs, which its
    /// build row in `engines/vllm/src/discover_builds.rs` pins.
    #[test]
    fn the_vllm_profile_matches_the_adapters_build_row() {
        let root = crate::paths::workspace_root().unwrap();
        let profiles = Profiles::load(&root).unwrap();
        let profile = &profiles.profile["vllm-rocm10-1"];
        let rocm = profile.rocm.as_deref().unwrap();
        let source =
            std::fs::read_to_string(root.join("engines/vllm/src/discover_builds.rs")).unwrap();
        let row = source
            .split("VllmRocmDiscoverBuild {")
            .find(|row| row.contains(&format!("rocm_sdk_version: \"{rocm}\"")))
            .unwrap_or_else(|| panic!("discover_builds.rs has no {rocm} row"));
        for (package, field) in [
            ("vllm", "vllm_version_prefix"),
            ("flash-attn", "flash_attn_version_prefix"),
            ("amd-aiter", "amd_aiter_version_prefix"),
        ] {
            let series = row
                .split_once(&format!("{field}: \""))
                .and_then(|(_, rest)| rest.split_once('"'))
                .unwrap_or_else(|| panic!("the {rocm} row has no {field}"))
                .0;
            assert_pinned_like(
                "vllm-rocm10-1",
                profile,
                &format!("{package}=={series}.*"),
                "the vLLM adapter",
            );
        }
    }

    #[test]
    fn the_committed_profiles_parse() {
        let root = crate::paths::workspace_root().unwrap();
        Profiles::load(&root).expect("runtimes/profiles.toml must stay valid");
    }

    #[test]
    fn targets_cover_every_profile_and_os() {
        let profiles = Profiles::parse(MINIMAL).unwrap();
        let targets: Vec<_> = profiles.targets().map(|(n, _, os, _)| (n, os)).collect();
        assert_eq!(targets, [("p", "linux"), ("p", "windows")]);
        assert_eq!(
            Profiles::lock_path("p", "windows"),
            PathBuf::from("runtimes/locks/pylock.p-windows.toml")
        );
    }

    #[test]
    fn an_unknown_os_is_refused() {
        let text = MINIMAL.replace("windows =", "macos =");
        let err = Profiles::parse(&text).unwrap_err();
        assert!(format!("{err:#}").contains("unknown os"), "{err:#}");
    }

    #[test]
    fn a_profile_name_that_cannot_be_a_lock_name_is_refused() {
        let text = MINIMAL
            .replace("[profile.p]", "[profile.\"p.1\"]")
            .replace("[profile.p.platforms]", "[profile.\"p.1\".platforms]");
        assert!(Profiles::parse(&text).is_err());
    }

    #[test]
    fn requirements_outside_the_supported_subset_are_refused() {
        for bad in [
            "torch>=2.13",
            "torch==2.13; sys_platform == 'linux'",
            "torch>=2.13+rocm10.1.0",
            "torch",
            "torch==2.*.1",
            "torch==2.13,!=2.13.1",
        ] {
            assert!(Requirement::parse(bad).is_err(), "{bad} should be refused");
        }
    }

    #[test]
    fn a_platform_other_than_x86_64_is_refused() {
        let text = MINIMAL.replace("x86_64-manylinux_2_28", "aarch64-manylinux_2_28");
        assert!(
            format!("{:#}", Profiles::parse(&text).unwrap_err())
                .contains("only x86_64 platforms are supported")
        );
    }

    #[test]
    fn malformed_requirements_are_refused() {
        for bad in [
            "torch==.*",
            "torch==",
            "rocm[x]junk==1",
            "rocm[x==1",
            "rocm[]==1",
            "rocm[a,,b]==1",
            "==1",
            "torch==2.*.1",
            "torch>=2",
            "torch==2.13\n--pre",
            "torch==2.13\t--index-url\thttp://x",
            "--pre\n==1",
            "-r\n==1",
            "-e\t==1",
            "-torch==1",
            "torch-==1",
            // Whitespace the name and version rules would trim away.
            "torch\n==1",
            "torch== 1",
        ] {
            assert!(Requirement::parse(bad).is_err(), "{bad} should be refused");
        }
        for good in ["torch==2.13.*", "rocm[libraries,device-gfx1100]==10.1.0"] {
            assert!(Requirement::parse(good).is_ok(), "{good}");
        }
    }

    /// An exact pin may name a local tag; a range, a wildcard or a malformed
    /// tag may not, since none of them pins one build.
    #[test]
    fn a_local_version_is_accepted_only_on_an_exact_pin() {
        let pinned = Requirement::parse("torch[device-gfx1100]==2.13.0+ROCm10.1.0").unwrap();
        assert_eq!(pinned.name, "torch");
        assert_eq!(pinned.version, "2.13.0");
        assert_eq!(pinned.local.as_deref(), Some("rocm10.1.0"));
        assert!(!pinned.prefix);
        assert_eq!(pinned.specifier(), "==2.13.0+rocm10.1.0");
        for bad in [
            "torch==2.13.*+rocm10.1.0",
            "torch==2.13+rocm10.*",
            "torch>=2.13+rocm10.1.0",
            "torch~=2.13+rocm10.1.0",
            "torch==2.13+",
            "torch==2.13+rocm..1",
            "torch==2.13+.rocm",
            "torch==2.13+rocm.",
            "torch==2.13+rocm-10",
            "torch==2.13+rocm_10",
            "torch==2.13+rocm10+1",
            "torch==+rocm10.1.0",
            "torch==2.13+rocm10.1.0\n--pre",
        ] {
            assert!(Requirement::parse(bad).is_err(), "{bad} should be refused");
        }
    }

    /// A pinned local tag admits that build only: the same public version
    /// built for another ROCm line, or without a tag, does not satisfy it.
    #[test]
    fn an_exact_local_version_matches_only_that_build() {
        let pinned = Requirement::parse("torchaudio==2.11.0.2+rocm10.1.0").unwrap();
        assert!(pinned.matches("2.11.0.2+rocm10.1.0"));
        assert!(pinned.matches("2.11.0.2+ROCM10.1.0"));
        assert!(!pinned.matches("2.11.0.2+rocm10.2.0"));
        assert!(!pinned.matches("2.11.0.2"));
        assert!(!pinned.matches("2.11.0.3+rocm10.1.0"));
        assert!(!pinned.matches("2.11.0.2+rocm10.1.0.1"));
    }

    #[test]
    fn exact_and_prefix_requirements_match_like_pep_440() {
        let exact = Requirement::parse("torchaudio==2.11.0.2").unwrap();
        assert!(exact.matches("2.11.0.2+rocm10.1.0"));
        assert!(!exact.matches("2.11.0.3+rocm10.1.0"));
        assert!(!exact.matches("2.11.0"));

        let series = Requirement::parse("vllm==0.29.*").unwrap();
        assert!(series.matches("0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002"));
        assert!(series.matches("0.29"));
        for pre in ["0.29rc1", "0.29a1", "0.29b2", "0.29dev1", "0.29post1"] {
            assert!(series.matches(pre), "{pre}");
        }
        assert!(series.matches("0.29rc"));
        assert!(!series.matches("0.290.0"));
        assert!(!series.matches("0.30.0"));
        for combined in [
            "0.29rc1.dev0",
            "0.29post1.dev2",
            "0.29rc1.post1",
            "0.29a1.post2",
        ] {
            assert!(series.matches(combined), "{combined}");
        }
        for word in [
            "0.29adventure",
            "0.29beta",
            "0.29devel",
            "0.29postx1",
            "0.29rc1x",
        ] {
            assert!(!series.matches(word), "{word}");
        }

        let extras = Requirement::parse("Rocm_SDK[libraries,device-gfx1151]==10.1.0").unwrap();
        assert_eq!(extras.name, "rocm-sdk");
    }

    #[test]
    fn vendor_patterns_match_normalised_names() {
        let profiles = Profiles::parse(MINIMAL).unwrap();
        assert!(profiles.is_vendor_package("rocm"));
        assert!(profiles.is_vendor_package("rocm_sdk_core"));
        assert!(!profiles.is_vendor_package("rocm-bootstrap"));
        assert!(!profiles.is_vendor_package("numpy"));
    }

    #[test]
    fn a_profile_without_platforms_or_requirements_is_refused() {
        let no_platforms = MINIMAL
            .replace("linux = \"x86_64-manylinux_2_28\"\n", "")
            .replace("windows = \"x86_64-pc-windows-msvc\"\n", "");
        assert!(
            format!("{:#}", Profiles::parse(&no_platforms).unwrap_err())
                .contains("has no platforms")
        );
        let no_requirements = MINIMAL.replace(
            "requirements = [\"rocm[libraries]==10.1.0\", \"torch==2.13.*\"]",
            "requirements = []",
        );
        assert!(
            format!("{:#}", Profiles::parse(&no_requirements).unwrap_err())
                .contains("has no requirements")
        );
    }

    #[test]
    fn the_lock_directory_is_not_configurable() {
        // `deps lock` deletes from it, so a profile file must not be able to
        // point it at `runtimes/bin` or anywhere else.
        let text = MINIMAL.replace("[policy]\n", "[policy]\ndirectory = \"runtimes/bin\"\n");
        assert!(
            format!("{:#}", Profiles::parse(&text).unwrap_err())
                .contains("unknown field `directory`")
        );
    }

    #[test]
    fn a_file_without_profiles_is_refused() {
        let policy_only = &MINIMAL[..MINIMAL.find("[profile.p]").unwrap()];
        assert!(
            format!("{:#}", Profiles::parse(policy_only).unwrap_err())
                .contains("no [profile.<name>] tables")
        );
    }
}
