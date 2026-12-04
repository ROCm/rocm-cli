// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Drift guard for what `skills/rocm-doctor`'s Phase 0 says about the installers.
//!
//! Phase 0 tells an agent which script to run, where it installs, which variable
//! skips its PATH edit, which argument picks the channel and which hosts it
//! refuses. Each of those is a claim about `install.sh`, `install.ps1`, the
//! README or the remote bootstrap, and none of them is generated from those
//! files, so an installer change used to leave the skill quoting the old
//! behaviour until a user hit it. These tests read the Phase 0 section and hold
//! each claim to its source. The refusal itself is run, not only read:
//! `tests/install-sh/run.sh` drives `install.sh` with a macOS and an ARM target,
//! and `install_ps1_refuses_an_arm_host_before_it_writes_anything` below drives
//! `install.ps1` with an ARM64 host.
//!
//! What is read from `SKILL.md` (reword it only together with the test that
//! reads it; each test panics naming what it cannot find, and whitespace and
//! line wrapping do not matter): the section that starts at the heading
//! "### Phase 0" and runs to the next "### " heading, the two
//! `raw.githubusercontent.com` URLs in it, the install-folder spans
//! "`~/.local/bin`" and "`%USERPROFILE%\.local\bin`", every `ROCM_CLI_` variable
//! name in it, the channel words "release" and "nightly" with the command
//! "sh -s -- nightly", and the words "macOS" and "ARM".
//!
//! The README is held to the same URLs because it is where a user reads the
//! install command; `INSTALLER_URL` in `provision.rs` and the command in
//! `bootstrap.rs` are the copies `rocm remote` runs.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration-test crate: its helpers sit outside `#[test]` fns, and a failure must fail the test"
)]
#![allow(
    clippy::literal_string_with_formatting_args,
    reason = "the installer text these tests look for holds shell `${...}` expansions, which are not format arguments"
)]

use e2e_cucumber::flatten_whitespace;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const URL_PREFIX: &str = "https://raw.githubusercontent.com/ROCm/rocm-cli/main/";

/// Which installer a claim is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Installer {
    Sh,
    Ps1,
}

/// The `ROCM_CLI_` variables Phase 0 names and the installers that read each.
/// `install.sh` takes its channel as an argument and does not read
/// `ROCM_CLI_CHANNEL`, which is why the skill gives Linux `sh -s -- nightly`.
const ENV_CLAIMS: &[(&str, &[Installer])] = &[
    (
        "ROCM_CLI_UPDATE_SHELL_PATH",
        &[Installer::Sh, Installer::Ps1],
    ),
    ("ROCM_CLI_CHANNEL", &[Installer::Ps1]),
];

fn repo_text(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn skill_md() -> String {
    repo_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("skills")
            .join("rocm-doctor")
            .join("SKILL.md"),
    )
}

fn install_sh() -> String {
    repo_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("install.sh"),
    )
}

fn install_ps1_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("install.ps1")
}

fn install_ps1() -> String {
    repo_text(&install_ps1_path())
}

fn readme() -> String {
    repo_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("README.md"),
    )
}

fn provision_rs() -> String {
    repo_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("apps")
            .join("rocm")
            .join("src")
            .join("remote")
            .join("provision.rs"),
    )
}

fn bootstrap_rs() -> String {
    repo_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("apps")
            .join("rocm")
            .join("src")
            .join("remote")
            .join("bootstrap.rs"),
    )
}

/// Phase 0 of `SKILL.md`, whitespace-collapsed: from the "### Phase 0" heading
/// to the next "### " heading. Panics when either is missing, so a
/// renamed heading cannot turn these tests into no-ops.
fn phase_0(skill_md: &str) -> String {
    let flat = flatten_whitespace(skill_md);
    let start = flat
        .find("### Phase 0")
        .expect("SKILL.md no longer has a \"### Phase 0\" heading; these tests read that section");
    let rest = &flat[start + "### Phase 0".len()..];
    let end = rest
        .find("### ")
        .expect("SKILL.md has no heading after \"### Phase 0\"; the section has no end");
    rest[..end].to_string()
}

/// The one URL in `section` that ends in `file`. Panics unless there is exactly
/// one, and unless it sits under the repository's `main` branch.
fn skill_url(section: &str, file: &str) -> String {
    let urls: BTreeSet<&str> = section
        .split_whitespace()
        .filter(|word| word.starts_with("https://raw.githubusercontent.com/"))
        .filter(|word| word.ends_with(file))
        .collect();
    let mut it = urls.into_iter();
    let (Some(url), None) = (it.next(), it.next()) else {
        panic!("Phase 0 must name exactly one raw.githubusercontent.com URL ending in {file}");
    };
    assert_eq!(
        url,
        format!("{URL_PREFIX}{file}"),
        "Phase 0's {file} URL is not the repository's {file} on main"
    );
    url.to_string()
}

/// Every `ROCM_CLI_` variable name in `section`.
fn env_names(section: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut rest = section;
    while let Some(at) = rest.find("ROCM_CLI_") {
        let tail = &rest[at..];
        let len = tail
            .find(|c: char| !(c.is_ascii_uppercase() || c == '_'))
            .unwrap_or(tail.len());
        names.insert(tail[..len].to_string());
        rest = &tail[len..];
    }
    names
}

#[test]
fn phase_0_installer_commands_are_the_ones_the_readme_and_the_remote_copies_run() {
    let section = phase_0(&skill_md());
    let sh = skill_url(&section, "install.sh");
    let ps1 = skill_url(&section, "install.ps1");
    let sh_command = format!("curl -fsSL {sh} | sh");
    let ps1_command = format!("irm {ps1} | iex");
    assert!(
        section.contains(&sh_command) && section.contains(&ps1_command),
        "Phase 0 no longer shows `{sh_command}` and `{ps1_command}`"
    );
    let readme = readme();
    assert!(
        readme.contains(&sh_command),
        "README.md no longer shows `{sh_command}`, which Phase 0 gives the user"
    );
    assert!(
        readme.contains(&ps1_command),
        "README.md no longer shows `{ps1_command}`, which Phase 0 gives the user"
    );
    assert!(
        provision_rs().contains(&format!("INSTALLER_URL: &str = \"{sh}\";")),
        "`INSTALLER_URL` in provision.rs is not the install.sh URL Phase 0 names"
    );
    assert!(
        bootstrap_rs().contains(&sh_command),
        "bootstrap.rs no longer advises `{sh_command}`"
    );
}

#[test]
fn phase_0_default_install_folder_is_the_one_the_installers_use() {
    let section = phase_0(&skill_md());
    assert!(
        section.contains("`~/.local/bin`"),
        "Phase 0 no longer names the Linux install folder `~/.local/bin`"
    );
    assert!(
        section.contains("`%USERPROFILE%\\.local\\bin`"),
        "Phase 0 no longer names the Windows install folder `%USERPROFILE%\\.local\\bin`"
    );
    assert!(
        install_sh().contains("INSTALL_DIR=\"${ROCM_CLI_INSTALL_DIR:-${HOME}/.local/bin}\""),
        "install.sh no longer defaults to ~/.local/bin"
    );
    let ps1 = install_ps1();
    assert!(
        ps1.contains("Join-Path $homeDir \".local\\bin\"") && ps1.contains("$env:USERPROFILE"),
        "install.ps1 no longer defaults to %USERPROFILE%\\.local\\bin"
    );
}

#[test]
fn phase_0_variables_are_read_by_the_installers_it_says_read_them() {
    let section = phase_0(&skill_md());
    let named = env_names(&section);
    let claimed: BTreeSet<String> = ENV_CLAIMS.iter().map(|(n, _)| (*n).to_string()).collect();
    assert_eq!(
        named, claimed,
        "Phase 0 names a different set of ROCM_CLI_ variables than `ENV_CLAIMS` records: \
         add a new one there with the installers that read it, drop a removed one"
    );
    let (sh, ps1) = (install_sh(), install_ps1());
    for (name, readers) in ENV_CLAIMS {
        for reader in *readers {
            let (text, file) = match reader {
                Installer::Sh => (&sh, "install.sh"),
                Installer::Ps1 => (&ps1, "install.ps1"),
            };
            assert!(text.contains(name), "{file} no longer reads {name}");
        }
        if !readers.contains(&Installer::Sh) {
            assert!(
                !sh.contains(name),
                "install.sh now reads {name}: Phase 0 gives Linux a different spelling; \
                 update `ENV_CLAIMS` and Phase 0 together"
            );
        }
    }
}

#[test]
fn phase_0_channels_are_the_ones_the_installers_accept() {
    let section = phase_0(&skill_md());
    for needle in ["`release` channel", "sh -s -- nightly", "\"nightly\""] {
        assert!(
            section.contains(needle),
            "Phase 0 no longer says {needle:?} about the installer channel"
        );
    }
    let sh = install_sh();
    assert!(
        sh.contains("CHANNEL=\"${1:-release}\"") && sh.contains("nightly)"),
        "install.sh no longer takes the channel as its first argument, defaulting to release, \
         with a nightly arm"
    );
    let ps1 = install_ps1();
    assert!(
        ps1.contains("$Channel = \"release\"") && ps1.contains("\"nightly\" {"),
        "install.ps1 no longer defaults to release and handles nightly"
    );
}

#[test]
fn phase_0_refusal_of_other_hosts_is_in_both_installers() {
    let section = phase_0(&skill_md());
    for needle in ["no macOS build", "no ARM build"] {
        assert!(
            section.contains(needle),
            "Phase 0 no longer says {needle:?}; this test holds that claim to the installers"
        );
    }
    let sh = install_sh();
    assert!(
        sh.contains("fail \"unsupported OS: ${os}")
            && sh.contains("fail \"unsupported architecture: ${arch}"),
        "install.sh no longer refuses a non-Linux or non-x86_64 host"
    );
    assert!(
        install_ps1().contains("Fail \"unsupported architecture: $architecture"),
        "install.ps1 no longer refuses a host that is not AMD64"
    );
}

/// `install.ps1` has no OS check: it is a Windows script, and a PowerShell on
/// another OS has no `PROCESSOR_ARCHITECTURE`, which the architecture check
/// refuses. So an ARM64 host is the case that can be driven here, and it must
/// stop before the install folder is touched. Runs on the gate that has
/// `powershell.exe`.
#[cfg(windows)]
#[test]
fn install_ps1_refuses_an_arm_host_before_it_writes_anything() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let install_dir = scratch.path().join("bin");
    let output = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(install_ps1_path())
        .env("PROCESSOR_ARCHITECTURE", "ARM64")
        .env_remove("PROCESSOR_ARCHITEW6432")
        .env("ROCM_CLI_INSTALL_DIR", &install_dir)
        .output()
        .expect("run powershell.exe");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "install.ps1 accepted an ARM64 host:\n{stderr}"
    );
    assert!(
        stderr.contains("unsupported architecture: ARM64"),
        "the refusal did not say why:\n{stderr}"
    );
    assert!(
        !install_dir.exists(),
        "install.ps1 created {} before refusing the host",
        install_dir.display()
    );
}
