// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Black-box steps for `install_lifecycle.feature`, the release install lifecycle
//! (`@lifecycle`).
//!
//! These drive the real release surface end to end: `xtask package` to
//! build a signed bundle, the root installer (`install.sh` / `install.ps1`) to
//! verify and activate it, and the installed binaries for the smoke and
//! uninstall phases.
//!
//! A scenario's files live under its `E2eWorld` temp root, so teardown removes
//! them. The Windows user PATH, which `install.ps1`'s default install mutates, is
//! captured and restored by [`LifecycleState`]'s `Drop`, even when a step fails.

use e2e_cucumber::command_words as cmd;
use std::fmt::Write as _;
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};
use std::process::Command;

use cucumber::{given, then, when};

use crate::E2eWorld;
use crate::e2e::runtime_steps::canonical_without_verbatim;
use crate::e2e::tui_driver::{TuiSession, default_timeout};

/// Per-scenario release-lifecycle state. All paths are rooted in the scenario's
/// isolated temp dir; `Drop` restores the captured Windows user PATH.
#[derive(Debug, Default)]
pub struct LifecycleState {
    /// Distribution name (archive stem + bundle directory name).
    dist_name: String,
    /// Directory holding the bundle directory and archive (`<root>/dist`).
    dist_dir: PathBuf,
    /// Signing key paths.
    private_key: PathBuf,
    public_key: PathBuf,
    /// Where the installer places binaries (`<root>/install/bin`).
    install_dir: PathBuf,
    /// Isolated HOME for the installer's shell-profile writes (Linux).
    home_dir: PathBuf,
    /// Download base the installer fetches from (usually `file://<dist_dir>`).
    download_base: String,
    /// The most recent installer/CLI output captured for assertions.
    last_output: String,
    /// The most recent installed-binary exit code captured for assertions.
    last_rc: i32,
    /// A generated installer fixture with controlled pinned trust roots.
    installer_fixture: Option<PathBuf>,
    /// A captured Windows user PATH to restore on drop (Windows only).
    captured_user_path: Option<CapturedUserPath>,
    /// Isolated config/data/cache directories for installed-binary smoke tests.
    smoke_config: Option<PathBuf>,
    smoke_data: Option<PathBuf>,
    smoke_cache: Option<PathBuf>,
    /// The shell profile contents seeded before install, which uninstall must
    /// restore exactly.
    profile_before_install: Option<String>,
    /// A shell profile the installer is pointed at through
    /// `ROCM_CLI_SHELL_PROFILE`; `None` means the default `~/.bashrc`.
    custom_profile: Option<PathBuf>,
    /// Installer output captured straight off a pseudo-terminal, carriage
    /// returns and all. `last_output` cannot serve here: it comes from a piped
    /// `Command`, which the installer sees as a non-terminal and answers with
    /// plain lines, so the progress drawing this holds never appears in it.
    last_terminal_output: String,
    /// The same bytes after a terminal emulator has drawn them, one row per
    /// line. Wrapping is something the emulator does when a line overruns the
    /// margin, never something the writer puts in the byte stream, so a torn
    /// progress bar is only visible once the stream has been rendered. Raw
    /// bytes answer "how wide was each frame", this answers "what did the user
    /// end up looking at".
    last_terminal_screen: String,
    /// The pty width the last run used. Assertions read this rather than the
    /// `PTY_COLS` constant, so a scenario driving a different width is checked
    /// against the terminal it actually had instead of silently against 80.
    last_pty_cols: u16,
    /// The login shell (`$SHELL`) the installer is run under; `None` leaves the
    /// runner's own.
    login_shell: Option<String>,
    /// The fish config seeded before install, which uninstall must restore
    /// exactly.
    fish_config_before_install: Option<String>,
    /// What the installer is told about `ROCM_CLI_REQUIRE_SIGNATURE`.
    signature_requirement: SignatureRequirement,
    /// The directory `fake-gh` serves a pull request's CI builds from, and the
    /// directory holding the planted `gh`; set by the pull request scenarios.
    gh_stub_dir: Option<PathBuf>,
    /// Set by the scenario where the machine has no GitHub CLI, so the
    /// installer's `PATH` is built without one instead of with `fake-gh`.
    gh_missing: bool,
    /// Set when the install directory is already on the `PATH` of the terminal
    /// the installer is run from, as for a user who installed before.
    install_dir_on_terminal_path: bool,
    /// Set to a folder holding a different `rocm`, which the terminal's `PATH`
    /// lists before everything else, as for a user with an older install.
    other_rocm_dir: Option<PathBuf>,
    /// What the installed `rocm examine --verbose` printed with no folder
    /// override set. Kept apart from `last_output` so a scenario can hold it
    /// against what the installer printed.
    default_folders_report: String,
}

/// What a scenario's installer runs are told about `ROCM_CLI_REQUIRE_SIGNATURE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SignatureRequirement {
    /// Set to `1`, as every scenario but the default-trust ones runs.
    #[default]
    Required,
    /// Not set at all, as a user who never asked for a signature runs.
    Unset,
    /// Set to `0`, as a user who turned the requirement off runs.
    Off,
}

/// The Windows user `Path` exactly as the registry holds it: its value with
/// `%VARIABLES%` unexpanded, and its registry kind (`String` for `REG_SZ`,
/// `ExpandString` for `REG_EXPAND_SZ`), or `None` when there is no value.
#[derive(Debug, Clone)]
#[cfg_attr(not(windows), allow(dead_code))] // Only Windows has a user PATH to capture.
pub struct CapturedUserPath {
    kind: Option<String>,
    value: String,
}

/// The shell profile the installer writes its PATH lines to in this scenario.
fn shell_profile(st: &LifecycleState) -> PathBuf {
    st.custom_profile
        .clone()
        .unwrap_or_else(|| st.home_dir.join(".bashrc"))
}

impl Drop for LifecycleState {
    fn drop(&mut self) {
        // Restore the machine user PATH if a scenario mutated it, even on panic.
        #[cfg(windows)]
        if let Some(previous) = self.captured_user_path.take() {
            restore_user_path(&previous);
        }
        // A no-op reference on non-Windows so the field is always "used".
        let _ = &self.captured_user_path;
    }
}

// ── Shared helpers ─────────────────────────────────────────────────────

/// Absolute workspace root, derived from this crate's manifest dir
/// (`<root>/tests/e2e-cucumber`).
fn workspace_root() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR")))
        .join("../..")
        .canonicalize()
        .expect("failed to resolve workspace root")
}

/// The isolated temp root for this scenario.
fn root(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf()
}

/// Mutable access to the scenario's lifecycle state, panicking with a clear
/// message if a step ran out of order without initializing it.
const fn state_mut(world: &mut E2eWorld) -> &mut LifecycleState {
    world
        .lifecycle
        .as_mut()
        .expect("lifecycle state not initialized; a Given step must run first")
}

const fn state(world: &E2eWorld) -> &LifecycleState {
    world
        .lifecycle
        .as_ref()
        .expect("lifecycle state not initialized; a Given step must run first")
}

/// The archive file name for the current platform.
fn archive_name(dist_name: &str) -> String {
    if cfg!(windows) {
        format!("{dist_name}.zip")
    } else {
        format!("{dist_name}.tar.gz")
    }
}

/// Build a command that runs the `xtask` release tool, ready for its subcommand
/// arguments to be appended.
///
/// Prefers the already-built `xtask` executable the harness exports via
/// `ROCM_XTASK_BINARY` (see `xtask::e2e`), running it directly. Re-entering cargo
/// from inside the test (`cargo xtask …`) triggers a rebuild of `xtask`, and on
/// Windows cargo cannot replace `xtask.exe` while it is still running as the
/// harness — it fails with "Access is denied", breaking every scenario. Running
/// the prebuilt binary needs no rebuild and takes no such lock. Falls back to
/// `cargo xtask` for standalone local runs where no harness set the path (there
/// no `xtask` process is running, so the rebuild is safe).
fn xtask_command() -> Command {
    if let Some(bin) = std::env::var_os("ROCM_XTASK_BINARY") {
        Command::new(bin)
    } else {
        let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
        cmd.arg("xtask");
        cmd
    }
}

/// Run `xtask package <dist> <dist_dir>` from the workspace root, with the
/// given signing environment, and return combined stdout+stderr.
fn run_package(world: &E2eWorld, sign_env: &[(&str, String)]) -> (String, bool) {
    let st = state(world);
    let mut cmd = xtask_command();
    cmd.args(["package", &st.dist_name])
        .arg(&st.dist_dir)
        .current_dir(workspace_root());
    // Point packaging at the already-built release binaries so a scenario does
    // not rebuild them; the harness's `cargo xtask e2e` built them first.
    cmd.env("ROCM_BIN_DIR", release_bin_dir());
    cmd.env("ROCM_CLI_REQUIRE_SIGNATURE", "1");
    for (key, value) in sign_env {
        cmd.env(key, value);
    }
    let output = cmd.output().expect("failed to run xtask package");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (combined, output.status.success())
}

/// Directory holding the built release binaries the harness produced. Derived
/// from the `rocm` binary path the harness exports via `ROCM_CLI_BINARY`, so
/// packaging bundles exactly the binaries under test.
fn release_bin_dir() -> PathBuf {
    let binary = crate::rocm_binary();
    let rocmd = std::env::var_os("ROCM_CLI_ROCMD_BINARY").map(PathBuf::from);
    e2e_cucumber::lifecycle_binary_dir(
        Path::new(&binary),
        rocmd.as_deref(),
        &workspace_root().join("target/release"),
    )
    .expect("lifecycle packaging requires matching rocm and rocmd binaries")
}

/// Run the platform installer (`install.sh` / `install.ps1`) with the given
/// extra environment, returning combined output and success.
fn run_installer(
    world: &E2eWorld,
    install_dir: &Path,
    download_base: &str,
    public_key_env: &[(&str, String)],
    extra_env: &[(&str, String)],
) -> (String, bool) {
    run_installer_on_channel(
        world,
        "release",
        install_dir,
        download_base,
        public_key_env,
        extra_env,
    )
}

/// [`run_installer`] with the channel argument the installer is given: `release`
/// or a release tag naming a specific version.
fn run_installer_on_channel(
    world: &E2eWorld,
    channel: &str,
    install_dir: &Path,
    download_base: &str,
    public_key_env: &[(&str, String)],
    extra_env: &[(&str, String)],
) -> (String, bool) {
    let root = workspace_root();
    let cmd = installer_command(&root, channel);
    run_installer_command(
        world,
        cmd,
        &root,
        install_dir,
        download_base,
        public_key_env,
        extra_env,
    )
}

fn run_installer_command(
    world: &E2eWorld,
    mut cmd: Command,
    current_dir: &Path,
    install_dir: &Path,
    download_base: &str,
    public_key_env: &[(&str, String)],
    extra_env: &[(&str, String)],
) -> (String, bool) {
    let st = state(world);
    cmd.current_dir(current_dir);
    cmd.env("ROCM_CLI_DOWNLOAD_BASE", download_base);
    cmd.env("ROCM_CLI_INSTALL_DIR", install_dir);
    match st.signature_requirement {
        SignatureRequirement::Required => {
            cmd.env("ROCM_CLI_REQUIRE_SIGNATURE", "1");
        }
        // Also drops one inherited from the runner, so the install sees the
        // variable genuinely unset.
        SignatureRequirement::Unset => {
            cmd.env_remove("ROCM_CLI_REQUIRE_SIGNATURE");
        }
        SignatureRequirement::Off => {
            cmd.env("ROCM_CLI_REQUIRE_SIGNATURE", "0");
        }
    }
    // Isolate the installer's HOME so shell-profile writes and the seeded
    // ~/.rocm/config.json land in the scenario's tree, never the real home.
    cmd.env("HOME", &st.home_dir);
    // fish's config lives under $XDG_CONFIG_HOME when that is set, which would
    // point the installer's fish setup at the runner's real config.
    cmd.env_remove("XDG_CONFIG_HOME");
    // The installer takes a key from these in preference to its pinned ones, so
    // one inherited from the runner would stand in for the pinned key on every
    // path that supplies none. The child sees only the key the step passes.
    cmd.env_remove("ROCM_CLI_SIGNING_PUBLIC_KEY_PATH");
    cmd.env_remove("ROCM_CLI_SIGNING_PUBLIC_KEY_PEM");
    for (key, value) in public_key_env {
        cmd.env(key, value);
    }
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    let output = cmd.output().expect("failed to run the installer");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (combined, output.status.success())
}

/// Build the platform-appropriate installer command for `channel`
/// (`sh install.sh <channel>` on Unix; `pwsh -File install.ps1 <channel>` on
/// Windows).
#[cfg(not(windows))]
fn installer_command(root: &Path, channel: &str) -> Command {
    let mut cmd = Command::new("sh");
    cmd.arg(root.join("install.sh")).arg(channel);
    cmd
}

#[cfg(windows)]
fn installer_command(root: &Path, channel: &str) -> Command {
    powershell_command(&root.join("install.ps1"), channel)
}

#[cfg(windows)]
fn powershell_installer_command(installer: &Path) -> Command {
    powershell_command(installer, "release")
}

#[cfg(windows)]
fn powershell_command(installer: &Path, channel: &str) -> Command {
    // Prefer pwsh; fall back to Windows PowerShell.
    let shell = if which_ok("pwsh") {
        "pwsh"
    } else {
        "powershell"
    };
    let mut cmd = Command::new(shell);
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(installer)
        .arg(channel);
    cmd
}

#[cfg(windows)]
fn which_ok(name: &str) -> bool {
    Command::new(name)
        .arg("-NoProfile")
        .arg("-Command")
        .arg("exit 0")
        .status()
        .is_ok_and(|s| s.success())
}

/// The current Windows user PATH (registry `HKCU\Environment\Path`), with
/// any `%VARIABLES%` expanded, for checking which folders it names.
#[cfg(windows)]
fn capture_user_path() -> String {
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "[Environment]::GetEnvironmentVariable('Path','User')",
        ])
        .output();
    output
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// Write a value to the real Windows user PATH (`HKCU\Environment\Path`) via
/// PowerShell's `[Environment]::SetEnvironmentVariable`, the same call
/// `install.ps1` makes. The value travels through the child's own environment
/// (`$env:...`), never interpolated into the script string, so this helper --
/// unlike the `rocm fix fix-6-path` write it is used to stage around -- has no
/// quoting exposure of its own.
///
/// Only for staging a known test value. Putting the runner's real PATH back is
/// [`restore_user_path`]'s job, which goes through the registry directly to
/// keep the value's original `REG_EXPAND_SZ`/`REG_SZ` kind.
#[cfg(windows)]
fn write_user_path(value: &str) -> std::io::Result<std::process::ExitStatus> {
    let script = "[Environment]::SetEnvironmentVariable('Path', $env:ROCM_E2E_NEW_PATH, 'User')";
    Command::new("powershell")
        .args(["-NoProfile", "-Command", script])
        .env("ROCM_E2E_NEW_PATH", value)
        .status()
}

/// The Windows user PATH as the registry stores it, so it can be put back
/// exactly: `[Environment]` would expand its `%VARIABLES%` on the way out and
/// write it back as `REG_SZ`.
#[cfg(windows)]
fn capture_raw_user_path() -> CapturedUserPath {
    // UTF-8 out, so a folder name outside the console code page survives the
    // round trip back into the registry.
    let script = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; \
        $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment'); \
        if ($null -ne $key -and $key.GetValueNames() -contains 'Path') { \
            $key.GetValueKind('Path').ToString(); \
            $key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames) \
        } else { 'Missing' }";
    let output = Command::new("powershell")
        .args(["-NoProfile", "-Command", script])
        .output()
        .expect("failed to run PowerShell to read the user PATH");
    assert!(
        output.status.success(),
        "failed to read the user PATH: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let (kind, value) = stdout.split_once('\n').unwrap_or((&stdout, ""));
    let kind = kind.trim();
    CapturedUserPath {
        kind: (kind != "Missing").then(|| kind.to_owned()),
        value: value.trim_end_matches(['\r', '\n']).to_owned(),
    }
}

/// Restore the Windows user PATH to a previously captured value and kind.
///
/// Runs during `Drop`, so it must not panic; a failed restore is loud on stderr
/// instead, because a botched restore leaves the runner's real user PATH
/// polluted with the test's temp install dir and that must be diagnosable.
#[cfg(windows)]
fn restore_user_path(previous: &CapturedUserPath) {
    let script = "$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true); \
        if ($env:ROCM_E2E_PREV_KIND -eq 'Missing') { $key.DeleteValue('Path', $false) } \
        else { \
            $value = if ($null -eq $env:ROCM_E2E_PREV_PATH) { '' } else { $env:ROCM_E2E_PREV_PATH }; \
            $key.SetValue('Path', $value, [Microsoft.Win32.RegistryValueKind]$env:ROCM_E2E_PREV_KIND) \
        }; \
        $key.Close()";
    let status = Command::new("powershell")
        .args(["-NoProfile", "-Command", script])
        .env("ROCM_E2E_PREV_PATH", &previous.value)
        .env(
            "ROCM_E2E_PREV_KIND",
            previous.kind.as_deref().unwrap_or("Missing"),
        )
        .status();
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => eprintln!(
            "warning: failed to restore Windows user PATH (exit {status}); the runner PATH may still reference the test install dir"
        ),
        Err(error) => eprintln!(
            "warning: could not run PowerShell to restore Windows user PATH ({error}); the runner PATH may still reference the test install dir"
        ),
    }
}

/// Stage a known value on the real Windows user PATH for a scenario outside
/// this module (`diagnose_steps`'s `fix-6-path` coverage), capturing the real
/// value first so [`LifecycleState`]'s `Drop` restores it afterward -- the
/// same guarantee this module's own `install.ps1` scenarios get.
///
/// Panics on failure, unlike [`restore_user_path`]'s warn-and-continue: this
/// runs during setup, not teardown, and a silently failed stage would run the
/// rest of the scenario against an unknown real PATH value instead of the one
/// it asked for.
#[cfg(windows)]
pub(crate) fn stage_user_path_for_test(world: &mut crate::E2eWorld, value: &str) {
    let state = world.lifecycle.get_or_insert_with(LifecycleState::default);
    if state.captured_user_path.is_none() {
        state.captured_user_path = Some(capture_raw_user_path());
    }
    let status =
        write_user_path(value).expect("failed to run PowerShell to stage the test User PATH");
    assert!(
        status.success(),
        "failed to stage the test User PATH (exit {status})"
    );
}

/// Off Windows there is no User-scope PATH to stage, and the only caller's
/// scenario is `@requires-os:windows` so it resolves to skip; the stub exists
/// purely so `diagnose_steps` compiles on every platform.
#[cfg(not(windows))]
// Platform stub. The `cfg` sibling calls non-const code, so making only this
// arm `const` would give the two platforms different signatures and push
// `missing_const_for_fn` onto every caller in turn.
#[allow(clippy::missing_const_for_fn)]
pub(crate) fn stage_user_path_for_test(world: &mut crate::E2eWorld, _value: &str) {
    let _ = world;
}

/// Read back the real Windows user PATH. Exposed for `diagnose_steps`'s
/// `fix-6-path` coverage, which asserts the state a real write left behind,
/// not just the CLI's own report of it.
#[cfg(windows)]
pub(crate) fn read_user_path_for_test() -> String {
    capture_user_path()
}

/// Off Windows there is no User-scope PATH to read back; see
/// [`stage_user_path_for_test`]'s stub for why this arm exists at all.
#[cfg(not(windows))]
// Platform stub. The `cfg` sibling calls non-const code, so making only this
// arm `const` would give the two platforms different signatures and push
// `missing_const_for_fn` onto every caller in turn.
#[allow(clippy::missing_const_for_fn)]
pub(crate) fn read_user_path_for_test() -> String {
    String::new()
}

/// The real (non-isolated) user rocm state dir, `~/.rocm`, if a home dir is
/// resolvable. Used only for the negative isolation assertion: the installed
/// binary under isolated `ROCM_CLI_*_DIR` env must never read this.
fn real_user_rocm_dir() -> Option<PathBuf> {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })?;
    let home = PathBuf::from(home);
    if home.as_os_str().is_empty() {
        return None;
    }
    Some(home.join(".rocm"))
}

/// The installer's per-user config file under the isolated HOME.
fn installed_config_file(world: &E2eWorld) -> PathBuf {
    state(world).home_dir.join(".rocm").join("config.json")
}

/// The installed binary's platform file name.
fn installed_binary(install_dir: &Path, name: &str) -> PathBuf {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    install_dir.join(file)
}

/// Assert a path exists.
fn assert_exists(path: &Path) {
    assert!(path.exists(), "expected path to exist: {}", path.display());
}

/// Assert a path does not exist.
fn assert_missing(path: &Path) {
    assert!(
        !path.exists(),
        "expected path to be removed: {}",
        path.display()
    );
}

/// Assert a path is gone within a few seconds. On Windows the running `rocm.exe`
/// may only be deleted as the uninstalling process exits.
async fn assert_missing_soon(path: &Path) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while path.exists() && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    assert_missing(path);
}

// ── Given: setup ───────────────────────────────────────────────────────

#[given("a freshly built release tree")]
async fn given_release_tree(world: &mut E2eWorld) {
    // The harness already built the release `rocm`/`rocmd` (see `cargo xtask
    // e2e`); confirm they are present so a packaging failure is diagnosable.
    let bin_dir = release_bin_dir();
    for name in ["rocm", "rocmd"] {
        let path = installed_binary(&bin_dir, name);
        assert!(
            path.exists(),
            "release binary missing: {} (build with `cargo build --release -p rocm -p rocmd`)",
            path.display()
        );
    }

    let root = root(world);
    let dist_name = if cfg!(windows) {
        "rocm-cli-windows-amd64"
    } else {
        "rocm-cli-linux-amd64"
    }
    .to_string();
    let dist_dir = root.join("dist");
    let home_dir = root.join("home");
    std::fs::create_dir_all(&home_dir).expect("failed to create isolated HOME");

    world.lifecycle = Some(LifecycleState {
        dist_name,
        dist_dir,
        private_key: PathBuf::new(),
        public_key: PathBuf::new(),
        install_dir: root.join("install").join("bin"),
        home_dir,
        download_base: String::new(),
        last_output: String::new(),
        last_rc: 0,
        installer_fixture: None,
        captured_user_path: None,
        smoke_config: None,
        smoke_data: None,
        smoke_cache: None,
        profile_before_install: None,
        custom_profile: None,
        last_terminal_output: String::new(),
        last_terminal_screen: String::new(),
        last_pty_cols: 0,
        login_shell: None,
        fish_config_before_install: None,
        signature_requirement: SignatureRequirement::Required,
        gh_stub_dir: None,
        gh_missing: false,
        install_dir_on_terminal_path: false,
        other_rocm_dir: None,
        default_folders_report: String::new(),
    });
}

#[given("a generated signing keypair")]
async fn given_keypair(world: &mut E2eWorld) {
    let root = root(world);
    let private_key = root.join("signing-private.pem");
    let public_key = root.join("signing-public.pem");
    let status = xtask_command()
        .args(["keygen"])
        .arg("--private-out")
        .arg(&private_key)
        .arg("--public-out")
        .arg(&public_key)
        .current_dir(workspace_root())
        .status()
        .expect("failed to run xtask keygen");
    assert!(status.success(), "keygen failed");
    let st = state_mut(world);
    st.private_key = private_key;
    st.public_key = public_key;
}

#[given("a signed bundle installed with the shell profile updated")]
async fn given_installed_shell_profile(world: &mut E2eWorld) {
    package_with_key_file(world).await;
    install_with_key_file_shell_profile(world).await;
}

#[given("a signed bundle installed with the public key file")]
async fn given_installed_key_file(world: &mut E2eWorld) {
    package_with_key_file(world).await;
    install_with_key_file(world).await;
}

#[given("the installed binary has isolated XDG directories with state")]
async fn given_isolated_xdg(world: &mut E2eWorld) {
    seed_isolated_dirs(world);
}

#[given("the installed binary has isolated directories with state")]
async fn given_isolated_dirs(world: &mut E2eWorld) {
    seed_isolated_dirs(world);
}

#[given("the shell profile already holds the user's own settings")]
async fn given_profile_user_settings(world: &mut E2eWorld) {
    let profile = shell_profile(state(world));
    if let Some(dir) = profile.parent() {
        std::fs::create_dir_all(dir).expect("failed to create the shell profile's folder");
    }
    let contents = "# the user's own settings\nexport ROCM_E2E_USER_SETTING=1\n".to_owned();
    std::fs::write(&profile, &contents).expect("failed to seed the shell profile");
    state_mut(world).profile_before_install = Some(contents);
}

/// The fish config the installer writes its PATH block to in this scenario.
fn fish_config(st: &LifecycleState) -> PathBuf {
    st.home_dir.join(".config").join("fish").join("config.fish")
}

/// The completion file the installer writes for fish in this scenario.
fn fish_completions(st: &LifecycleState) -> PathBuf {
    st.home_dir
        .join(".config")
        .join("fish")
        .join("completions")
        .join("rocm.fish")
}

#[given("fish is set up with its own settings")]
async fn given_fish_configured(world: &mut E2eWorld) {
    // A config directory is enough for the installer to treat fish as installed,
    // so the scenario does not depend on the runner having the fish binary.
    let config = fish_config(state(world));
    std::fs::create_dir_all(config.parent().expect("fish config has a folder"))
        .expect("failed to create the fish config folder");
    let contents = "# the user's own fish settings\nset -gx ROCM_E2E_USER_SETTING 1\n".to_owned();
    std::fs::write(&config, &contents).expect("failed to seed the fish config");
    state_mut(world).fish_config_before_install = Some(contents);
}

#[given("the shell profile cannot be created")]
async fn given_profile_cannot_be_created(world: &mut E2eWorld) {
    // The profile's folder is a file, so the installer cannot create it, as
    // for a profile on a read-only or missing mount. This holds as root too.
    let st = state_mut(world);
    let blocker = st.home_dir.join("blocker");
    std::fs::write(&blocker, "a file where a folder is needed\n")
        .expect("failed to create the blocking file");
    st.custom_profile = Some(blocker.join("profile"));
}

#[given("the install directory is already on the terminal's PATH")]
async fn given_install_dir_on_terminal_path(world: &mut E2eWorld) {
    state_mut(world).install_dir_on_terminal_path = true;
}

#[given("another rocm comes first on the terminal's PATH")]
async fn given_other_rocm_first(world: &mut E2eWorld) {
    let st = state_mut(world);
    let dir = st.home_dir.join("other-rocm-bin");
    std::fs::create_dir_all(&dir).expect("failed to create the other rocm's folder");
    let other = dir.join("rocm");
    std::fs::write(&other, "#!/bin/sh\necho another rocm\n")
        .expect("failed to write the other rocm");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&other, std::fs::Permissions::from_mode(0o755))
            .expect("failed to make the other rocm executable");
    }
    st.other_rocm_dir = Some(dir);
}

#[given("the login shell is bash")]
async fn given_login_shell_bash(world: &mut E2eWorld) {
    state_mut(world).login_shell = Some("/bin/bash".to_owned());
}

#[given("the user has not asked the installer to require a signature")]
async fn given_signature_requirement_unset(world: &mut E2eWorld) {
    state_mut(world).signature_requirement = SignatureRequirement::Unset;
}

#[given("the user has turned the installer's signature requirement off")]
async fn given_signature_requirement_off(world: &mut E2eWorld) {
    state_mut(world).signature_requirement = SignatureRequirement::Off;
}

#[given("a signed bundle installed updating the user PATH")]
async fn given_installed_updating_user_path(world: &mut E2eWorld) {
    package_with_key_file(world).await;
    when_install_update_user_path(world).await;
    then_user_path_updated(world).await;
}

#[given("the installer writes its PATH lines to a shell profile the user chose")]
async fn given_custom_profile(world: &mut E2eWorld) {
    // Outside every profile `install.sh` picks by shell, so only the installer's
    // record can tell uninstall where the lines went.
    let st = state_mut(world);
    st.custom_profile = Some(st.home_dir.join("dotfiles").join("rocm-path.sh"));
}

#[given("the install directory is reached through a link")]
async fn given_linked_install_dir(world: &mut E2eWorld) {
    #[cfg(unix)]
    {
        // The installer spells the folder through the link in the profile, but
        // the installed binary sees its folder resolved, so only the
        // installer's record of that spelling lets uninstall match the block.
        let root = root(world);
        let target = root.join("install-target");
        std::fs::create_dir_all(&target).expect("failed to create the install target");
        let link = root.join("install-link");
        std::os::unix::fs::symlink(&target, &link).expect("failed to link the install folder");
        state_mut(world).install_dir = link.join("bin");
    }
    #[cfg(not(unix))]
    {
        let _ = world;
    }
}

#[given("another program is installed in the install directory")]
async fn given_other_program(world: &mut E2eWorld) {
    let install_dir = state(world).install_dir.clone();
    std::fs::write(install_dir.join("other-tool"), "#!/bin/sh\n")
        .expect("failed to seed another program");
}

#[given("the user PATH is captured for restoration")]
async fn given_capture_user_path(world: &mut E2eWorld) {
    #[cfg(windows)]
    {
        state_mut(world).captured_user_path = Some(capture_raw_user_path());
    }
    #[cfg(not(windows))]
    {
        let _ = world;
    }
}

/// Seed isolated config/data/cache dirs with a marker so the installed-binary
/// smoke can prove the CLI reads only them, not the real user state.
fn seed_isolated_dirs(world: &mut E2eWorld) {
    // Inside the isolated HOME, where ROCm CLI's folders normally live: a
    // folder beside HOME counts as another user's home to `rocm uninstall`,
    // which refuses it whatever it holds.
    let home = state(world).home_dir.clone();
    let config = home.join("smoke-config");
    let data = home.join("smoke-data");
    let cache = home.join("smoke-cache");
    for dir in [&config, &data, &cache] {
        std::fs::create_dir_all(dir).expect("failed to create isolated smoke dir");
        std::fs::write(dir.join("state-marker"), "seeded by the scenario\n")
            .expect("failed to seed isolated smoke state");
    }
    let st = state_mut(world);
    st.smoke_config = Some(config);
    st.smoke_data = Some(data);
    st.smoke_cache = Some(cache);
}

// ── When: package ──────────────────────────────────────────────────────

async fn package_with_key_file(world: &mut E2eWorld) {
    let st = state(world);
    let sign_env = [(
        "ROCM_CLI_SIGNING_PRIVATE_KEY_PATH",
        st.private_key.to_string_lossy().into_owned(),
    )];
    let (out, ok) = run_package(world, &sign_env);
    assert!(ok, "packaging with key file failed:\n{out}");
    finalize_package(world);
}

#[when("the release is packaged and signed with the private key file")]
async fn when_package_key_file(world: &mut E2eWorld) {
    package_with_key_file(world).await;
}

#[when("the release is packaged and signed with the private key PEM")]
async fn when_package_pem(world: &mut E2eWorld) {
    let st = state(world);
    let pem = std::fs::read_to_string(&st.private_key).expect("failed to read private key");
    let sign_env = [("ROCM_CLI_SIGNING_PRIVATE_KEY_PEM", pem)];
    let (out, ok) = run_package(world, &sign_env);
    assert!(ok, "packaging with PEM failed:\n{out}");
    finalize_package(world);
}

/// Record the default `file://` download base after a successful package, and
/// assert the archive and its sidecars exist.
fn finalize_package(world: &mut E2eWorld) {
    let st = state_mut(world);
    let archive = st.dist_dir.join(archive_name(&st.dist_name));
    assert!(
        archive.exists(),
        "packaged archive missing: {}",
        archive.display()
    );
    assert!(
        archive.with_extension("").exists() || archive.exists(),
        "archive missing"
    );
    let sig = with_suffix(&archive, ".sig");
    assert!(sig.exists(), "signature sidecar missing: {}", sig.display());
    let sha = with_suffix(&archive, ".sha256");
    assert!(sha.exists(), "checksum sidecar missing: {}", sha.display());
    st.download_base = file_url(&st.dist_dir);
}

/// Append a suffix to a path's file name (e.g. `.sig`, `.sha256`).
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

/// A `file://` URL for a directory the installer downloads from.
fn file_url(dir: &Path) -> String {
    // The installer accepts a directory `file://` base and appends the archive
    // name. On Unix this is `file://<abs>`; keep it simple and absolute.
    format!("file://{}", dir.display())
}

// ── When: tamper ───────────────────────────────────────────────────────

#[when("the bundle checksum sidecar is corrupted")]
async fn when_corrupt_checksum(world: &mut E2eWorld) {
    let st = state(world);
    let archive = st.dist_dir.join(archive_name(&st.dist_name));
    let sha = with_suffix(&archive, ".sha256");
    let bad = format!("{}  {}\n", "0".repeat(64), archive_name(&st.dist_name));
    std::fs::write(&sha, bad).expect("failed to corrupt checksum sidecar");
}

#[when("the bundle signature sidecar is corrupted")]
async fn when_corrupt_signature(world: &mut E2eWorld) {
    let st = state(world);
    let archive = st.dist_dir.join(archive_name(&st.dist_name));
    let sig = with_suffix(&archive, ".sig");
    std::fs::write(&sig, b"not a real signature\n").expect("failed to corrupt signature sidecar");
}

#[when("the bundle signature sidecar is removed")]
async fn when_remove_signature(world: &mut E2eWorld) {
    let st = state(world);
    let archive = st.dist_dir.join(archive_name(&st.dist_name));
    let sig = with_suffix(&archive, ".sig");
    std::fs::remove_file(&sig).expect("failed to remove signature sidecar");
}

// ── When: install ──────────────────────────────────────────────────────

async fn install_with_key_file(world: &mut E2eWorld) {
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        st.public_key.to_string_lossy().into_owned(),
    )];
    let no_path = [("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string())];
    let (out, _ok) = run_installer(world, &install_dir, &download_base, &key_env, &no_path);
    state_mut(world).last_output = out;
}

/// The `PATH` of a terminal that already finds the installed binaries: the
/// runner's own `PATH` with `install_dir` in front.
fn terminal_path_with(install_dir: &Path) -> String {
    let current = std::env::var_os("PATH").unwrap_or_default();
    let entries = std::iter::once(install_dir.to_path_buf()).chain(std::env::split_paths(&current));
    std::env::join_paths(entries)
        .expect("the install directory cannot be put on a PATH")
        .to_string_lossy()
        .into_owned()
}

/// The `PATH` the terminal the installer runs from has when a scenario says
/// something about it: another `rocm`'s folder first, then the install
/// directory, each only when the scenario set it, then the runner's own `PATH`.
/// `None` when the scenario says nothing, so the installer keeps the runner's.
fn terminal_path_for(st: &LifecycleState) -> Option<String> {
    if st.other_rocm_dir.is_none() && !st.install_dir_on_terminal_path {
        return None;
    }
    let current = std::env::var_os("PATH").unwrap_or_default();
    let entries = st
        .other_rocm_dir
        .iter()
        .cloned()
        .chain(
            st.install_dir_on_terminal_path
                .then(|| st.install_dir.clone()),
        )
        .chain(std::env::split_paths(&current));
    Some(
        std::env::join_paths(entries)
            .expect("the terminal's PATH cannot be built")
            .to_string_lossy()
            .into_owned(),
    )
}

async fn install_with_key_file_shell_profile(world: &mut E2eWorld) {
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        st.public_key.to_string_lossy().into_owned(),
    )];
    let mut shell_on = vec![("ROCM_CLI_UPDATE_SHELL_PATH", "1".to_string())];
    if let Some(shell) = &st.login_shell {
        shell_on.push(("SHELL", shell.clone()));
    }
    if let Some(profile) = &st.custom_profile {
        shell_on.push((
            "ROCM_CLI_SHELL_PROFILE",
            profile.to_string_lossy().into_owned(),
        ));
    }
    if let Some(path) = terminal_path_for(st) {
        shell_on.push(("PATH", path));
    }
    let (out, _ok) = run_installer(world, &install_dir, &download_base, &key_env, &shell_on);
    state_mut(world).last_output = out;
}

#[when("the signed bundle is installed with the public key file and NO_COLOR set")]
async fn when_install_key_file_no_color(world: &mut E2eWorld) {
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        st.public_key.to_string_lossy().into_owned(),
    )];
    let extra = [
        ("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string()),
        ("NO_COLOR", "1".to_string()),
    ];
    let (out, _ok) = run_installer(world, &install_dir, &download_base, &key_env, &extra);
    state_mut(world).last_output = out;
}

const MALFORMED_PUBLIC_KEY: &str =
    "-----BEGIN PUBLIC KEY-----\nnot-valid-base64\n-----END PUBLIC KEY-----";

fn write_pinned_key_installer_fixture(world: &mut E2eWorld, current_key: &str, next_key: &str) {
    let source_path = workspace_root().join("install.ps1");
    let source = std::fs::read_to_string(&source_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", source_path.display()));
    let fixture =
        e2e_cucumber::installer_fixture::with_pinned_release_keys(&source, current_key, next_key)
            .unwrap_or_else(|e| panic!("failed to generate pinned-key installer fixture: {e}"));
    let fixture_path = root(world).join("install-pinned-keys.ps1");
    std::fs::write(&fixture_path, fixture)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", fixture_path.display()));
    state_mut(world).installer_fixture = Some(fixture_path);
}

#[when("an installer fixture has a malformed current key and the generated public key next")]
async fn when_fixture_has_valid_rotation_key(world: &mut E2eWorld) {
    let public_key = std::fs::read_to_string(&state(world).public_key)
        .expect("failed to read generated public key");
    write_pinned_key_installer_fixture(world, MALFORMED_PUBLIC_KEY, &public_key);
}

/// A committed canonical release public key: well-formed, and not the key a
/// scenario generates, so a fixture holding it exercises the "valid key that
/// does not match" path rather than the malformed-key path.
fn committed_release_key(file: &str) -> String {
    let path = workspace_root().join("docs/keys").join(file);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

#[when(
    "an installer fixture has the committed current release key and the generated public key next"
)]
async fn when_fixture_has_well_formed_current_and_generated_next(world: &mut E2eWorld) {
    let public_key = std::fs::read_to_string(&state(world).public_key)
        .expect("failed to read generated public key");
    let current = committed_release_key("rocm-cli-release-current-public.pem");
    write_pinned_key_installer_fixture(world, &current, &public_key);
}

#[when("an installer fixture has the committed current and next release keys")]
async fn when_fixture_has_only_committed_keys(world: &mut E2eWorld) {
    let current = committed_release_key("rocm-cli-release-current-public.pem");
    let next = committed_release_key("rocm-cli-release-next-public.pem");
    write_pinned_key_installer_fixture(world, &current, &next);
}

#[when("an installer fixture has malformed current and next keys")]
async fn when_fixture_has_all_malformed_keys(world: &mut E2eWorld) {
    write_pinned_key_installer_fixture(world, MALFORMED_PUBLIC_KEY, MALFORMED_PUBLIC_KEY);
}

#[when("the signed bundle is installed through the pinned-key fixture")]
async fn when_install_pinned_key_fixture(world: &mut E2eWorld) {
    #[cfg(windows)]
    {
        let st = state(world);
        let fixture = st
            .installer_fixture
            .as_ref()
            .expect("pinned-key installer fixture was not generated")
            .clone();
        let install_dir = st.install_dir.clone();
        let download_base = st.download_base.clone();
        let no_path = [("ROCM_CLI_UPDATE_USER_PATH", "0".to_string())];
        let cmd = powershell_installer_command(&fixture);
        let (out, _ok) = run_installer_command(
            world,
            cmd,
            &workspace_root(),
            &install_dir,
            &download_base,
            &[],
            &no_path,
        );
        state_mut(world).last_output = out;
    }
    #[cfg(not(windows))]
    {
        let _ = world;
        panic!("the pinned-key installer fixture is Windows-only");
    }
}

#[when("the signed bundle is installed with the public key file")]
async fn when_install_key_file(world: &mut E2eWorld) {
    install_with_key_file(world).await;
}

#[when("the signed bundle is installed with the public key file updating the shell profile")]
async fn when_install_key_file_shell(world: &mut E2eWorld) {
    install_with_key_file_shell_profile(world).await;
}

#[when("the signed bundle is reinstalled with the public key file")]
async fn when_reinstall_key_file(world: &mut E2eWorld) {
    install_with_key_file(world).await;
}

#[when("the signed bundle is installed with the public key file and openssl removed from PATH")]
async fn when_install_no_openssl(world: &mut E2eWorld) {
    // Prove the installer verifies with native crypto: run the install with every
    // PATH entry that contains an `openssl` executable stripped out, so the
    // installer cannot shell out to openssl. Non-Windows hosts skip the openssl
    // scrubbing behaviour (this scenario is @requires-os:windows).
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        st.public_key.to_string_lossy().into_owned(),
    )];
    let scrubbed = path_without_openssl();
    let extra = [
        ("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string()),
        ("PATH", scrubbed),
    ];
    let (out, _ok) = run_installer(world, &install_dir, &download_base, &key_env, &extra);
    state_mut(world).last_output = out;
}

/// The current `PATH` with every directory that contains an `openssl` executable
/// removed, so a child installer cannot resolve openssl even if the host has it.
fn path_without_openssl() -> String {
    let sep = if cfg!(windows) { ';' } else { ':' };
    let candidates = if cfg!(windows) {
        &["openssl.exe", "openssl"][..]
    } else {
        &["openssl"][..]
    };
    let current = std::env::var("PATH").unwrap_or_default();
    current
        .split(sep)
        .filter(|entry| {
            !entry.is_empty()
                && !candidates
                    .iter()
                    .any(|exe| Path::new(entry).join(exe).is_file())
        })
        .collect::<Vec<_>>()
        .join(&sep.to_string())
}

#[when("the signed bundle is installed with the public key PEM")]
async fn when_install_key_pem(world: &mut E2eWorld) {
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let pem = std::fs::read_to_string(&st.public_key).expect("failed to read public key");
    let key_env = [("ROCM_CLI_SIGNING_PUBLIC_KEY_PEM", pem)];
    let no_path = [("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string())];
    let (out, _ok) = run_installer(world, &install_dir, &download_base, &key_env, &no_path);
    state_mut(world).last_output = out;
}

#[when("the signed bundle is installed with no public key supplied")]
async fn when_install_no_key(world: &mut E2eWorld) {
    // No public key → the installer falls back to the production pinned trust
    // root, which the acceptance key is not, so verification must fail.
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let no_path = [("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string())];
    let (out, _ok) = run_installer(world, &install_dir, &download_base, &[], &no_path);
    state_mut(world).last_output = out;
}

#[when("a specific version of the signed bundle is installed with no public key supplied")]
async fn when_install_version_no_key(world: &mut E2eWorld) {
    // Any channel other than `release` names a release tag, so the installer has
    // no release-channel signature requirement to fall back on. The download
    // base still points at the scenario's own packaged bundle.
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let no_path = [("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string())];
    let (out, _ok) = run_installer_on_channel(
        world,
        "v0.0.0-e2e",
        &install_dir,
        &download_base,
        &[],
        &no_path,
    );
    state_mut(world).last_output = out;
}

#[when("the signed bundle is installed updating the user PATH")]
async fn when_install_update_user_path(world: &mut E2eWorld) {
    // Windows-only: a default install (no -NoPathUpdate) mutates the user PATH.
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let download_base = st.download_base.clone();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        st.public_key.to_string_lossy().into_owned(),
    )];
    // Do NOT pass ROCM_CLI_UPDATE_SHELL_PATH=0 so the user PATH is updated.
    let (out, _ok) = run_installer(world, &install_dir, &download_base, &key_env, &[]);
    state_mut(world).last_output = out;
}

#[when("the signed bundle is reinstalled with the shell profile updated")]
async fn when_reinstall_shell_profile(world: &mut E2eWorld) {
    install_with_key_file_shell_profile(world).await;
}

#[when("a stale engine entry is recorded in the prior install")]
async fn when_record_stale(world: &mut E2eWorld) {
    let st = state(world);
    let install_dir = st.install_dir.clone();
    let stale = installed_binary(&install_dir, "rocm-engine-stale");
    std::fs::write(&stale, b"stale").expect("failed to write stale engine");
    let manifest = install_dir.join(".rocm-cli-manifest");
    let mut contents = std::fs::read_to_string(&manifest).unwrap_or_default();
    let _ = writeln!(contents, "{}", stale.display());
    std::fs::write(&manifest, contents).expect("failed to append to manifest");
}

#[when("the user changes the default engine to vllm in the installed config")]
async fn when_change_engine(world: &mut E2eWorld) {
    let config = installed_config_file(world);
    std::fs::write(&config, "{\"default_engine\":\"vllm\"}\n")
        .expect("failed to write installed config");
}

#[when("the signed bundle is installed over a loopback HTTP server with the public key file")]
async fn when_install_http(world: &mut E2eWorld) {
    // Serve the signed dist over loopback HTTP so the installer exercises its
    // native HTTP download path, then install and verify.
    let st = state(world);
    let dist_dir = st.dist_dir.clone();
    let install_dir = st.install_dir.clone();
    let public_key = st.public_key.clone();
    // The server lives in the library crate so it can be exercised by unit
    // tests over real loopback sockets — including on Windows, where
    // `cargo test --workspace` runs them — not only through this scenario.
    let server = e2e_cucumber::loopback_http::LoopbackServer::start(&dist_dir);
    let base = server.base_url();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        public_key.to_string_lossy().into_owned(),
    )];
    let no_path = [("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string())];
    let (out, _ok) = run_installer(world, &install_dir, &base, &key_env, &no_path);
    state_mut(world).last_output = out;
    drop(server);
}

/// Run an installed binary with the isolated smoke env and record rc + output.
fn run_installed(world: &mut E2eWorld, binary: &str, args: &[&str]) {
    let st = state(world);
    let exe = installed_binary(&st.install_dir, binary);
    let mut cmd = Command::new(&exe);
    cmd.args(args);
    apply_smoke_env(&mut cmd, st);
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run installed {binary}: {e}"));
    let rc = output.status.code().unwrap_or(-1);
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let st = state_mut(world);
    st.last_output = combined;
    st.last_rc = rc;
}

#[when("the installed rocm opens interactive chat through a pseudo-terminal")]
async fn when_installed_chat_pty(world: &mut E2eWorld) {
    let rocm = installed_binary(&state(world).install_dir, "rocm");
    let session = TuiSession::spawn_binary(world, &rocm, &[cmd::CHAT, "--chat-mock"])
        .unwrap_or_else(|e| panic!("failed to open installed interactive chat: {e}"));
    world.tui = Some(session);
}

#[when("the default engine is set to vllm in the installed config")]
async fn when_set_engine_installed(world: &mut E2eWorld) {
    let rocm = installed_binary(&state(world).install_dir, "rocm");
    let mut cmd = Command::new(&rocm);
    cmd.args([cmd::CONFIG, cmd::config::SET_DEFAULT_ENGINE, "vllm"]);
    // Use the same isolated config dir the PTY chat inherits, so setting the
    // engine here and reading it back after the session exercises one config.
    for (key, value) in world.isolate_env() {
        cmd.env(key, value);
    }
    let output = cmd
        .output()
        .expect("failed to run installed rocm config set-default-engine");
    assert!(
        output.status.success(),
        "setting the default engine failed:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[then("the installed config still selects the vllm default engine")]
async fn then_installed_config_survives(world: &mut E2eWorld) {
    // The PTY chat inherits isolate_env, whose ROCM_CLI_CONFIG_DIR is
    // `<isolated_root>/config`; config.json lives directly under it.
    let config_dir = world
        .isolate_env()
        .into_iter()
        .find(|(key, _)| *key == "ROCM_CLI_CONFIG_DIR")
        .map(|(_, value)| PathBuf::from(value))
        .expect("isolate_env did not set ROCM_CLI_CONFIG_DIR");
    let config = config_dir.join("config.json");
    let contents = std::fs::read_to_string(&config)
        .unwrap_or_else(|e| panic!("installed config {} not readable: {e}", config.display()));
    assert!(
        contents.contains("\"vllm\""),
        "interactive chat clobbered the default engine config:\n{contents}"
    );
}

#[when("the user quits the installed interactive chat")]
async fn when_quit_installed_chat(world: &mut E2eWorld) {
    world
        .tui
        .as_mut()
        .expect("no installed interactive chat session is open")
        .quit_and_wait(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("installed interactive chat did not exit cleanly: {e}"));
}

#[when("the installed rocm version runs")]
async fn when_installed_version(world: &mut E2eWorld) {
    run_installed(world, "rocm", &[cmd::VERSION]);
}

#[when("the installed rocm engines list runs")]
async fn when_installed_engines_list(world: &mut E2eWorld) {
    run_installed(world, "rocm", &[cmd::ENGINES, cmd::engines::LIST]);
}

#[when("the installed rocmd status runs")]
async fn when_installed_rocmd_status(world: &mut E2eWorld) {
    run_installed(world, "rocmd", &[cmd::rocmd::STATUS]);
}

#[when("the installed rocm examine runs with the isolated environment")]
async fn when_examine_isolated(world: &mut E2eWorld) {
    let st = state(world);
    let rocm = installed_binary(&st.install_dir, "rocm");
    let mut cmd = Command::new(&rocm);
    cmd.args([cmd::EXAMINE, "--verbose"]);
    if let Some(dir) = &st.smoke_config {
        cmd.env("ROCM_CLI_CONFIG_DIR", dir);
    }
    if let Some(dir) = &st.smoke_data {
        cmd.env("ROCM_CLI_DATA_DIR", dir);
    }
    if let Some(dir) = &st.smoke_cache {
        cmd.env("ROCM_CLI_CACHE_DIR", dir);
    }
    let output = cmd.output().expect("failed to run installed rocm examine");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    state_mut(world).last_output = combined;
}

#[when("the user uninstalls from the installed binary")]
async fn when_uninstall(world: &mut E2eWorld) {
    run_uninstall(world, &[]);
}

#[when("the user uninstalls from the installed binary keeping config data and cache")]
async fn when_uninstall_keep(world: &mut E2eWorld) {
    run_uninstall(world, &["--keep-config", "--keep-data", "--keep-cache"]);
}

#[when("the user uninstalls from the installed binary keeping the binaries")]
async fn when_uninstall_keep_binaries(world: &mut E2eWorld) {
    run_uninstall(world, &["--keep-binaries"]);
}

/// Run `rocm uninstall --yes` from the installed binary with `extra_args`,
/// capturing its output and exit code.
fn run_uninstall(world: &mut E2eWorld, extra_args: &[&str]) {
    let st = state(world);
    let rocm = installed_binary(&st.install_dir, "rocm");
    let mut cmd = Command::new(&rocm);
    cmd.args([cmd::UNINSTALL, "--yes"]).args(extra_args);
    // Uninstall undoes the installer's shell-profile change, so it must see the
    // scenario's HOME, never the runner's real one. It must find a profile the
    // installer was pointed at from the installer's record alone.
    cmd.env("HOME", &st.home_dir)
        .env_remove("ROCM_CLI_SHELL_PROFILE");
    apply_smoke_env(&mut cmd, st);
    let output = cmd.output().expect("failed to run uninstall");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let st = state_mut(world);
    st.last_output = combined;
    st.last_rc = output.status.code().unwrap_or(-1);
}

/// Apply the isolated config/data/cache env for installed-binary invocations.
fn apply_smoke_env(cmd: &mut Command, st: &LifecycleState) {
    if let Some(dir) = &st.smoke_config {
        cmd.env("ROCM_CLI_CONFIG_DIR", dir);
    }
    if let Some(dir) = &st.smoke_data {
        cmd.env("ROCM_CLI_DATA_DIR", dir);
    }
    if let Some(dir) = &st.smoke_cache {
        cmd.env("ROCM_CLI_CACHE_DIR", dir);
    }
}

// ── Then: assertions ───────────────────────────────────────────────────

#[then("the installer reports the signature verified")]
async fn then_signature_verified(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("signature verified"),
        "installer did not report signature verification:\n{out}"
    );
}

#[then("the installer prints the get-started block")]
async fn then_get_started_block(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    for needle in ["Get started:", "install sdk", "serve qwen", "examine"] {
        assert!(
            out.contains(needle),
            "installer output is missing {needle:?}:\n{out}"
        );
    }
}

#[then("the installer next-step hint names the installed rocm binary")]
async fn then_hint_names_binary(world: &mut E2eWorld) {
    // ROCM_CLI_UPDATE_SHELL_PATH=0 and the install dir is not on the caller's
    // PATH, so bare `rocm` would not work: the hint and every example must
    // name the binary by path. PowerShell invokes a quoted path with `&`.
    let st = state(world);
    let rocm = installed_binary(&st.install_dir, "rocm")
        .display()
        .to_string();
    let cmd = if cfg!(windows) {
        format!("& \"{rocm}\"")
    } else {
        rocm
    };
    let lines: Vec<&str> = st.last_output.lines().map(str::trim).collect();
    let hint = format!("Run: {cmd} examine");
    assert_eq!(
        lines.iter().rev().find(|l| !l.is_empty()),
        Some(&hint.as_str()),
        "installer's last line is not the next-step hint:\n{}",
        st.last_output
    );
    for example in ["install sdk", "serve qwen"] {
        let want = format!("{cmd} {example}");
        assert!(
            lines.iter().any(|l| l.starts_with(&want)),
            "no get-started example starts with {want:?}:\n{}",
            st.last_output
        );
    }
}

#[then("the installer output has no banner art")]
async fn then_no_banner_art(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        !out.contains('\u{2588}'),
        "piped installer output contains the box-drawing banner:\n{out}"
    );
}

#[then("the installer output has no ANSI escapes")]
async fn then_no_ansi(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        !out.contains('\u{1b}'),
        "piped installer output contains an escape byte:\n{out:?}"
    );
}

#[then("the installer failure line is marked with the !! prefix")]
async fn then_failure_marker(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("!! rocm-cli installer:"),
        "installer failure line has no !! marker:\n{out}"
    );
}

#[then("the installer reports the user PATH updated")]
async fn then_user_path_updated(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("user PATH updated"),
        "installer did not report the user PATH update:\n{out}"
    );
}

#[then("the installer reports the installer process PATH updated")]
async fn then_installer_path_updated(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("installer PATH updated"),
        "installer did not report updating its own process PATH:\n{out}"
    );
}

#[then("the installer reports the shell profile updated")]
async fn then_shell_profile_updated(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("shell profile updated"),
        "installer did not report the shell profile update:\n{out}"
    );
}

#[then("the installer reports the shell profile already configured")]
async fn then_shell_profile_already_configured(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("shell profile already configured"),
        "installer did not report the shell profile already configured:\n{out}"
    );
}

/// What the installer prints for the user whose terminal already finds rocm,
/// and what it prints for one who must open a new terminal. The first claim is
/// checked by running `rocm` by name on that terminal's `PATH`, the second by
/// reading the profile in a new terminal, in the steps that follow.
const NO_RESTART_NEEDED: &str = "No restart needed: rocm is already on your PATH.";
const NEW_TERMINAL_ADVICE: &str = "Open a new terminal, then run: rocm examine";

#[then("the installer says no restart is needed")]
async fn then_installer_says_no_restart(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains(NO_RESTART_NEEDED) && out.contains("Run: rocm examine"),
        "installer did not say no restart is needed:\n{out}"
    );
    assert!(
        !out.contains(NEW_TERMINAL_ADVICE),
        "installer asked for a new terminal that is not needed:\n{out}"
    );
}

#[then("the installer does not ask for a new terminal")]
async fn then_installer_does_not_ask_for_new_terminal(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        !out.contains(NEW_TERMINAL_ADVICE) && !out.contains(NO_RESTART_NEEDED),
        "installer advised a new terminal, or claimed no restart was needed, when neither is true:\n{out}"
    );
}

#[then("the installed rocm binary runs by its path")]
async fn then_installed_rocm_runs_by_path(world: &mut E2eWorld) {
    let rocm = installed_binary(&state(world).install_dir, "rocm");
    let output = Command::new(&rocm)
        .arg(cmd::VERSION)
        .env("HOME", &state(world).home_dir)
        .output()
        .expect("failed to run the installed rocm");
    assert!(
        output.status.success(),
        "{} version failed:\n{}",
        rocm.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[then("the installer asks for a new terminal")]
async fn then_installer_asks_for_new_terminal(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains(NEW_TERMINAL_ADVICE),
        "installer did not ask for a new terminal:\n{out}"
    );
    assert!(
        !out.contains(NO_RESTART_NEEDED),
        "installer claimed rocm was already on the PATH when it was not:\n{out}"
    );
}

/// Run `script` in a POSIX shell with `HOME` set to the scenario's home, the
/// given `PATH` and `args` as its positional parameters, and assert that it
/// succeeded. The scripts below end in `rocm version` after checking that `rocm`
/// resolves to the installed binary on a PATH they were given, which shows the
/// claim holds for that PATH. The installer chooses its hint from what `rocm`
/// resolves to on the PATH it started with, which the same check reproduces.
fn assert_rocm_version_runs(world: &E2eWorld, script: &str, path: &str, args: &[&str]) {
    let st = state(world);
    let output = Command::new("sh")
        .args(["-c", script, "sh"])
        .args(args)
        .env("HOME", &st.home_dir)
        .env("PATH", path)
        .output()
        .expect("failed to run a shell");
    assert!(
        output.status.success(),
        "`{script}` did not run rocm by name:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[then("rocm runs by name in that same terminal")]
async fn then_rocm_runs_by_name(world: &mut E2eWorld) {
    let installed = installed_binary(&state(world).install_dir, "rocm")
        .to_string_lossy()
        .into_owned();
    let path = terminal_path_with(&state(world).install_dir);
    assert_rocm_version_runs(
        world,
        r#"[ "$(command -v rocm)" = "$1" ] && rocm version"#,
        &path,
        &[&installed],
    );
}

#[then("rocm by name in that same terminal is still the other rocm")]
async fn then_rocm_by_name_is_other(world: &mut E2eWorld) {
    // The reason the installer asks for a new terminal: this one still runs the
    // other `rocm`, so "no restart needed" would have been false.
    let st = state(world);
    let other = st
        .other_rocm_dir
        .as_ref()
        .expect("the scenario names no other rocm")
        .join("rocm")
        .to_string_lossy()
        .into_owned();
    let path = terminal_path_for(st).expect("the scenario sets the terminal's PATH");
    assert_rocm_version_runs(
        world,
        r#"[ "$(command -v rocm)" = "$1" ]"#,
        &path,
        &[&other],
    );
}

#[then("a new terminal that reads the shell profile runs rocm by name")]
async fn then_new_terminal_runs_rocm(world: &mut E2eWorld) {
    // A fresh terminal starts from a PATH without the install directory and
    // reads the profile the installer wrote. Where the scenario has another
    // `rocm` earlier on the terminal's PATH, the fresh terminal starts with that
    // folder first too, so the check shows that the profile entry puts the
    // install directory ahead of it, not only that nothing else is on PATH.
    let st = state(world);
    let profile = shell_profile(st).to_string_lossy().into_owned();
    let installed = installed_binary(&st.install_dir, "rocm")
        .to_string_lossy()
        .into_owned();
    let start_path = match &st.other_rocm_dir {
        Some(other) => format!("{}:/usr/bin:/bin", other.display()),
        None => "/usr/bin:/bin".to_owned(),
    };
    assert_rocm_version_runs(
        world,
        r#". "$1" && [ "$(command -v rocm)" = "$2" ] && rocm version"#,
        &start_path,
        &[&profile, &installed],
    );
}

#[then("the shell profile lists the install directory")]
async fn then_shell_profile_lists_dir(world: &mut E2eWorld) {
    let st = state(world);
    let profile = shell_profile(st);
    let contents = std::fs::read_to_string(&profile).unwrap_or_default();
    let install_dir = st.install_dir.to_string_lossy();
    assert!(
        contents.contains(install_dir.as_ref()),
        "shell profile did not list the install directory {install_dir}:\n{contents}"
    );
}

#[then("the installed interactive chat surface is displayed")]
async fn then_installed_chat_displayed(world: &mut E2eWorld) {
    world
        .tui
        .as_mut()
        .expect("no installed interactive chat session is open")
        .wait_for_screen("No messages yet.", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("installed interactive chat did not become ready: {e}"));
}

#[then("the installed interactive chat exits successfully")]
async fn then_installed_chat_exited(world: &mut E2eWorld) {
    assert!(
        world.tui.as_ref().is_some_and(TuiSession::is_finished),
        "installed interactive chat was not reaped after a clean exit"
    );
}

#[then("the installed command exits successfully")]
async fn then_installed_command_ok(world: &mut E2eWorld) {
    let st = state(world);
    assert_eq!(
        st.last_rc, 0,
        "installed command exited with {}:\n{}",
        st.last_rc, st.last_output
    );
}

#[then("the install directory is on the user PATH")]
async fn then_install_dir_on_user_path(world: &mut E2eWorld) {
    #[cfg(windows)]
    {
        let install_dir = state(world).install_dir.clone();
        let current = capture_user_path();
        let target = install_dir.to_string_lossy().to_lowercase();
        let on_path = current.split(';').any(|entry| {
            entry.trim().to_lowercase().trim_end_matches('\\') == target.trim_end_matches('\\')
        });
        assert!(on_path, "install dir not on user PATH: {current}");
    }
    #[cfg(not(windows))]
    {
        let _ = world;
    }
}

#[then("the installed rocm and rocmd binaries are present")]
async fn then_binaries_present(world: &mut E2eWorld) {
    let st = state(world);
    assert_exists(&installed_binary(&st.install_dir, "rocm"));
    assert_exists(&installed_binary(&st.install_dir, "rocmd"));
}

#[then("the installed rocm binary is present")]
async fn then_rocm_present(world: &mut E2eWorld) {
    let st = state(world);
    assert_exists(&installed_binary(&st.install_dir, "rocm"));
}

#[then("the install manifest is present")]
async fn then_manifest_present(world: &mut E2eWorld) {
    let st = state(world);
    assert_exists(&st.install_dir.join(".rocm-cli-manifest"));
}

/// What follows `prefix` on the first output line that starts with it, once
/// leading blanks are dropped: the installer indents its detail lines.
fn text_after<'a>(out: &'a str, prefix: &str) -> Option<&'a str> {
    out.lines()
        .find_map(|line| line.trim_start().strip_prefix(prefix))
        .map(str::trim)
}

/// Assert that `printed`, a path the installer wrote into its output, names the
/// same file as `expected`.
fn assert_names_file(printed: &str, expected: &Path) {
    let printed = Path::new(printed);
    assert!(
        printed.is_file(),
        "the installer printed {} but no such file exists",
        printed.display()
    );
    assert_eq!(
        canonical_without_verbatim(printed),
        canonical_without_verbatim(expected),
        "the installer printed {} where {} was expected",
        printed.display(),
        expected.display()
    );
}

#[then("the installer lists the install manifest beside the installed programs")]
async fn then_lists_install_manifest(world: &mut E2eWorld) {
    let st = state(world);
    let out = &st.last_output;
    let manifest = text_after(out, "install manifest: ")
        .unwrap_or_else(|| panic!("the installer did not list the install manifest:\n{out}"));
    assert_names_file(manifest, &st.install_dir.join(".rocm-cli-manifest"));

    let listed: Vec<&str> = out
        .lines()
        .skip_while(|line| !line.trim_start().starts_with("==> installed:"))
        .skip(1)
        .map(str::trim)
        .take_while(|line| !line.starts_with("install manifest: "))
        .filter(|line| !line.is_empty())
        .collect();
    assert!(
        listed.len() >= 2,
        "the installed: block did not list the programs:\n{out}"
    );
    for path in listed {
        assert!(
            Path::new(path).is_file(),
            "the installer listed {path} but no such file exists:\n{out}"
        );
    }
}

#[then("the installer names the record of the edits it made")]
async fn then_names_edit_record(world: &mut E2eWorld) {
    let st = state(world);
    let out = &st.last_output;
    let record = text_after(out, "install record of these edits: ")
        .unwrap_or_else(|| panic!("the installer did not name its edit record:\n{out}"));
    assert_names_file(record, &st.install_dir.join(".rocm-cli-path-edit"));
}

#[then("the installer names no record of edits because it made none")]
async fn then_names_no_edit_record(world: &mut E2eWorld) {
    let st = state(world);
    let out = &st.last_output;
    assert!(
        !out.contains("install record of these edits"),
        "the installer named an edit record although it made no edit:\n{out}"
    );
    assert!(
        !st.install_dir.join(".rocm-cli-path-edit").exists(),
        "an edit record was written although the installer made no edit"
    );
}

/// Assert that the signature line names the bundle archive the scenario
/// packaged and says the check used `key_words`, and does not claim the other.
fn assert_signature_line(world: &E2eWorld, key_words: &str) {
    let st = state(world);
    let out = &st.last_output;
    let said = text_after(out, ":: signature verified: ")
        .unwrap_or_else(|| panic!("the installer did not say what it verified:\n{out}"));
    let (archive, key) = said
        .split_once(" against ")
        .unwrap_or_else(|| panic!("the signature line names no key: {said}"));
    assert_eq!(
        archive,
        archive_name(&st.dist_name),
        "the signature line: {said}"
    );
    assert_eq!(key, key_words, "the signature line: {said}");
    let other = if key_words == "the pinned release key" {
        "the key you supplied"
    } else {
        "the pinned release key"
    };
    assert!(
        !out.contains(other),
        "the installer also claimed {other}:\n{out}"
    );
}

#[then("the installer says the bundle archive was checked against the key the user supplied")]
async fn then_signature_names_archive_and_supplied_key(world: &mut E2eWorld) {
    assert_signature_line(world, "the key you supplied");
}

#[then("the installer says the bundle archive was checked against the pinned release key")]
async fn then_signature_names_archive_and_pinned_key(world: &mut E2eWorld) {
    assert_signature_line(world, "the pinned release key");
}

/// How the installer spells the default folder for ROCm CLI's files.
const DEFAULT_FOLDER_SPELLING: &str = if cfg!(windows) {
    "%USERPROFILE%\\.rocm"
} else {
    "~/.rocm"
};

// This pins the installer's words. The behaviour they describe is held by
// `then_default_folder_is_where_files_live` (lifecycle-75, which runs the
// installed tool); lifecycle-77 reaches this step on Windows without it, and
// the wording is true there because `rocm-core`'s `default_data_dir` is the
// home folder's `.rocm` on both platforms.
#[then("the installer says where ROCm CLI keeps its files")]
async fn then_says_where_files_live(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    let said = text_after(out, "ROCm CLI keeps runtimes, engines, logs and caches")
        .unwrap_or_else(|| panic!("the installer did not say where it keeps its files:\n{out}"));
    assert!(
        said.contains(&format!("(default: {DEFAULT_FOLDER_SPELLING})")),
        "the installer named no default folder: {said}"
    );
}

#[when("the installed rocm examine runs with the default folders")]
async fn when_examine_default_folders(world: &mut E2eWorld) {
    let st = state(world);
    let rocm = installed_binary(&st.install_dir, "rocm");
    let output = Command::new(&rocm)
        .args([cmd::EXAMINE, "--verbose"])
        .env("HOME", &st.home_dir)
        .env("USERPROFILE", &st.home_dir)
        .env_remove("ROCM_CLI_CONFIG_DIR")
        .env_remove("ROCM_CLI_DATA_DIR")
        .env_remove("ROCM_CLI_CACHE_DIR")
        .output()
        .expect("failed to run installed rocm examine");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    state_mut(world).default_folders_report = combined;
}

#[then("the installed rocm keeps its data and cache in the folder the installer named")]
async fn then_default_folder_is_where_files_live(world: &mut E2eWorld) {
    let st = state(world);
    // The installer named the default folder in words; what it names is the
    // user's home folder plus `.rocm`, so that is what the installed tool must
    // report.
    let folder = st.home_dir.join(".rocm");
    let report = &st.default_folders_report;
    let data = super::examine_steps::field_value(report, "data_dir")
        .unwrap_or_else(|| panic!("examine reported no data_dir:\n{report}"));
    let cache = super::examine_steps::field_value(report, "cache_dir")
        .unwrap_or_else(|| panic!("examine reported no cache_dir:\n{report}"));
    assert_eq!(
        canonical_without_verbatim(Path::new(data)),
        canonical_without_verbatim(&folder),
        "data dir"
    );
    assert!(
        canonical_without_verbatim(Path::new(cache))
            .starts_with(canonical_without_verbatim(&folder)),
        "the cache dir {cache} is not inside {}",
        folder.display()
    );
}

#[then("the seeded config does not pin a serving engine")]
async fn then_config_seeded(world: &mut E2eWorld) {
    let config = installed_config_file(world);
    let contents = std::fs::read_to_string(&config)
        .unwrap_or_else(|_| panic!("installed config not found: {}", config.display()));
    // The installer used to write `"default_engine": "lemonade"` here on every
    // platform. A configured engine outranks the GPU-family preference, so that
    // seed silently forced Lemonade onto Instinct machines where serve should
    // pick vLLM. Leaving the key out lets the CLI decide from the host.
    assert!(
        !contents.contains("\"default_engine\""),
        "the seeded config must not pin a serving engine:\n{contents}"
    );
    // Still a real config, not an empty file — the rest of the seed must survive.
    assert!(
        contents.contains("\"telemetry\""),
        "the seeded config lost its other defaults:\n{contents}"
    );
}

#[then("the install fails reporting signature verification failed")]
async fn then_fail_signature(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("signature verification failed"),
        "expected signature verification failure:\n{out}"
    );
}

#[then("the install fails reporting checksum verification failed")]
async fn then_fail_checksum(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("checksum verification failed"),
        "expected checksum verification failure:\n{out}"
    );
}

#[then("the install fails reporting the required signature is missing")]
async fn then_fail_missing_signature(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("required signature sidecar is missing or unavailable"),
        "expected missing-signature failure:\n{out}"
    );
}

#[then("no binaries are activated in the target directory")]
async fn then_no_binaries(world: &mut E2eWorld) {
    let st = state(world);
    assert_missing(&installed_binary(&st.install_dir, "rocm"));
    assert_missing(&st.install_dir.join(".rocm-cli-manifest"));
}

#[then("the installer reports removing the previous install")]
async fn then_removing_previous(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("removing previous rocm-cli install"),
        "installer did not report removing the previous install:\n{out}"
    );
}

#[then("the stale engine entry is gone")]
async fn then_stale_gone(world: &mut E2eWorld) {
    let st = state(world);
    assert_missing(&installed_binary(&st.install_dir, "rocm-engine-stale"));
}

#[then("the preserved config still selects the vllm default engine")]
async fn then_config_preserved(world: &mut E2eWorld) {
    let config = installed_config_file(world);
    let contents = std::fs::read_to_string(&config).expect("installed config not found");
    assert!(
        contents.contains("\"vllm\""),
        "installer overwrote the preserved config:\n{contents}"
    );
}

#[then("the shell profile has exactly one rocm-cli PATH marker")]
async fn then_single_path_marker(world: &mut E2eWorld) {
    assert_single_path_marker(state(world));
}

/// The scenario's shell profile holds the installer's marked PATH block exactly
/// once.
fn assert_single_path_marker(st: &LifecycleState) {
    assert_single_path_marker_in(&shell_profile(st));
}

/// Assert `profile` holds exactly one rocm-cli PATH block, and return its text.
fn assert_single_path_marker_in(profile: &Path) -> String {
    let contents = std::fs::read_to_string(profile).unwrap_or_default();
    let count = contents.matches("# >>> rocm-cli path >>>").count();
    assert_eq!(
        count,
        1,
        "expected exactly one rocm-cli PATH marker in {}, found {count}:\n{contents}",
        profile.display()
    );
    contents
}

#[then("examine reads only the isolated config, data, and cache directories")]
async fn then_examine_isolated(world: &mut E2eWorld) {
    let st = state(world);
    let out = &st.last_output;
    for (label, dir) in [
        ("config", &st.smoke_config),
        ("data", &st.smoke_data),
        ("cache", &st.smoke_cache),
    ] {
        let dir = dir.as_ref().expect("isolated smoke dir not seeded");
        let needle = dir.to_string_lossy();
        assert!(
            out.contains(needle.as_ref()),
            "examine did not reference the isolated {label} dir {needle}:\n{out}"
        );
    }
    // The negative half is what actually proves isolation: examine must not read
    // the real user's rocm state. Mirrors the old acceptance script's check.
    if let Some(real) = real_user_rocm_dir() {
        let real = real.to_string_lossy();
        assert!(
            !out.contains(real.as_ref()),
            "examine referenced the real user rocm dir {real}:\n{out}"
        );
    }
}

#[then("the installed rocm binary that ran uninstall is gone")]
async fn then_running_rocm_gone(world: &mut E2eWorld) {
    let st = state(world);
    let out = &st.last_output;
    let rocm = installed_binary(&st.install_dir, "rocm");
    // Matched by file name: the program reports its own path, which on Windows
    // may be spelled differently (long vs 8.3 short) from the scenario's.
    let own_name = format!(
        "{}rocm{}",
        std::path::MAIN_SEPARATOR,
        std::env::consts::EXE_SUFFIX
    );
    let reported = out.lines().any(|line| {
        line.starts_with("removed binary ")
            && (line.ends_with(&own_name)
                || line.ends_with(&format!("{own_name} as this command exits")))
    });
    assert!(
        reported && out.contains("uninstall complete"),
        "uninstall did not report removing its own binary:\n{out}"
    );
    assert_missing_soon(&rocm).await;
}

#[then("the installed rocm and rocmd binaries are gone")]
async fn then_binaries_gone(world: &mut E2eWorld) {
    let st = state(world);
    assert_missing_soon(&installed_binary(&st.install_dir, "rocm")).await;
    assert_missing(&installed_binary(&st.install_dir, "rocmd"));
}

#[then("the shell profile is back to the user's own settings")]
async fn then_profile_restored(world: &mut E2eWorld) {
    let st = state(world);
    let before = st
        .profile_before_install
        .as_deref()
        .expect("the shell profile was not seeded");
    let profile = shell_profile(st);
    let contents = std::fs::read_to_string(&profile).unwrap_or_default();
    assert_eq!(
        contents, before,
        "uninstall did not restore the shell profile to its pre-install contents"
    );
    let out = &st.last_output;
    assert!(
        out.contains("removed the rocm-cli PATH lines from"),
        "uninstall did not report removing the PATH lines:\n{out}"
    );
}

#[then("the fish config adds the install directory to PATH once")]
async fn then_fish_config_has_path(world: &mut E2eWorld) {
    let st = state(world);
    let config = fish_config(st);
    let contents = assert_single_path_marker_in(&config);
    // The install folder sits outside the scenario's HOME, so the block names
    // it literally rather than as `$HOME/...`.
    let install_dir = st.install_dir.to_string_lossy();
    assert!(
        contents.contains(&format!("set -gx PATH \"{install_dir}\" $PATH")),
        "the fish config does not put {install_dir} on PATH in fish syntax:\n{contents}"
    );
    assert!(
        contents.contains("# the user's own fish settings"),
        "the installer dropped the user's own fish settings:\n{contents}"
    );
    // The bash profile the login shell asked for keeps POSIX syntax, not fish's.
    let bashrc = std::fs::read_to_string(shell_profile(st)).expect("bash profile not found");
    assert!(
        bashrc.contains("export PATH=") && !bashrc.contains("set -gx PATH"),
        "the bash profile did not keep POSIX syntax:\n{bashrc}"
    );
    let out = &st.last_output;
    assert!(
        out.contains(&config.display().to_string()),
        "installer did not report the fish profile:\n{out}"
    );
}

#[then("the fish completions for the installed rocm are in place")]
async fn then_fish_completions_installed(world: &mut E2eWorld) {
    let st = state(world);
    let path = fish_completions(st);
    let contents = std::fs::read_to_string(&path).expect("fish completions not found");
    assert!(
        contents.contains("complete -c rocm"),
        "{} is not a rocm completion script:\n{contents}",
        path.display()
    );
    // Uninstall removes the file only when this line names its own folder.
    let marker = format!(
        "# rocm-cli fish completions for {}\n",
        st.install_dir.display()
    );
    assert!(
        contents.starts_with(&marker),
        "{} does not start with the installer's marker {marker:?}:\n{contents}",
        path.display()
    );
    let out = &st.last_output;
    assert!(
        out.contains("fish completions installed:") && out.contains(&path.display().to_string()),
        "installer did not report the fish completions:\n{out}"
    );
}

#[then("the fish config is back to the user's own settings")]
async fn then_fish_config_restored(world: &mut E2eWorld) {
    let st = state(world);
    let before = st
        .fish_config_before_install
        .as_deref()
        .expect("the fish config was not seeded");
    let contents = std::fs::read_to_string(fish_config(st)).unwrap_or_default();
    assert_eq!(
        contents, before,
        "uninstall did not restore the fish config to its pre-install contents"
    );
}

#[then("the fish completions for the uninstalled rocm are gone")]
async fn then_fish_completions_removed(world: &mut E2eWorld) {
    let st = state(world);
    let path = fish_completions(st);
    assert!(
        !path.exists(),
        "uninstall left {} behind for a rocm that is gone",
        path.display()
    );
    assert!(
        path.parent().is_some_and(Path::is_dir),
        "uninstall removed the user's fish completions folder, not just rocm's script"
    );
    let out = &st.last_output;
    assert!(
        out.contains(&format!("removed shell completions {}", path.display())),
        "uninstall did not report removing the fish completions:\n{out}"
    );
}

/// What the user writes over the installer's fish completions in a scenario.
const USERS_OWN_COMPLETIONS: &str = "complete -c rocm -l my-own-flag\n";

#[given("the user has replaced the fish completions with their own")]
async fn given_users_own_fish_completions(world: &mut E2eWorld) {
    let path = fish_completions(state(world));
    assert!(path.is_file(), "the installer wrote no {}", path.display());
    std::fs::write(&path, USERS_OWN_COMPLETIONS).expect("failed to replace the fish completions");
}

/// Set the Unix permission bits of `path`. The scenarios that use this are
/// `@requires-os:linux`; the stub only keeps the Windows build compiling.
#[cfg(unix)]
fn set_unix_mode(path: &Path, mode: u32) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn set_unix_mode(_path: &Path, _mode: u32) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "Unix permission bits do not apply on this platform",
    ))
}

#[given("the fish completions folder cannot be written to")]
async fn given_fish_completions_folder_read_only(world: &mut E2eWorld) {
    let dir = fish_completions(state(world))
        .parent()
        .expect("completions have a folder")
        .to_path_buf();
    set_unix_mode(&dir, 0o555).expect("failed to make the fish completions folder read-only");
    // Root writes through folder permissions, so the scenario would not reach
    // the failure it is about.
    let probe = dir.join(".rocm-e2e-probe");
    if std::fs::write(&probe, "").is_ok() {
        let _ = std::fs::remove_file(&probe);
        let _ = set_unix_mode(&dir, 0o755);
        panic!(
            "{} is still writable after chmod 0555; this scenario needs a non-root runner",
            dir.display()
        );
    }
}

#[given("the user already has their own fish completions")]
async fn given_users_fish_completions_before_install(world: &mut E2eWorld) {
    let path = fish_completions(state(world));
    std::fs::create_dir_all(path.parent().expect("completions have a folder"))
        .expect("failed to create the fish completions folder");
    std::fs::write(&path, USERS_OWN_COMPLETIONS).expect("failed to seed the fish completions");
}

#[then("the installer leaves the user's own fish completions and says why")]
async fn then_installer_leaves_users_fish_completions(world: &mut E2eWorld) {
    let st = state(world);
    let path = fish_completions(st);
    assert_eq!(
        std::fs::read_to_string(&path).unwrap_or_default(),
        USERS_OWN_COMPLETIONS,
        "the installer changed {}, which it did not write",
        path.display()
    );
    let out = &st.last_output;
    assert!(
        out.contains(&format!(
            "note: fish completions not installed: {} already exists and was not written by \
             this installer",
            path.display()
        )),
        "the installer did not say it left the fish completions:\n{out}"
    );
    assert!(
        !out.contains("fish completions installed:"),
        "the installer reported installing completions it did not write:\n{out}"
    );
    let record = std::fs::read_to_string(st.install_dir.join(".rocm-cli-path-edit"))
        .expect("the installer wrote no PATH-edit record");
    assert!(
        !record.contains("completions "),
        "the installer recorded completions it did not write, so uninstall could remove them:\n{record}"
    );
}

#[then("the user's own fish completions are untouched")]
async fn then_users_fish_completions_untouched(world: &mut E2eWorld) {
    let st = state(world);
    let path = fish_completions(st);
    assert_eq!(
        std::fs::read_to_string(&path).unwrap_or_default(),
        USERS_OWN_COMPLETIONS,
        "uninstall removed or changed {}, which the installer did not write",
        path.display()
    );
    let out = &st.last_output;
    assert!(
        !out.contains("removed shell completions"),
        "uninstall reported removing completions it should not have touched:\n{out}"
    );
}

#[then("the fish completions are still in place")]
async fn then_fish_completions_still_in_place(world: &mut E2eWorld) {
    let st = state(world);
    let path = fish_completions(st);
    assert!(
        std::fs::read_to_string(&path)
            .unwrap_or_default()
            .contains("complete -c rocm"),
        "{} is gone after an uninstall that keeps the binaries",
        path.display()
    );
    assert!(
        !st.last_output.contains("removed shell completions"),
        "uninstall reported removing the fish completions it was told to keep:\n{}",
        st.last_output
    );
}

#[then("uninstall leaves the user's own fish completions in place and says why")]
async fn then_users_fish_completions_kept(world: &mut E2eWorld) {
    let st = state(world);
    let path = fish_completions(st);
    let contents = std::fs::read_to_string(&path).unwrap_or_default();
    assert_eq!(
        contents,
        USERS_OWN_COMPLETIONS,
        "uninstall removed or changed {}, which the installer did not write",
        path.display()
    );
    let out = &st.last_output;
    assert!(
        out.contains(&format!(
            "fish completions {} left in place: it does not start with the rocm-cli \
             installer's marker, so the installer did not write it",
            path.display()
        )),
        "uninstall did not say why it left the fish completions:\n{out}"
    );
    assert!(
        !out.contains("removed shell completions"),
        "uninstall reported removing completions it kept:\n{out}"
    );
}

#[then("uninstall warns that the fish completions could not be removed and still finishes")]
async fn then_fish_completions_removal_warned(world: &mut E2eWorld) {
    let st = state(world);
    let path = fish_completions(st);
    let dir = path.parent().expect("completions have a folder");
    // Put the folder back first, so the scratch tree can be cleaned up even if
    // an assertion below fails.
    let _ = set_unix_mode(dir, 0o755);
    let out = &st.last_output;
    assert_eq!(st.last_rc, 0, "uninstall did not finish:\n{out}");
    assert!(
        out.contains(&format!(
            "warning: could not remove shell completions {}",
            path.display()
        )) && out.contains("The uninstall went on without it"),
        "uninstall did not warn about the fish completions:\n{out}"
    );
    assert!(
        out.contains("uninstall complete"),
        "uninstall did not report finishing:\n{out}"
    );
    assert!(
        path.is_file(),
        "{} is gone, so the warning was not true",
        path.display()
    );
}

#[then("the shell profile still adds the install directory to PATH")]
async fn then_profile_kept(world: &mut E2eWorld) {
    assert_single_path_marker(state(world));
}

#[then("the record of the installer's PATH change is still in the install directory")]
async fn then_path_record_kept(world: &mut E2eWorld) {
    // The kept change stays undoable by a later uninstall only while its
    // record survives.
    assert_exists(&state(world).install_dir.join(".rocm-cli-path-edit"));
}

#[then("the record of the installer's PATH change is gone")]
async fn then_path_record_gone(world: &mut E2eWorld) {
    assert_missing(&state(world).install_dir.join(".rocm-cli-path-edit"));
}

#[then("the isolated XDG config, data, and cache state is still present")]
async fn then_xdg_kept(world: &mut E2eWorld) {
    let st = state(world);
    for dir in [&st.smoke_config, &st.smoke_data, &st.smoke_cache]
        .into_iter()
        .flatten()
    {
        assert_exists(&dir.join("state-marker"));
    }
}

#[then("uninstall reports keeping the PATH change with the binaries")]
async fn then_reports_path_kept_with_binaries(world: &mut E2eWorld) {
    // The message is true because lifecycle-25 also asserts the state it
    // promises: the PATH change and the fish completions stay (see
    // `then_fish_completions_still_in_place` and the profile step).
    let out = &state(world).last_output;
    assert!(
        out.contains("binary removal disabled by --keep-binaries")
            && out.contains("any PATH change and fish completions the installer made stay too"),
        "uninstall did not say the PATH change stays with the binaries:\n{out}"
    );
}

/// An entry that names an environment variable no one sets, so it reads back
/// the same expanded or not.
#[cfg(windows)]
const EXPANDABLE_PATH_ENTRY: &str = r"%ROCM_E2E_UNSET_VARIABLE%\rocm-e2e-probe";

#[given("the user PATH also holds an entry that uses an environment variable")]
async fn given_expandable_user_path_entry(world: &mut E2eWorld) {
    #[cfg(windows)]
    {
        // Stored as REG_EXPAND_SZ, the way Windows itself stores a Path that
        // uses variables. Added after the install, since `install.ps1` writes
        // the Path back through `[Environment]`, which stores REG_SZ.
        assert!(
            state(world).captured_user_path.is_some(),
            "capture the user PATH for restoration first"
        );
        let script = "$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true); \
            $raw = $key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames); \
            $value = if ([string]::IsNullOrEmpty($raw)) { $env:ROCM_E2E_PATH_ENTRY } else { $raw + ';' + $env:ROCM_E2E_PATH_ENTRY }; \
            $key.SetValue('Path', $value, [Microsoft.Win32.RegistryValueKind]::ExpandString); \
            $key.Close()";
        let status = Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .env("ROCM_E2E_PATH_ENTRY", EXPANDABLE_PATH_ENTRY)
            .status()
            .expect("failed to run PowerShell to edit the user PATH");
        assert!(
            status.success(),
            "failed to add the expandable user PATH entry"
        );
    }
    #[cfg(not(windows))]
    {
        let _ = world;
    }
}

#[then("the user PATH still holds that entry and is still stored expandable")]
async fn then_expandable_user_path_entry_kept(world: &mut E2eWorld) {
    #[cfg(windows)]
    {
        let _ = world;
        let current = capture_raw_user_path();
        assert_eq!(
            current.kind.as_deref(),
            Some("ExpandString"),
            "uninstall changed the user PATH's registry type: {current:?}"
        );
        assert!(
            current
                .value
                .split(';')
                .any(|entry| entry == EXPANDABLE_PATH_ENTRY),
            "uninstall dropped or expanded the user's other PATH entry: {current:?}"
        );
    }
    #[cfg(not(windows))]
    {
        let _ = world;
    }
}

#[then("the other program is still in the install directory")]
async fn then_other_program_kept(world: &mut E2eWorld) {
    assert_exists(&state(world).install_dir.join("other-tool"));
}

#[then("uninstall reports keeping the PATH change for the other program")]
async fn then_reports_path_kept(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("PATH change left in place") && out.contains("other-tool"),
        "uninstall did not explain keeping the PATH change:\n{out}"
    );
}

#[then("the install directory is not on the user PATH")]
async fn then_install_dir_off_user_path(world: &mut E2eWorld) {
    #[cfg(windows)]
    {
        let st = state(world);
        let current = capture_user_path();
        let target = st.install_dir.to_string_lossy().to_lowercase();
        let on_path = current.split(';').any(|entry| {
            entry.trim().to_lowercase().trim_end_matches('\\') == target.trim_end_matches('\\')
        });
        assert!(!on_path, "install dir is still on the user PATH: {current}");
        let out = &st.last_output;
        assert!(
            out.contains("from your user PATH"),
            "uninstall did not report removing the user PATH entry:\n{out}"
        );
    }
    #[cfg(not(windows))]
    {
        let _ = world;
    }
}

#[given("the shell profile cannot be rewritten")]
async fn given_profile_unwritable(world: &mut E2eWorld) {
    // Uninstall writes the edited profile beside the original before swapping
    // it in; a folder in that spot makes the write fail, even for root.
    let home = state(world).home_dir.clone();
    std::fs::create_dir_all(home.join(".bashrc.rocm-uninstall.tmp"))
        .expect("failed to block the profile rewrite");
}

#[when("the shell profile can be rewritten again")]
async fn when_profile_writable(world: &mut E2eWorld) {
    let home = state(world).home_dir.clone();
    std::fs::remove_dir(home.join(".bashrc.rocm-uninstall.tmp"))
        .expect("failed to unblock the profile rewrite");
}

#[then("uninstall fails saying the PATH change could not be undone")]
async fn then_uninstall_fails_path(world: &mut E2eWorld) {
    let st = state(world);
    let out = &st.last_output;
    assert_ne!(st.last_rc, 0, "uninstall succeeded:\n{out}");
    // The scenario's next steps check that nothing else was removed.
    assert!(
        out.contains("could not undo the installer's PATH change")
            && out.contains("Nothing else was removed")
            && out.contains("`rocm uninstall` again"),
        "uninstall did not explain the PATH failure:\n{out}"
    );
}

#[then("the install manifest is gone")]
async fn then_manifest_gone(world: &mut E2eWorld) {
    let st = state(world);
    assert_missing(&st.install_dir.join(".rocm-cli-manifest"));
}

#[then("the non-running installed rocmd binary is gone")]
async fn then_rocmd_gone(world: &mut E2eWorld) {
    // The keep-config uninstall still removes the binaries, rocmd included
    // (old acceptance-script check).
    let st = state(world);
    assert_missing(&installed_binary(&st.install_dir, "rocmd"));
}

#[then("the isolated XDG config, data, and cache state is gone")]
async fn then_xdg_gone(world: &mut E2eWorld) {
    let st = state(world);
    for dir in [&st.smoke_config, &st.smoke_data, &st.smoke_cache]
        .into_iter()
        .flatten()
    {
        // The isolated dirs are the CLI's config, data, and cache directories
        // themselves (`ROCM_CLI_*_DIR`), so uninstall removes each one whole.
        assert_missing(dir);
    }
}

/// Terminal geometry for the progress-rendering scenarios. `STALE_COLUMNS` is
/// deliberately wider than `PTY_COLS`: it stands in for a `COLUMNS` inherited
/// from a larger window, which is what a shell leaves behind when its terminal
/// is resized after it starts, and is the condition under which the
/// installer's download bar used to overrun the margin and wrap.
///
/// `PTY_ROWS` is tall enough to hold a whole successful install, so a clean run
/// never scrolls and the rendered screen below shows every progress row at
/// once. A wrapping run overflows it, which is itself part of the symptom.
const PTY_COLS: u16 = 80;
const PTY_ROWS: u16 = 40;
const STALE_COLUMNS: u16 = 96;
/// A terminal narrow enough that curl would ignore the width handed to it, so
/// the installer declines to draw a bar at all.
const NARROW_PTY_COLS: u16 = 20;
/// Deliberately not 80. ncurses falls back to 80 columns when it cannot read a
/// terminal, so a measurement that consults the wrong file descriptor lands on
/// exactly that and is indistinguishable from a correct one at this suite's
/// usual width. At 100 the two answers differ and the test can tell them apart.
const WIDE_PTY_COLS: u16 = 100;

/// Downloads a release install performs: the archive, its checksum sidecar and
/// its signature sidecar. One progress bar each.
const EXPECTED_DOWNLOADS: usize = 3;

/// The shape of one pty run: how wide the terminal is, what `COLUMNS` the
/// installer inherits, and how it is started.
#[derive(Clone, Copy)]
struct PtyRun<'a> {
    /// The terminal's real width.
    pty_cols: u16,
    /// What the installer inherits as `COLUMNS`; `None` leaves it unset. A raw
    /// string rather than a number so a malformed value such as a zero-padded
    /// width can be expressed. Disagreeing with `pty_cols` is the condition
    /// several of these scenarios exist to test.
    columns_env: Option<&'a str>,
    invocation: Invocation,
}

/// How the installer is started under the pty.
#[derive(Clone, Copy)]
enum Invocation {
    /// `sh install.sh <channel>`, with the pty on every descriptor.
    Direct,
    /// `cat install.sh | sh -s <channel>`, mirroring the documented
    /// `curl ... | sh`. The script arrives on stdin, so stdin is a pipe and
    /// only stdout and stderr are still the terminal. This is the shape the
    /// installer actually ships in, and the reason it measures the terminal
    /// through fd 2 rather than whatever stdin happens to be.
    PipedIntoShell,
}

/// Run the installer attached to a real pseudo-terminal, returning both what it
/// wrote and what a terminal drawing those bytes would show.
///
/// The piped `run_installer` path cannot exercise progress drawing at all: the
/// installer only draws a bar when its stderr is a terminal, so under a pipe it
/// takes the quiet branch. Only a PTY puts it on the drawing path.
///
fn run_installer_pty(
    world: &E2eWorld,
    install_dir: &Path,
    download_base: &str,
    public_key_env: &[(&str, String)],
    extra_env: &[(&str, String)],
    shape: PtyRun<'_>,
) -> (String, String) {
    use std::io::Read as _;

    use portable_pty::{CommandBuilder, PtySize, native_pty_system};

    let PtyRun {
        pty_cols,
        columns_env,
        invocation,
    } = shape;

    let root = workspace_root();
    let st = state(world);

    let pair = native_pty_system()
        .openpty(PtySize {
            rows: PTY_ROWS,
            cols: pty_cols,
            pixel_width: 0,
            pixel_height: 0,
        })
        .expect("failed to open a pty for the installer");

    // The scenarios carry @requires-os:linux, so only the POSIX installer is
    // ever driven here. This still compiles on Windows, which builds the e2e
    // target for its own lifecycle lanes, it simply never runs.
    // Absolute path: a scenario may hand the child a PATH that portable-pty
    // would also use to resolve this program, and `sh` must stay findable
    // regardless of what that PATH shadows out.
    let shell = which_on_path("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));
    let script = root.join("install.sh");
    let mut cmd = CommandBuilder::new(&shell);
    match invocation {
        Invocation::Direct => {
            cmd.arg(&script);
            cmd.arg("release");
        }
        Invocation::PipedIntoShell => {
            cmd.arg("-c");
            // Single-quoted so a path with spaces survives; neither path can
            // contain a single quote, both being repo-relative.
            cmd.arg(format!(
                "cat '{}' | '{}' -s release",
                script.display(),
                shell.display()
            ));
        }
    }
    cmd.cwd(&root);
    for (key, value) in std::env::vars_os() {
        cmd.env(key, value);
    }
    cmd.env("ROCM_CLI_DOWNLOAD_BASE", download_base);
    cmd.env("ROCM_CLI_INSTALL_DIR", install_dir);
    cmd.env("ROCM_CLI_REQUIRE_SIGNATURE", "1");
    cmd.env("HOME", &st.home_dir);
    cmd.env("TERM", "xterm-256color");
    match columns_env {
        Some(cols) => cmd.env("COLUMNS", cols),
        // The harness's own COLUMNS would otherwise leak in and stand in for a
        // value the scenario meant to leave unset.
        None => cmd.env_remove("COLUMNS"),
    }
    for (key, value) in public_key_env.iter().chain(extra_env.iter()) {
        cmd.env(key, value);
    }

    let mut child = pair
        .slave
        .spawn_command(cmd)
        .expect("failed to spawn the installer under a pty");
    // Drop the slave before reading: while this side stays open the master
    // never reaches EOF and the read below would block past process exit.
    drop(pair.slave);

    let mut reader = pair
        .master
        .try_clone_reader()
        .expect("failed to read the installer's pty");
    let mut raw = Vec::new();
    reader
        .read_to_end(&mut raw)
        .expect("failed to drain the installer's pty");
    let status = child.wait().expect("installer process was not reaped");
    let output = String::from_utf8_lossy(&raw).into_owned();
    assert!(
        status.success(),
        "the installer failed under a pty:\n{output}"
    );

    // Draw the stream the way a terminal would. Wrapping is the emulator's
    // doing and never appears in the byte stream, so this is the only view in
    // which an over-wide bar actually tears.
    // vt100 0.18 takes non-zero dimensions. Both are known good here: PTY_ROWS
    // is a fixed constant and every scenario drives a terminal at least as wide
    // as NARROW_PTY_COLS.
    let rows = NonZeroU16::new(PTY_ROWS).expect("PTY_ROWS is a non-zero constant");
    let cols = NonZeroU16::new(pty_cols).expect("a pty needs a non-zero width to render into");
    let mut parser = vt100::Parser::new(rows, cols, 0);
    parser.process(&raw);
    // `rows()`, not `contents()`: the latter stitches a wrapped row back onto
    // the one it came from, reporting a 96-column line on an 80-column screen
    // and hiding the very tearing this is here to catch.
    let screen = parser
        .screen()
        .rows(0, pty_cols)
        .collect::<Vec<_>>()
        .join("\n");
    (output, screen)
}

/// The frames the installer painted: the stretches between the carriage
/// returns that separate one redraw from the next.
///
/// Both signals are needed, and neither is sufficient alone. A downloader
/// redraws in place and nothing else here does, but the line it redraws on can
/// also carry the preceding `download: <url>` notice, which is not a frame and
/// is longer than a terminal when the URL is a real release asset. Bar
/// characters alone are no better: the get-started block prints
/// `rocm install sdk  # ...`, which never redraws. Requiring a carriage return
/// and a bar character keeps each one out.
fn progress_frames(terminal_output: &str) -> Vec<&str> {
    terminal_output
        .lines()
        .filter(|line| line.contains('\r'))
        .flat_map(|line| line.split('\r'))
        .filter(|frame| frame.contains('#') || frame.contains('%'))
        .collect()
}

/// Rows of a rendered screen showing a drawn progress bar.
///
/// The carriage returns are gone by this point, consumed by the emulator, so
/// this matches on shape instead: a run of bar characters, which the
/// get-started block's single `#` cannot reach and the banner art never
/// contains.
fn progress_rows(screen: &str) -> Vec<&str> {
    screen
        .lines()
        .map(str::trim_end)
        .filter(|row| row.contains("###"))
        .collect()
}

/// Serve the signed dist over loopback and install from it under a pty.
fn install_under_pty(
    world: &mut E2eWorld,
    pty_cols: u16,
    columns_env: Option<&str>,
    invocation: Invocation,
) {
    let st = state(world);
    let dist_dir = st.dist_dir.clone();
    let install_dir = st.install_dir.clone();
    let public_key = st.public_key.clone();
    // Loopback rather than file://, so the installer runs the HTTP download
    // path that actually draws a bar.
    let server = e2e_cucumber::loopback_http::LoopbackServer::start(&dist_dir);
    let base = server.base_url();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        public_key.to_string_lossy().into_owned(),
    )];
    let no_path = [("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string())];
    let (raw, screen) = run_installer_pty(
        world,
        &install_dir,
        &base,
        &key_env,
        &no_path,
        PtyRun {
            pty_cols,
            columns_env,
            invocation,
        },
    );
    let st = state_mut(world);
    st.last_terminal_output = raw;
    st.last_terminal_screen = screen;
    st.last_pty_cols = pty_cols;
    drop(server);
}

/// Install under a pty with extra environment on top of the usual isolation.
fn install_with_env(
    world: &mut E2eWorld,
    pty_cols: u16,
    columns_env: Option<&str>,
    extra: &[(&str, String)],
) {
    let st = state(world);
    let dist_dir = st.dist_dir.clone();
    let install_dir = st.install_dir.clone();
    let public_key = st.public_key.clone();
    let server = e2e_cucumber::loopback_http::LoopbackServer::start(&dist_dir);
    let base = server.base_url();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        public_key.to_string_lossy().into_owned(),
    )];
    let mut env: Vec<(&str, String)> = vec![("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string())];
    env.extend(extra.iter().cloned());
    let (raw, screen) = run_installer_pty(
        world,
        &install_dir,
        &base,
        &key_env,
        &env,
        PtyRun {
            pty_cols,
            columns_env,
            invocation: Invocation::Direct,
        },
    );
    let st = state_mut(world);
    st.last_terminal_output = raw;
    st.last_terminal_screen = screen;
    st.last_pty_cols = pty_cols;
    drop(server);
}

#[when("the signed bundle is installed through a pseudo-terminal narrower than COLUMNS")]
async fn when_install_pty_stale_columns(world: &mut E2eWorld) {
    install_under_pty(
        world,
        PTY_COLS,
        Some(&STALE_COLUMNS.to_string()),
        Invocation::Direct,
    );
}

#[when("the signed bundle is installed through a terminal too narrow for a progress bar")]
async fn when_install_pty_narrow(world: &mut E2eWorld) {
    install_under_pty(world, NARROW_PTY_COLS, None, Invocation::Direct);
}

#[when("the signed bundle is installed with a zero-padded COLUMNS and no way to measure")]
async fn when_install_pty_zero_padded_columns(world: &mut E2eWorld) {
    // COLUMNS is the last source the width falls back to, so it is only
    // consulted when neither stty nor tput can answer. With a real pty, stty
    // answers first and this branch is unreachable: hide both tools.
    //
    // "080" passes a digits-only check but is an octal literal to POSIX
    // arithmetic, and dash aborts the whole script on it. Only a raw string can
    // express that, which is why columns_env is not a number.
    let path = shadow_path(world, &["stty", "tput"], &[]);
    install_with_env(world, PTY_COLS, Some("080"), &[("PATH", path)]);
}

#[then("every download progress frame stays within the terminal")]
async fn then_progress_fits_terminal(world: &mut E2eWorld) {
    let output = state(world).last_terminal_output.clone();
    let frames = progress_frames(&output);
    assert!(
        !frames.is_empty(),
        "the installer drew no progress at all under a pty:\n{output}"
    );
    let width = usize::from(state(world).last_pty_cols);
    // A frame wider than the terminal certainly wraps, and one exactly as wide
    // as it sits on the right margin, where terminals disagree about whether
    // the next write moves down a row. Either way the carriage return ending
    // the frame can land on a row below the bar's, so every later redraw paints
    // one row lower. Reject both.
    let overflowing: Vec<&&str> = frames
        .iter()
        .filter(|frame| frame.chars().count() >= width)
        .collect();
    assert!(
        overflowing.is_empty(),
        "{} of {} progress frames reach or exceed the {width}-column terminal, \
         so each redraw wraps onto a new row instead of replacing the last; \
         widest was {} columns:\n{output}",
        overflowing.len(),
        frames.len(),
        overflowing
            .iter()
            .map(|frame| frame.chars().count())
            .max()
            .unwrap_or(0),
    );
}

#[then("the finished screen shows one completed bar per download")]
async fn then_one_bar_per_download(world: &mut E2eWorld) {
    // Asserted against the rendered screen, not the byte stream. A bar that
    // overruns the margin is torn in two by the terminal, which leaves the
    // leftovers of every earlier redraw stranded on their own rows; none of
    // that exists in the bytes, where each redraw is just one over-wide frame.
    let screen = state(world).last_terminal_screen.clone();
    let rows = progress_rows(&screen);
    assert_eq!(
        rows.len(),
        EXPECTED_DOWNLOADS,
        "expected {EXPECTED_DOWNLOADS} progress rows on the finished screen, \
         one per download, but found {}. More than that means each redraw left \
         the previous bar behind instead of replacing it:\n{screen}",
        rows.len(),
    );
    // Every surviving row is a finished bar. A stack of wrapped redraws leaves
    // partial bars with no percentage, and a torn one leaves a stranded tail.
    let unfinished: Vec<&&str> = rows.iter().filter(|row| !row.contains("100.0%")).collect();
    assert!(
        unfinished.is_empty(),
        "{} of {} progress rows do not carry a whole 100.0%, so a bar was left \
         partially drawn or its percentage was torn across the margin: {:?}\n{screen}",
        unfinished.len(),
        rows.len(),
        unfinished,
    );
}

#[then("the installer reports that the terminal is too narrow for a progress bar")]
async fn then_narrow_notice(world: &mut E2eWorld) {
    // The notice is longer than this terminal is wide, so on the rendered
    // screen it is split across physical rows and no single row contains it.
    // Read it from the byte stream, which carries it whole, and keep the
    // screen for the question it alone can answer: was a bar drawn.
    let output = state(world).last_terminal_output.clone();
    assert!(
        output.contains("too narrow for a progress bar"),
        "a terminal too narrow to size a bar downloads quietly, which should \
         say so rather than look like a stall:\n{output}"
    );
    let screen = state(world).last_terminal_screen.clone();
    let rows = progress_rows(&screen);
    assert!(
        rows.is_empty(),
        "no progress bar should be drawn at {NARROW_PTY_COLS} columns, but the \
         screen carries {}: {rows:?}\n{screen}",
        rows.len(),
    );
}

/// A single directory that shadows `PATH`: a symlink to every executable
/// reachable on it, minus `remove`, plus a shim script for each `shims` entry.
///
/// Dropping whole directories cannot work here: the tools these scenarios need
/// out of the way live in `/usr/bin` beside `sh`, `tar`, `awk` and ~980 others
/// the installer and harness both need, so removing that directory leaves
/// nothing able to run. Shadowing individual names keeps everything else where
/// the installer expects it, and `command -v <name>` then genuinely misses.
///
/// Shims exist because some branches are only reachable when a tool answers a
/// particular way: a terminal that never had its size set reports `0 0`, which
/// no real pty here will do on demand.
fn shadow_path(world: &E2eWorld, remove: &[&str], shims: &[(&str, &str)]) -> String {
    let tag: String = remove
        .iter()
        .chain(shims.iter().map(|(name, _)| name))
        .copied()
        .collect::<Vec<_>>()
        .join("-");
    let farm = root(world).join("shadow-path").join(if tag.is_empty() {
        "none".to_owned()
    } else {
        tag
    });
    std::fs::create_dir_all(&farm).expect("failed to create the shadow PATH directory");
    let hidden: Vec<&str> = remove
        .iter()
        .chain(shims.iter().map(|(name, _)| name))
        .copied()
        .collect();
    for dir in std::env::var("PATH").unwrap_or_default().split(':') {
        if dir.is_empty() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            if hidden.iter().any(|name| file_name == *name) {
                continue;
            }
            let link = farm.join(&file_name);
            // First writer wins, so earlier PATH entries keep their precedence.
            if !link.exists() {
                #[cfg(unix)]
                {
                    let _ = std::os::unix::fs::symlink(entry.path(), &link);
                }
                // Only the @requires-os:linux progress scenarios build a shadow
                // PATH, so this arm never runs. It exists because the Windows
                // lifecycle lanes still compile this target, and a symlink is
                // the one piece here with no portable spelling.
                #[cfg(not(unix))]
                {
                    unreachable!("a shadow PATH is only built on Unix");
                }
            }
        }
    }
    for (name, body) in shims {
        let path = farm.join(name);
        let _ = std::fs::remove_file(&path);
        std::fs::write(&path, body).expect("failed to write a PATH shim");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("failed to make a PATH shim executable");
        }
    }
    for name in remove {
        assert!(
            !farm.join(name).exists(),
            "{name} is still resolvable through the shadow PATH"
        );
    }
    farm.to_string_lossy().into_owned()
}

#[when("the signed bundle is installed through a pseudo-terminal with curl unavailable")]
async fn when_install_pty_without_curl(world: &mut E2eWorld) {
    assert!(
        which_on_path("wget").is_some(),
        "this scenario covers the installer's wget branch and the host has no \
         wget; install it or the branch goes untested"
    );
    let st = state(world);
    let dist_dir = st.dist_dir.clone();
    let install_dir = st.install_dir.clone();
    let public_key = st.public_key.clone();
    let server = e2e_cucumber::loopback_http::LoopbackServer::start(&dist_dir);
    let base = server.base_url();
    let key_env = [(
        "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
        public_key.to_string_lossy().into_owned(),
    )];
    let extra = [
        ("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string()),
        ("PATH", shadow_path(world, &["curl"], &[])),
    ];
    let (raw, screen) = run_installer_pty(
        world,
        &install_dir,
        &base,
        &key_env,
        &extra,
        PtyRun {
            pty_cols: PTY_COLS,
            columns_env: Some(&STALE_COLUMNS.to_string()),
            invocation: Invocation::Direct,
        },
    );
    let st = state_mut(world);
    st.last_terminal_output = raw;
    st.last_terminal_screen = screen;
    st.last_pty_cols = PTY_COLS;
    drop(server);
}

/// First directory on `PATH` holding `name`, or `None`.
///
/// Splits on `:`, so this is Unix-shaped. Every caller sits behind a
/// `@requires-os:linux` scenario; it compiles on Windows but would not find
/// anything there.
fn which_on_path(name: &str) -> Option<PathBuf> {
    std::env::var("PATH").ok().and_then(|path| {
        path.split(':')
            .map(|dir| Path::new(dir).join(name))
            .find(|candidate| candidate.exists())
    })
}

#[then("the download prints no request logging around the bar")]
async fn then_no_request_logging(world: &mut E2eWorld) {
    let output = state(world).last_terminal_output.clone();
    // wget's default verbosity narrates every step of the request, which lands
    // interleaved with the progress bar. These lines are what -nv drops while
    // still leaving the bar, and still reporting a failure's reason.
    for noise in ["Connecting to", "HTTP request sent", "Length:"] {
        assert!(
            !output.contains(noise),
            "{noise:?} appears around the progress bar, so the downloader is \
             narrating the request instead of just drawing the bar:\n{output}"
        );
    }
}

// ── Pull request channel (`pr-<number>`) ───────────────────────────────
//
// The installers' `pr-<number>` channel installs the bundle CI built for a
// pull request. The real thing needs a signed-in GitHub CLI and a live run, so
// these scenarios plant the `fake-gh` stand-in (see `src/bin/fake-gh.rs`) in
// front of `PATH`, and a bundle packaged unsigned, as CI packages it.

/// The head commit the stand-in reports for the pull request.
const PR_HEAD_COMMIT: &str = "53546b007a85445a2466b28447307992733829c9";

/// The distribution name CI gives a pull request bundle on this platform.
const fn pr_dist_name() -> &'static str {
    if cfg!(windows) {
        "rocm-cli-pr-windows-amd64"
    } else {
        "rocm-cli-pr-linux-amd64"
    }
}

/// Package the pull request bundle unsigned, the way CI does, and return the
/// directory holding the archive and its checksum sidecar: what a downloaded
/// workflow artifact contains.
fn package_pr_bundle(world: &E2eWorld) -> PathBuf {
    let out_dir = root(world).join("pr-dist");
    let mut cmd = xtask_command();
    cmd.args(["package", pr_dist_name()])
        .arg(&out_dir)
        .current_dir(workspace_root())
        .env("ROCM_BIN_DIR", release_bin_dir())
        .env_remove("ROCM_CLI_REQUIRE_SIGNATURE")
        .env_remove("ROCM_CLI_SIGNING_PRIVATE_KEY_PATH")
        .env_remove("ROCM_CLI_SIGNING_PRIVATE_KEY_PEM");
    let output = cmd.output().expect("failed to run xtask package");
    assert!(
        output.status.success(),
        "packaging the pull request bundle failed:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let artifact = root(world).join("pr-artifact");
    std::fs::create_dir_all(&artifact).expect("failed to create the artifact directory");
    let archive = archive_name(pr_dist_name());
    for name in [archive.clone(), format!("{archive}.sha256")] {
        std::fs::copy(out_dir.join(&name), artifact.join(&name))
            .unwrap_or_else(|e| panic!("packaged pull request bundle lacks {name}: {e}"));
    }
    artifact
}

/// A workflow run `fake-gh` reports for the pull request's head commit.
struct CiRun {
    id: u32,
    /// Artifacts the run still has, and expired ones it also lists.
    live: u32,
    expired: u32,
    /// The `<status> <conclusion>` it reports, `-` for no conclusion yet.
    state: &'static str,
    /// The workflow file the run belongs to.
    workflow: &'static str,
}

const CI_WORKFLOW: &str = ".github/workflows/ci.yml";

impl CiRun {
    const fn ci(id: u32, live: u32, expired: u32, state: &'static str) -> Self {
        Self {
            id,
            live,
            expired,
            state,
            workflow: CI_WORKFLOW,
        }
    }
}

/// Plant `fake-gh` with the given runs, newest first, and the bundle
/// `gh run download` hands out.
fn plant_gh_stub(world: &mut E2eWorld, runs: &[CiRun], bundle: Option<&Path>) {
    let stub = root(world).join("gh-stub");
    let bin = stub.join("bin");
    std::fs::create_dir_all(stub.join("bundle")).expect("failed to create the gh stub directory");
    crate::install_fixture_binary("fake-gh", &installed_binary(&bin, "gh"));
    std::fs::write(stub.join("head"), format!("{PR_HEAD_COMMIT}\n")).expect("write head");
    let mut listing = String::new();
    for run in runs {
        let _ = writeln!(listing, "{} {} {}", run.id, run.state, run.workflow);
    }
    std::fs::write(stub.join("runs"), listing).expect("write runs");
    for run in runs {
        std::fs::write(
            stub.join(format!("artifacts-{}", run.id)),
            format!("{}\n", run.live),
        )
        .expect("write artifact count");
        std::fs::write(
            stub.join(format!("expired-{}", run.id)),
            format!("{}\n", run.expired),
        )
        .expect("write expired count");
    }
    if let Some(bundle) = bundle {
        for entry in std::fs::read_dir(bundle).expect("read the pull request artifact") {
            let entry = entry.expect("artifact entry");
            std::fs::copy(entry.path(), stub.join("bundle").join(entry.file_name()))
                .expect("copy into the gh stub bundle");
        }
    }
    state_mut(world).gh_stub_dir = Some(stub);
}

#[given("CI built a bundle for pull request 1048 whose newest run has expired")]
async fn given_pr_bundle_newest_expired(world: &mut E2eWorld) {
    let artifact = package_pr_bundle(world);
    // Newest first. A newer run of another workflow has a live artifact, which
    // only the workflow filter keeps out; the newest CI run's builds have
    // expired, which only the expiry filter keeps out; the run that is used is
    // still running (its build job is done), so it has no conclusion yet.
    plant_gh_stub(
        world,
        &[
            CiRun {
                workflow: ".github/workflows/codeql.yml",
                ..CiRun::ci(3500, 1, 0, "completed success")
            },
            CiRun::ci(3003, 0, 2, "completed failure"),
            CiRun::ci(2002, 1, 0, "in_progress -"),
            CiRun::ci(1001, 1, 0, "completed success"),
        ],
        Some(&artifact),
    );
}

#[given("CI has only expired builds for pull request 1048")]
async fn given_pr_builds_all_expired(world: &mut E2eWorld) {
    plant_gh_stub(
        world,
        &[
            CiRun::ci(4004, 0, 1, "completed success"),
            CiRun::ci(3003, 0, 1, "completed failure"),
        ],
        None,
    );
}

#[given("a GitHub CLI stand-in that knows no pull requests")]
async fn given_pr_unknown(world: &mut E2eWorld) {
    plant_gh_stub(world, &[], None);
    let stub = state(world).gh_stub_dir.clone().expect("planted above");
    std::fs::remove_file(stub.join("head")).expect("remove the head commit");
}

#[given("CI has not run for pull request 1048")]
async fn given_pr_no_ci_run(world: &mut E2eWorld) {
    // The pull request exists and has a head commit, but no run was made for it.
    plant_gh_stub(world, &[], None);
}

#[given("the GitHub CLI is not installed")]
async fn given_gh_missing(world: &mut E2eWorld) {
    // Only the call log is wanted from the stub directory: no `gh` is planted,
    // so any call the installer made would fail to run rather than be logged,
    // and the installer's own check for the command is what must refuse.
    let stub = root(world).join("gh-stub");
    std::fs::create_dir_all(stub.join("bin")).expect("failed to create the gh stub directory");
    let st = state_mut(world);
    st.gh_stub_dir = Some(stub);
    st.gh_missing = true;
}

/// `PATH` with no `gh` on it, for the scenario where the machine has none.
///
/// On Unix `gh` is hidden by name, because it can share `/usr/bin` with the
/// tools the installer needs. On Windows the GitHub CLI installs into a
/// directory of its own, so dropping every directory that holds one is enough.
fn path_without_gh(world: &E2eWorld) -> String {
    #[cfg(unix)]
    {
        shadow_path(world, &["gh"], &[])
    }
    #[cfg(not(unix))]
    {
        let _ = world;
        let kept: Vec<PathBuf> =
            std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
                .filter(|dir| {
                    !["gh.exe", "gh.cmd", "gh.bat", "gh.ps1"]
                        .iter()
                        .any(|name| dir.join(name).exists())
                })
                .collect();
        std::env::join_paths(kept)
            .expect("join PATH")
            .to_string_lossy()
            .into_owned()
    }
}

#[when("the checksum sidecar of the pull request bundle is corrupted")]
async fn when_corrupt_pr_checksum(world: &mut E2eWorld) {
    let stub = state(world)
        .gh_stub_dir
        .clone()
        .expect("a CI stub must be planted first");
    let sha = stub
        .join("bundle")
        .join(format!("{}.sha256", archive_name(pr_dist_name())));
    std::fs::write(&sha, format!("{}\n", "0".repeat(64)))
        .expect("failed to corrupt the checksum sidecar");
}

/// How a pull request channel install is asked to treat signatures.
#[derive(Clone, Copy)]
enum PrSignature {
    /// Nothing asked: the channel must install on the checksum alone.
    NotAsked,
    /// `ROCM_CLI_REQUIRE_SIGNATURE=1`, with no key supplied.
    Required,
    /// The scenario's generated public key is supplied.
    PublicKey,
}

#[when("the pull request channel pr-1048 is installed")]
async fn when_install_pr_channel(world: &mut E2eWorld) {
    install_pr_channel(world, "pr-1048", PrSignature::NotAsked);
}

#[when("the pull request channel pr-1048 is installed requiring a signature")]
async fn when_install_pr_channel_requiring_signature(world: &mut E2eWorld) {
    install_pr_channel(world, "pr-1048", PrSignature::Required);
}

#[when("the pull request channel pr-1048 is installed with the public key file")]
async fn when_install_pr_channel_with_key(world: &mut E2eWorld) {
    install_pr_channel(world, "pr-1048", PrSignature::PublicKey);
}

#[when("the pull request channel pr-1048 is installed with a download base")]
async fn when_install_pr_channel_with_download_base(world: &mut E2eWorld) {
    install_pr_channel_with(
        world,
        "pr-1048",
        PrSignature::NotAsked,
        "http://127.0.0.1:9/dist",
        None,
    );
}

#[when("the channel pr-abc is installed")]
async fn when_install_pr_channel_malformed(world: &mut E2eWorld) {
    install_pr_channel(world, "pr-abc", PrSignature::NotAsked);
}

/// Install `pr-1048` with one environment switch set to `value` exactly as
/// written, whichever spelling the scenario names. It is applied after the
/// harness's own settings, so it replaces the one the harness would have set.
#[when(expr = "the pull request channel pr-1048 is installed with {word} set to {string}")]
async fn when_install_pr_channel_with_switch(world: &mut E2eWorld, name: String, value: String) {
    install_pr_channel_with(
        world,
        "pr-1048",
        PrSignature::NotAsked,
        "",
        Some((name.as_str(), value.as_str())),
    );
}

fn install_pr_channel(world: &mut E2eWorld, channel: &str, signature: PrSignature) {
    // No download base: the channel takes its build from CI and refuses one.
    install_pr_channel_with(world, channel, signature, "", None);
}

fn install_pr_channel_with(
    world: &mut E2eWorld,
    channel: &str,
    signature: PrSignature,
    download_base: &str,
    switch: Option<(&str, &str)>,
) {
    let st = state(world);
    let stub = st
        .gh_stub_dir
        .clone()
        .expect("a CI stub must be planted first");
    let install_dir = st.install_dir.clone();
    let home = st.home_dir.clone();
    let public_key = st.public_key.to_string_lossy().into_owned();
    let mut cmd = installer_command(&workspace_root(), channel);
    // The lookup goes to the default repository the stand-in serves, whatever
    // the machine running the suite has set.
    cmd.env_remove("ROCM_CLI_GITHUB_REPO")
        .env_remove("FAKE_GH_REPO");
    let path_value = if st.gh_missing {
        path_without_gh(world)
    } else {
        let mut path = vec![stub.join("bin")];
        path.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        std::env::join_paths(path)
            .expect("join PATH")
            .to_string_lossy()
            .into_owned()
    };
    let mut extra = vec![
        ("PATH", path_value),
        ("FAKE_GH_DIR", stub.to_string_lossy().into_owned()),
        ("ROCM_CLI_UPDATE_SHELL_PATH", "0".to_string()),
        ("ROCM_CLI_UPDATE_USER_PATH", "0".to_string()),
        (
            "ROCM_CLI_CONFIG_DIR",
            home.join(".rocm").to_string_lossy().into_owned(),
        ),
        // The harness asks for a signature on every install; a pull request
        // bundle is not signed, and the channel must not need one unless the
        // scenario asks for it.
        (
            "ROCM_CLI_REQUIRE_SIGNATURE",
            match signature {
                PrSignature::Required => "1",
                PrSignature::NotAsked | PrSignature::PublicKey => "0",
            }
            .to_string(),
        ),
    ];
    if let Some((name, value)) = switch {
        // install.ps1 skips the user PATH when either PATH switch is off, and the
        // harness turns both off above. A scenario about one of them has to leave
        // the other on, or what it sets could never change the outcome.
        match name {
            "ROCM_CLI_UPDATE_USER_PATH" => {
                extra.push(("ROCM_CLI_UPDATE_SHELL_PATH", "1".to_string()));
            }
            "ROCM_CLI_UPDATE_SHELL_PATH" => {
                extra.push(("ROCM_CLI_UPDATE_USER_PATH", "1".to_string()));
            }
            _ => {}
        }
        extra.push((name, value.to_string()));
    }
    let key_env: &[(&str, String)] = match signature {
        PrSignature::PublicKey => &[("ROCM_CLI_SIGNING_PUBLIC_KEY_PATH", public_key)],
        PrSignature::NotAsked | PrSignature::Required => &[],
    };
    let (out, ok) = run_installer_command(
        world,
        cmd,
        &workspace_root(),
        &install_dir,
        download_base,
        key_env,
        &extra,
    );
    let st = state_mut(world);
    st.last_output = out;
    st.last_rc = i32::from(!ok);
}

/// The stand-in's call log.
fn gh_calls(world: &E2eWorld) -> String {
    let stub = state(world)
        .gh_stub_dir
        .as_ref()
        .expect("a CI stub was planted");
    std::fs::read_to_string(stub.join("calls")).unwrap_or_default()
}

#[then("the installer names pull request 1048 and the CI run it installed from")]
async fn then_pr_named(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    for expected in [
        "channel: pr-1048",
        "pull request: #1048 at 53546b0",
        "CI run: 2002 (in_progress/-)",
    ] {
        assert!(
            out.contains(expected),
            "installer output lacks `{expected}`:\n{out}"
        );
    }
}

#[when("the signed bundle is installed by piping the installer into a shell")]
async fn when_install_pty_piped(world: &mut E2eWorld) {
    install_under_pty(world, WIDE_PTY_COLS, None, Invocation::PipedIntoShell);
}

#[when("the signed bundle is installed where the terminal reports no size")]
async fn when_install_pty_unsized(world: &mut E2eWorld) {
    // A pty that never had its window size set reports `0 0`. No real pty here
    // will do that on demand, so stand in a stty that says so.
    //
    // tput is deliberately left available, and the terminal is deliberately not
    // 80 columns wide. Treating the 0 as a width suppresses the bar, but a
    // later guard would then rescue it to the 80-column default, which at this
    // suite's usual width is indistinguishable from success. Falling through to
    // tput instead yields the terminal's real width, so the two outcomes differ
    // and the assertion can tell them apart.
    let path = shadow_path(world, &[], &[("stty", "#!/bin/sh\nprintf '0 0\\n'\n")]);
    install_with_env(world, WIDE_PTY_COLS, None, &[("PATH", path)]);
}

#[then("each completed bar spans the measured terminal width")]
async fn then_bar_spans_terminal(world: &mut E2eWorld) {
    let st = state(world);
    let screen = st.last_terminal_screen.clone();
    let cols = usize::from(st.last_pty_cols);
    let expected = cols - 1;
    let rows = progress_rows(&screen);
    assert!(
        !rows.is_empty(),
        "the installer drew no progress bar at all:\n{screen}"
    );
    // The width is the assertion. A bar drawn to some other width still fits
    // the terminal and still redraws in place, so the width check alone cannot
    // see it, yet it means the measurement came from somewhere other than this
    // terminal: ncurses answers 80 when it is asked about a pipe rather than
    // the real descriptor.
    let wrong: Vec<(usize, &&str)> = rows
        .iter()
        .map(|row| (row.chars().count(), row))
        .filter(|(len, _)| *len != expected)
        .collect();
    assert!(
        wrong.is_empty(),
        "a completed bar should span {expected} of this terminal's {cols} \
         columns, reserving only the last; got widths {:?}. A narrower bar \
         means the width was not read from this terminal:\n{screen}",
        wrong.iter().map(|(len, _)| *len).collect::<Vec<_>>(),
    );
}

#[then("the installer still draws a progress bar")]
async fn then_bar_still_drawn(world: &mut E2eWorld) {
    // Asserted on the byte stream, not a rendered screen: a pty that never had
    // a size cannot be drawn into meaningfully, and the question here is only
    // whether the installer gave up on progress or not.
    let output = state(world).last_terminal_output.clone();
    let frames = progress_frames(&output);
    assert!(
        !frames.is_empty(),
        "an unsized terminal reports 0 columns, which means unmeasured rather \
         than unusably narrow; the installer should still draw a bar at a \
         fallback width instead of downloading in silence:\n{output}"
    );
}

#[then("the installer says the build is unsigned and verifies no signature")]
async fn then_pr_unsigned(world: &mut E2eWorld) {
    let out = &state(world).last_output;
    assert!(
        out.contains("unsigned build"),
        "installer did not warn the build is unsigned:\n{out}"
    );
    assert!(
        !out.contains("signature verified"),
        "a pull request bundle was verified against a signing key:\n{out}"
    );
}

#[then("only the newest unexpired run was downloaded")]
async fn then_pr_downloaded_newest_unexpired(world: &mut E2eWorld) {
    let calls = gh_calls(world);
    let downloads: Vec<&str> = calls
        .lines()
        .filter(|l| l.starts_with("downloaded "))
        .collect();
    assert_eq!(
        downloads,
        ["downloaded 2002"],
        "expected one download, from run 2002:\n{calls}"
    );
}

#[then("the install fails reporting no downloadable build for pull request 1048")]
async fn then_pr_no_build(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    for expected in ["no downloadable", "build for pull request #1048", "7 days"] {
        assert!(
            st.last_output.contains(expected),
            "installer output lacks `{expected}`:\n{}",
            st.last_output
        );
    }
}

#[then("the install fails because a signature cannot be required for a pull request build")]
async fn then_pr_signature_cannot_be_required(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    assert!(
        st.last_output
            .contains("a signature cannot be required for the pr-1048 channel"),
        "installer output lacks the refusal:\n{}",
        st.last_output
    );
    // Naming a key would send the user to a second failure: CI signs nothing.
    assert!(
        !st.last_output.contains("ROCM_CLI_SIGNING_PUBLIC_KEY"),
        "the refusal points at a key, which cannot help:\n{}",
        st.last_output
    );
}

#[then("the install fails reporting no CI run was found for pull request 1048")]
async fn then_pr_no_ci_run(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    assert!(
        st.last_output
            .contains("no CI run found for pull request #1048"),
        "installer output lacks the missing-run refusal:\n{}",
        st.last_output
    );
}

#[then("the install fails reporting the GitHub CLI is missing")]
async fn then_gh_missing(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    assert!(
        st.last_output.contains("missing required command: gh"),
        "installer output lacks the missing-command refusal:\n{}",
        st.last_output
    );
}

#[then("the install fails because a download base cannot be used with a pull request build")]
async fn then_pr_download_base_refused(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    assert!(
        st.last_output
            .contains("ROCM_CLI_DOWNLOAD_BASE cannot be combined with the pr-1048 channel"),
        "installer output lacks the download-base refusal:\n{}",
        st.last_output
    );
}

#[then("the install fails reporting that pull request 1048 could not be found")]
async fn then_pr_unknown(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    assert!(
        st.last_output
            .contains("could not look up pull request #1048"),
        "installer output lacks the lookup failure:\n{}",
        st.last_output
    );
}

#[then("the install fails reporting that pr-abc is not a pull request channel")]
async fn then_pr_channel_malformed(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    assert!(
        st.last_output.contains("invalid channel: pr-abc"),
        "installer output lacks the malformed-channel refusal:\n{}",
        st.last_output
    );
}

#[then(
    expr = "the install fails naming {word} and the value {string} as not a recognised switch value"
)]
async fn then_install_refuses_switch_value(world: &mut E2eWorld, name: String, value: String) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    let expected = format!("invalid value for {name}: '{value}'");
    assert!(
        st.last_output.contains(&expected),
        "installer output lacks `{expected}`:\n{}",
        st.last_output
    );
    // The refusal has to tell the user what would have been accepted.
    assert!(
        st.last_output.contains("1, true, yes or on")
            && st.last_output.contains("0, false, no or off"),
        "the refusal does not list the accepted values:\n{}",
        st.last_output
    );
}

#[then("the installer does not touch the user PATH")]
async fn then_user_path_untouched(world: &mut E2eWorld) {
    let st = state(world);
    assert_eq!(st.last_rc, 0, "the install failed:\n{}", st.last_output);
    // The installer prints the first line when it changes the user PATH and the
    // second when the directory was already on it: neither happens when the
    // switch is off.
    for line in ["user PATH updated", "user PATH already configured"] {
        assert!(
            !st.last_output.contains(line),
            "the installer reported `{line}` although the switch was off:\n{}",
            st.last_output
        );
    }
}

#[then("gh was never called")]
async fn then_gh_never_called(world: &mut E2eWorld) {
    let calls = gh_calls(world);
    assert!(
        calls.trim().is_empty(),
        "the installer reached gh for a refused channel:\n{calls}"
    );
}

#[then("the install fails because the pull request bundle has no signature")]
async fn then_pr_bundle_unsigned(world: &mut E2eWorld) {
    let st = state(world);
    assert_ne!(st.last_rc, 0, "the install succeeded:\n{}", st.last_output);
    assert!(
        st.last_output
            .contains("required signature sidecar is missing"),
        "installer output lacks the missing-signature failure:\n{}",
        st.last_output
    );
}

#[then("nothing was downloaded from CI")]
async fn then_pr_nothing_downloaded(world: &mut E2eWorld) {
    let calls = gh_calls(world);
    assert!(
        !calls.contains("downloaded"),
        "a build was downloaded:\n{calls}"
    );
}

/// The file the `..` record entry of `lifecycle-64` points at: the install
/// directory's sibling, one level above it.
fn file_outside_install_dir(install_dir: &Path) -> PathBuf {
    install_dir
        .parent()
        .expect("install dir has a parent")
        .join("outside-install-dir.txt")
}

/// The record entry spelled with `..`, as a corrupted or hand-edited record
/// would carry it: it names the sibling file by climbing out of the install
/// directory.
fn dotdot_record_entry(install_dir: &Path) -> String {
    format!("{}/../outside-install-dir.txt", install_dir.display())
}

#[when("a recorded entry climbs out of the install directory with .. to a file beside it")]
async fn when_record_dotdot_entry(world: &mut E2eWorld) {
    let install_dir = state(world).install_dir.clone();
    let victim = file_outside_install_dir(&install_dir);
    std::fs::write(&victim, b"keep").expect("failed to write the file outside the install dir");
    let manifest = install_dir.join(".rocm-cli-manifest");
    let mut contents = std::fs::read_to_string(&manifest).unwrap_or_default();
    let _ = writeln!(contents, "{}", dotdot_record_entry(&install_dir));
    std::fs::write(&manifest, contents).expect("failed to append to manifest");
}

#[then("the installer reports skipping the recorded entry outside the install directory")]
async fn then_skipped_outside_entry(world: &mut E2eWorld) {
    let st = state(world);
    let expected = format!(
        "skipping manifest entry that is not a file inside install dir: {}",
        dotdot_record_entry(&st.install_dir)
    );
    assert!(
        st.last_output.contains(&expected),
        "installer did not report skipping the entry:\n{}",
        st.last_output
    );
}

#[then("the file outside the install directory is still there")]
async fn then_outside_file_kept(world: &mut E2eWorld) {
    let victim = file_outside_install_dir(&state(world).install_dir);
    assert_eq!(
        std::fs::read(&victim).unwrap_or_default(),
        b"keep",
        "the reinstall deleted or changed a file outside the install dir: {}",
        victim.display()
    );
}
