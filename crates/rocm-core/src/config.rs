// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The unified `rocm-cli` config and its nested sections.
//!
//! `RocmCliConfig`: engine/provider/watcher/telemetry/permissions/setup
//! knobs (including `WatcherMode`, the persisted watcher-review-mode enum, and
//! the built-in watcher catalog, `BuiltinWatcherSpec`/`builtin_watcher(s)`,
//! whose entries carry a default `WatcherMode`), and the rocm-dash dashboard
//! sub-config (daemon + TUI), including its one-shot legacy-TOML migration.
//!
//! Production code changes `config.json` only under [`ConfigLock`], taken with
//! `RocmCliConfig::update` or `RocmCliConfig::lock`. This module imports nothing
//! from `automation.rs`, which reads `WatcherMode` from here.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::user_runtime_dir;
use crate::{AppPaths, FileLock};

/// Automation watcher review mode: how much autonomy a watcher has to act on
/// its own trigger without a human approving first.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WatcherMode {
    Observe,
    Propose,
    Contained,
}

impl WatcherMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Observe => "observe",
            Self::Propose => "propose",
            Self::Contained => "contained",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BuiltinWatcherSpec {
    pub id: &'static str,
    pub summary: &'static str,
    pub trigger: &'static str,
    pub default_mode: WatcherMode,
    pub actions: &'static [&'static str],
}

const BUILTIN_WATCHERS: &[BuiltinWatcherSpec] = &[
    BuiltinWatcherSpec {
        id: "therock-update",
        summary: "Emit scheduled TheRock update reminders and proposals.",
        trigger: "schedule: every 6h",
        default_mode: WatcherMode::Observe,
        actions: &["remind_update_check", "queue_update_proposal"],
    },
    BuiltinWatcherSpec {
        id: "server-recover",
        summary: "Observe or restart failed managed services when restart metadata exists.",
        trigger: "event: managed_service_failed",
        default_mode: WatcherMode::Contained,
        actions: &["collect_failure_snapshot", "restart_managed_service"],
    },
    BuiltinWatcherSpec {
        id: "gpu-metrics",
        summary: "Record read-only local amd-smi GPU telemetry availability; no proposals or mutations.",
        trigger: "event: gpu.metrics availability/unavailability",
        default_mode: WatcherMode::Observe,
        actions: &["record_gpu_metrics"],
    },
    BuiltinWatcherSpec {
        id: "cache-warm",
        summary: "Queue reviewed artifact prefetch proposals for registry model artifacts.",
        trigger: "event: cache.warm",
        default_mode: WatcherMode::Propose,
        actions: &["queue_prefetch_proposal"],
    },
    BuiltinWatcherSpec {
        id: "driver-upgrade",
        summary: "Queue reviewed read-only driver install plans when a local driver update signal is received.",
        trigger: "event: update.available component=driver",
        default_mode: WatcherMode::Propose,
        actions: &["prepare_driver_plan"],
    },
    BuiltinWatcherSpec {
        id: "gpu-thermal-protect",
        summary: "Queue reviewed stop-serving proposals when GPU temperature or memory pressure is high.",
        trigger: "event: gpu.thermal_pressure or gpu.memory_pressure",
        default_mode: WatcherMode::Propose,
        actions: &["queue_stop_server_proposal"],
    },
];

pub const fn builtin_watchers() -> &'static [BuiltinWatcherSpec] {
    BUILTIN_WATCHERS
}

pub fn builtin_watcher(id: &str) -> Option<&'static BuiltinWatcherSpec> {
    builtin_watchers().iter().find(|watcher| watcher.id == id)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineUserConfig {
    #[serde(default)]
    pub preferred_runtime_id: Option<String>,
    #[serde(default)]
    pub preferred_env_id: Option<String>,
    #[serde(default)]
    pub last_installed_runtime_id: Option<String>,
    #[serde(default)]
    pub last_installed_env_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WatcherUserConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub mode: Option<WatcherMode>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AutomationsConfig {
    #[serde(default)]
    pub daemon_enabled: bool,
    #[serde(default)]
    pub watchers: BTreeMap<String, WatcherUserConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProviderUserConfig {
    #[serde(default)]
    pub enabled: bool,
}

pub const TELEMETRY_MODE_LOCAL: &str = "local";
pub const TELEMETRY_MODE_OFF: &str = "off";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryConfig {
    #[serde(default = "default_telemetry_mode")]
    pub mode: String,
}

pub const PERMISSIONS_MODE_ASK: &str = "ask";
pub const PERMISSIONS_MODE_FULL_ACCESS: &str = "full_access";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermissionsConfig {
    #[serde(default = "default_permissions_mode")]
    pub mode: String,
}

impl Default for PermissionsConfig {
    fn default() -> Self {
        Self {
            mode: PERMISSIONS_MODE_ASK.to_owned(),
        }
    }
}

impl PermissionsConfig {
    pub fn mode_label(&self) -> &str {
        let mode = self.mode.trim();
        if mode.eq_ignore_ascii_case(PERMISSIONS_MODE_FULL_ACCESS) {
            PERMISSIONS_MODE_FULL_ACCESS
        } else {
            PERMISSIONS_MODE_ASK
        }
    }

    pub fn full_access_enabled(&self) -> bool {
        self.mode_label() == PERMISSIONS_MODE_FULL_ACCESS
    }
}

fn default_permissions_mode() -> String {
    PERMISSIONS_MODE_ASK.to_owned()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SetupConfig {
    /// Described in: `rocm setup status`/`reset` output, their `--help` doc
    /// comments, README.md's Setup section, docs/manual-testing.md, and the
    /// module doc comment in `crates/rocm-dash-tui/src/ui/onboarding.rs`. Nothing reads this to
    /// auto-open onboarding — grep this field, not a phrase, before touching
    /// any of those surfaces.
    #[serde(default)]
    pub completed: bool,
    #[serde(default)]
    pub therock_venv: Option<PathBuf>,
    #[serde(default)]
    pub cli_install_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ManagedToolConfig {
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default)]
    pub managed: bool,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            mode: TELEMETRY_MODE_LOCAL.to_owned(),
        }
    }
}

impl TelemetryConfig {
    pub fn mode_label(&self) -> &str {
        let mode = self.mode.trim();
        if mode.is_empty() {
            TELEMETRY_MODE_LOCAL
        } else {
            mode
        }
    }

    pub fn local_inspection_enabled(&self) -> bool {
        self.mode_label().eq_ignore_ascii_case(TELEMETRY_MODE_LOCAL)
    }

    pub fn known_mode(&self) -> bool {
        self.mode_label().eq_ignore_ascii_case(TELEMETRY_MODE_LOCAL)
            || self.mode_label().eq_ignore_ascii_case(TELEMETRY_MODE_OFF)
    }
}

fn default_telemetry_mode() -> String {
    TELEMETRY_MODE_LOCAL.to_owned()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RocmCliConfig {
    #[serde(default)]
    pub default_engine: Option<String>,
    #[serde(default)]
    pub default_runtime_id: Option<String>,
    #[serde(default)]
    pub active_runtime_key: Option<String>,
    #[serde(default)]
    pub previous_runtime_key: Option<String>,
    #[serde(default)]
    pub planner_provider: Option<String>,
    /// Described in: `rocm setup status`/`reset` output, their `--help` doc
    /// comments, README.md's Setup section, docs/manual-testing.md, and the
    /// module doc comment in `crates/rocm-dash-tui/src/ui/onboarding.rs`. Nothing reads this to
    /// auto-open onboarding — grep this field, not a phrase, before touching
    /// any of those surfaces.
    #[serde(default)]
    pub onboarding_dismissed: bool,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    #[serde(default)]
    pub permissions: PermissionsConfig,
    #[serde(default)]
    pub setup: SetupConfig,
    #[serde(default)]
    pub tools: BTreeMap<String, ManagedToolConfig>,
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderUserConfig>,
    #[serde(default)]
    pub engines: BTreeMap<String, EngineUserConfig>,
    #[serde(default)]
    pub automations: AutomationsConfig,
    /// rocm-dash telemetry/dashboard knobs. Nested as a sub-config
    /// so it never collides with the rocm-cli `telemetry` analytics policy on
    /// rebase. Every field defaults, so the section is fully optional.
    #[serde(default)]
    pub dashboard: DashboardConfig,
}

// ===== rocm-dash dashboard sub-config =====
//
// Additive nesting under the canonical `RocmCliConfig`. The rocm-cli
// `TelemetryConfig { mode }` is an analytics opt-in *policy*; this
// `DashboardConfig` is the operational *spec* (listen address + tick cadence +
// chat endpoint). They are deliberately separate axes and never share a field.
// Pure `with_*()` transforms are scoped to this sub-config only — rocm-cli's own
// config keeps its in-place `&mut` mutation convention untouched.

fn default_dashboard_socket() -> String {
    // Choose a socket location whose *parent* directory is always user-owned so
    // that run_unix can tighten it to 0o700 without EPERM. See
    // `runtime::user_runtime_dir` for the precedence. This resolver is mirrored
    // in `rocm-dash-core` so the canonical `rocm` config and a standalone
    // `rocm-dash` config resolve to the same place; keep the two in sync.
    let path = dashboard_socket_path(
        std::env::var_os("XDG_RUNTIME_DIR"),
        std::env::var_os("HOME"),
        // An empty `USER` must fall through to `LOGNAME`, not short-circuit it.
        std::env::var("USER")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var("LOGNAME").ok().filter(|v| !v.is_empty())),
        std::env::temp_dir(),
    );
    format!("unix:{}", path.display())
}

/// Pure core of [`default_dashboard_socket`]: resolve the socket path from
/// explicit env inputs so the precedence is testable without mutating
/// process-global env vars (unsafe and racy under parallel tests in edition
/// 2024). Precedence:
///
/// 1. `$XDG_RUNTIME_DIR` — already mode `0700` on systemd systems, ideal.
/// 2. `$HOME/.rocm/data/telemetry` — standard per-user data dir.
/// 3. `temp_dir()/rocm-<user>` — user-named subdir so the parent is something we
///    create and own, not `/tmp` itself.
///
/// The tier chain itself lives in [`crate::user_runtime_dir`], which the Lemonade
/// engine also uses to synthesize a runtime directory for its child process.
/// Only tier 2 needs the `telemetry` leaf: tiers 1 and 3 are already per-user
/// runtime directories, so the socket sits directly in them.
fn dashboard_socket_path(
    xdg_runtime_dir: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
    user: Option<String>,
    temp_dir: std::path::PathBuf,
) -> std::path::PathBuf {
    user_runtime_dir(xdg_runtime_dir, home, user, temp_dir, "telemetry", "").join("rocmdashd.sock")
}

fn default_dashboard_listen() -> String {
    default_dashboard_socket()
}

fn default_dashboard_connect() -> String {
    default_dashboard_socket()
}

fn default_dashboard_theme() -> String {
    "default-dark".to_owned()
}

const fn default_gpu_tick_secs() -> f64 {
    1.0
}

const fn default_discovery_tick_secs() -> f64 {
    5.0
}

const fn default_instance_tick_secs() -> f64 {
    2.0
}

fn default_dashboard_lemonade_host() -> String {
    "127.0.0.1".to_owned()
}

const fn default_dashboard_lemonade_port() -> u16 {
    13305
}

const fn default_dashboard_enable_lemonade() -> bool {
    true
}

/// Telemetry daemon operational spec. Tick cadences are stored as f64 seconds in
/// the unified JSON config; use the `*_tick()` accessors for `Duration`s.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DashboardDaemonConfig {
    /// `unix:/path/to.sock` or `tcp:host:port`.
    #[serde(default = "default_dashboard_listen")]
    pub listen: String,
    /// Optional shared secret. Required for TCP, ignored for Unix sockets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    #[serde(default = "default_gpu_tick_secs")]
    pub gpu_tick_secs: f64,
    #[serde(default = "default_discovery_tick_secs")]
    pub discovery_tick_secs: f64,
    #[serde(default = "default_instance_tick_secs")]
    pub instance_tick_secs: f64,
    /// Discover loaded models on the configured external Lemonade endpoint.
    /// Read-only; does not adopt, launch, or stop the external service.
    #[serde(default = "default_dashboard_enable_lemonade")]
    pub enable_lemonade: bool,
    #[serde(default = "default_dashboard_lemonade_host")]
    pub lemonade_host: String,
    #[serde(default = "default_dashboard_lemonade_port")]
    pub lemonade_port: u16,
    /// Watch this file for new normalized benchmark CSV rows. When unset, the
    /// daemon derives `<data_dir>/bench/results.csv` from the current `AppPaths`
    /// at startup so machine-specific paths are never persisted in config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bench_results_dir: Option<PathBuf>,
}

impl Default for DashboardDaemonConfig {
    fn default() -> Self {
        Self {
            listen: default_dashboard_listen(),
            token: None,
            gpu_tick_secs: default_gpu_tick_secs(),
            discovery_tick_secs: default_discovery_tick_secs(),
            instance_tick_secs: default_instance_tick_secs(),
            enable_lemonade: default_dashboard_enable_lemonade(),
            lemonade_host: default_dashboard_lemonade_host(),
            lemonade_port: default_dashboard_lemonade_port(),
            bench_results_dir: None,
        }
    }
}

impl DashboardDaemonConfig {
    fn secs_to_duration(s: f64, fallback: Duration) -> Duration {
        // try_from_secs_f64 rejects NaN, negative, inf, and values that
        // overflow Duration (extremely large finite f64).
        Duration::try_from_secs_f64(s).unwrap_or(fallback)
    }

    pub fn gpu_tick(&self) -> Duration {
        Self::secs_to_duration(self.gpu_tick_secs, Duration::from_secs(1))
    }

    pub fn discovery_tick(&self) -> Duration {
        Self::secs_to_duration(self.discovery_tick_secs, Duration::from_secs(5))
    }

    pub fn instance_tick(&self) -> Duration {
        Self::secs_to_duration(self.instance_tick_secs, Duration::from_secs(2))
    }
}

fn deserialize_optional_chat_temperature<'de, D>(deserializer: D) -> Result<Option<f32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f32>::deserialize(deserializer)?;
    if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(serde::de::Error::custom(
            "dashboard.tui.chat_temperature must be a finite value >= 0.0",
        ));
    }
    Ok(value)
}

fn deserialize_optional_chat_top_p<'de, D>(deserializer: D) -> Result<Option<f32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f32>::deserialize(deserializer)?;
    if value.is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value)) {
        return Err(serde::de::Error::custom(
            "dashboard.tui.chat_top_p must be a finite value between 0.0 and 1.0",
        ));
    }
    Ok(value)
}

fn deserialize_optional_chat_max_tokens<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<u32>::deserialize(deserializer)?;
    if value == Some(0) {
        return Err(serde::de::Error::custom(
            "dashboard.tui.chat_max_tokens must be greater than 0",
        ));
    }
    Ok(value)
}

/// Dashboard TUI spec. The chat endpoint URL / model / auth-header *name* are
/// plain data; the auth-header *value* (API key) is always env-only and never
/// stored here (AMD gateway invariant).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DashboardTuiConfig {
    #[serde(default = "default_dashboard_connect")]
    pub connect: String,
    #[serde(default = "default_dashboard_theme")]
    pub theme: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_auth_header: Option<String>,
    /// Sampling temperature applied to chat requests (parity with the
    /// `rocm chat` / `rocm serve` `--temperature` flag). `None` leaves the
    /// endpoint default untouched; a CLI flag overrides this.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_chat_temperature",
        skip_serializing_if = "Option::is_none"
    )]
    pub chat_temperature: Option<f32>,
    /// Nucleus-sampling `top_p` applied to chat requests (parity with
    /// `--top-p`). `None` leaves the endpoint default untouched.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_chat_top_p",
        skip_serializing_if = "Option::is_none"
    )]
    pub chat_top_p: Option<f32>,
    /// Upper bound on generated tokens for chat requests (parity with
    /// `--max-tokens`). `None` uses the built-in dashboard default.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_chat_max_tokens",
        skip_serializing_if = "Option::is_none"
    )]
    pub chat_max_tokens: Option<u32>,
}

impl Default for DashboardTuiConfig {
    fn default() -> Self {
        Self {
            connect: default_dashboard_connect(),
            theme: default_dashboard_theme(),
            chat_url: None,
            chat_model: None,
            chat_auth_header: None,
            chat_temperature: None,
            chat_top_p: None,
            chat_max_tokens: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct DashboardConfig {
    #[serde(default)]
    pub daemon: DashboardDaemonConfig,
    #[serde(default)]
    pub tui: DashboardTuiConfig,
}

impl DashboardConfig {
    /// Return a copy with the chat endpoint base URL + model set and the custom
    /// auth header cleared (mirrors the rocm-dash `config_with_chat` behavior).
    /// Immutable transform — scoped to the dashboard sub-config only.
    #[must_use]
    pub fn with_chat_endpoint(
        mut self,
        base_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        self.tui.chat_url = Some(base_url.into());
        self.tui.chat_model = Some(model.into());
        self.tui.chat_auth_header = None;
        self
    }

    /// Return a copy with the dashboard theme set.
    #[must_use]
    pub fn with_theme(mut self, theme: impl Into<String>) -> Self {
        self.tui.theme = theme.into();
        self
    }

    /// Return a copy with the telemetry daemon listen address set.
    #[must_use]
    pub fn with_daemon_listen(mut self, listen: impl Into<String>) -> Self {
        self.daemon.listen = listen.into();
        self
    }
}

/// Legacy rocm-dash TOML config shape (`~/.config/rocm-dash/config.toml`),
/// parsed for one-shot migration into the unified JSON config. Every field is
/// optional so partial/legacy files parse cleanly; only the carried-forward
/// fields are mirrored.
#[derive(Debug, Default, Deserialize)]
struct LegacyDashToml {
    #[serde(default)]
    default_engine: Option<String>,
    #[serde(default)]
    daemon: LegacyDashDaemon,
    #[serde(default)]
    tui: LegacyDashTui,
    #[serde(default)]
    engines: BTreeMap<String, EngineUserConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct LegacyDashDaemon {
    #[serde(default)]
    listen: Option<String>,
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    gpu_tick: Option<f64>,
    #[serde(default)]
    discovery_tick: Option<f64>,
    #[serde(default)]
    instance_tick: Option<f64>,
    #[serde(default)]
    bench_results_dir: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
struct LegacyDashTui {
    #[serde(default)]
    connect: Option<String>,
    #[serde(default)]
    theme: Option<String>,
    #[serde(default)]
    chat_url: Option<String>,
    #[serde(default)]
    chat_model: Option<String>,
    #[serde(default)]
    chat_auth_header: Option<String>,
}

/// How long a change to `config.json` waits for another one to finish.
///
/// A holder keeps [`ConfigLock`] for one load, an in-memory change and one
/// atomic write (plus, for a runtime activation, rollback or uninstall, a read
/// of the runtime registry and a write of the active-runtime marker), which
/// takes milliseconds. Nothing slow runs under it: an activation checks the
/// live servers before taking it. A wait this long means something is wrong,
/// and failing with an error that says so beats a command that hangs.
pub const CONFIG_LOCK_TIMEOUT: Duration = Duration::from_secs(30);

thread_local! {
    /// The `config.json` locks this thread holds, by lock-file path. A second
    /// [`RocmCliConfig::lock`] on the same file from the same thread would wait
    /// for itself, so it fails at once instead.
    static HELD_CONFIG_LOCKS: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
}

/// The right to change `config.json`, held from the load to the save.
///
/// A save replaces `config.json` atomically, but a command that
/// loads the settings, changes one field and saves them all back would still
/// drop a change another `rocm` process saved in between: the last writer
/// wins. Every such sequence runs under this lock, taken with
/// [`RocmCliConfig::lock`] (or for one closure with [`RocmCliConfig::update`]),
/// and loads the settings only after taking it, so each change starts from
/// the one before it.
///
/// It is an OS file lock on [`AppPaths::config_lock_path`], beside
/// `config.json` rather than in the data folder: `config.json` itself records
/// where the data folder is, so two commands can disagree about the data folder
/// but never about the config file. The lock is released when this guard is
/// dropped, and by the operating system when the process exits, so a crashed
/// command never leaves the settings locked. It is exclusive between threads
/// as well as processes. Reading the settings needs no lock.
///
/// The guard stays on the thread that took it (it is not `Send`): which locks
/// a thread holds is tracked per thread, so a guard dropped on another thread
/// would leave the first one believing it still held the lock.
#[derive(Debug)]
pub struct ConfigLock {
    paths: AppPaths,
    lock: FileLock,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl ConfigLock {
    /// The settings as they are now, read under this lock.
    ///
    /// # Errors
    /// As [`RocmCliConfig::load`]: an unreadable `config.json` is an error, so
    /// nothing derived from it is saved over it.
    pub fn load(&self) -> Result<RocmCliConfig> {
        RocmCliConfig::load(&self.paths)
    }

    /// Write `config` as the settings, replacing `config.json` in one step so
    /// that [`RocmCliConfig::load`] can always read it back (the guarantees
    /// and their limits on Windows are on `RocmCliConfig::write_file`).
    ///
    /// # Errors
    /// When the settings would not load back, or the file cannot be written;
    /// the existing file is then left as it was, except for the Windows
    /// part-way replace that function describes.
    pub fn save(&self, config: &RocmCliConfig) -> Result<()> {
        #[cfg(any(test, feature = "test-support"))]
        if FAIL_LOCKED_SAVES.with(std::cell::Cell::get) {
            bail!(
                "failed to write {}: simulated failure",
                self.paths.config_path().display()
            );
        }
        config.write_file(&self.paths)
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static FAIL_LOCKED_SAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test seam: make every [`ConfigLock::save`] on this thread fail (`true`) or
/// write again (`false`), so a test can fail the save of a change that loads
/// the settings itself, such as a runtime activation, while the load works.
///
/// Compiled only for this crate's tests and under the `test-support` feature.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn fail_config_lock_saves_on_this_thread(fail: bool) {
    FAIL_LOCKED_SAVES.with(|flag| flag.set(fail));
}

impl Drop for ConfigLock {
    fn drop(&mut self) {
        let held = self.lock.path().to_path_buf();
        HELD_CONFIG_LOCKS.with(|locks| locks.borrow_mut().retain(|path| *path != held));
    }
}

impl RocmCliConfig {
    /// Read `config.json`, or the defaults when there is none yet.
    ///
    /// Only a file that is not there means "no settings yet". Anything else
    /// that stops the read — a directory where the file should be, a
    /// permission problem, a symlink loop — is an error, just as unparseable
    /// contents are: answering with defaults would let the next save replace
    /// the user's settings with them. Data-dir discovery draws the same line.
    ///
    /// The error says how to recover, so every command that loads the
    /// settings strictly gives the same advice: repair the file, or rename the
    /// exact file it names ([`AppPaths::config_aside_advice`]).
    pub fn load(paths: &AppPaths) -> Result<Self> {
        let path = paths.config_path();
        let unreadable = |what: &str, error: &dyn std::fmt::Display| {
            anyhow::anyhow!(
                "failed to {what} {}: {error}. Repair that file, then run the command again. {}",
                path.display(),
                paths.config_aside_advice()
            )
        };
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(unreadable("read", &error)),
        };
        serde_json::from_slice(&bytes).map_err(|error| unreadable("parse", &error))
    }

    /// Load the settings, apply `change` and save them, as one step no other
    /// `rocm` thread or process can interleave with (see [`ConfigLock`]).
    ///
    /// The settings are loaded after the lock is taken, so `change` sees every
    /// change saved before it and nothing saved meanwhile is lost. When `change`
    /// fails, nothing is saved. An unreadable `config.json` fails the update
    /// before `change` runs and is left as it is.
    ///
    /// # Errors
    /// When the lock is not free within [`CONFIG_LOCK_TIMEOUT`], when the
    /// settings cannot be loaded or saved, or when `change` fails.
    pub fn update<T>(paths: &AppPaths, change: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        Self::update_within(paths, CONFIG_LOCK_TIMEOUT, change)
    }

    fn update_within<T>(
        paths: &AppPaths,
        timeout: Duration,
        change: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let lock = Self::lock_within(paths, timeout)?;
        let mut config = lock.load()?;
        let value = change(&mut config)?;
        lock.save(&config)?;
        Ok(value)
    }

    /// Take [`ConfigLock`], for a change that must hold it across more than
    /// one closure, such as a runtime activation that writes `config.json` and
    /// the active-runtime marker together. Load through the returned lock, not
    /// before taking it.
    ///
    /// # Errors
    /// When another holder keeps the lock for [`CONFIG_LOCK_TIMEOUT`] (the
    /// error says the change this lock was for was not saved), when this
    /// thread already holds it, or when the lock file cannot be created, as in
    /// a read-only config folder.
    pub fn lock(paths: &AppPaths) -> Result<ConfigLock> {
        Self::lock_within(paths, CONFIG_LOCK_TIMEOUT)
    }

    fn lock_within(paths: &AppPaths, timeout: Duration) -> Result<ConfigLock> {
        let lock_path = paths.config_lock_path();
        let config_path = paths.config_path();
        if HELD_CONFIG_LOCKS.with(|locks| locks.borrow().contains(&lock_path)) {
            bail!(
                "internal error: this thread already holds the lock on {}, so waiting for it \
                 again would never end",
                config_path.display()
            );
        }
        let Some(lock) = FileLock::try_acquire_within(&lock_path, timeout)? else {
            bail!(
                "another rocm command kept {} locked for {timeout:?} while changing it, so \
                 this command stopped waiting and did not save its change to that file. Do \
                 not delete {}: the lock is released when the command holding it exits",
                config_path.display(),
                lock_path.display()
            );
        };
        HELD_CONFIG_LOCKS.with(|locks| locks.borrow_mut().push(lock_path));
        Ok(ConfigLock {
            paths: paths.clone(),
            lock,
            _not_send: std::marker::PhantomData,
        })
    }

    /// Write the config without the config lock, for tests that set up a
    /// `config.json` before the code under test runs.
    ///
    /// Compiled only for this crate's tests and under the `test-support`
    /// feature: production code changes the settings through [`Self::update`]
    /// or [`Self::lock`], since saving settings loaded earlier would undo
    /// whatever another `rocm` command saved since. It writes as
    /// [`ConfigLock::save`] does.
    ///
    /// # Errors
    /// As [`ConfigLock::save`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn save(&self, paths: &AppPaths) -> Result<()> {
        self.write_file(paths)
    }

    /// Write the config so that [`Self::load`] can always read it back.
    ///
    /// - The bytes are parsed back before anything is written. A value that
    ///   serializes but does not deserialize, such as a non-finite `f64`
    ///   (JSON has no NaN, so it is written as `null`), fails the save and
    ///   leaves the existing file as it was.
    /// - The file is replaced in one step through the shared writer in
    ///   [`crate::atomic_write`]: a reader sees the old file or the new one,
    ///   never a truncated one, and the existing file is never removed first
    ///   (`load` would read a missing `config.json` as "no settings"). The new
    ///   contents are flushed before the replace, the replaced file's Unix
    ///   mode is kept, and a symlinked `config.json` keeps its link while its
    ///   target is replaced.
    ///
    /// Not guaranteed, on Windows:
    /// - Replacing a `config.json` that another process holds open without
    ///   delete sharing. The replace then fails with a sharing violation, the
    ///   save returns that error, and the old config stays in place.
    /// - A replace that fails part-way. `ReplaceFileW` can move the old file
    ///   off the `config.json` name and then fail to move the new one on; the
    ///   writer retries once with a plain rename, and if that fails too the new
    ///   contents stay in the `config.json.tmp-*` file the error names. Until
    ///   it is renamed back there is no `config.json`, which `load` reads as
    ///   "no settings".
    fn write_file(&self, paths: &AppPaths) -> Result<()> {
        let path = paths.config_path();
        // Saving the config is often what first brings the config folder into
        // being, so it is created as ROCm CLI's own (marked) when this is.
        crate::runtime::create_marked_root(&paths.config_dir)?;
        let bytes =
            serde_json::to_vec_pretty(self).context("failed to serialize rocm-cli config")?;
        serde_json::from_slice::<Self>(&bytes).with_context(|| {
            format!(
                "refusing to write {}: the new contents would not load back",
                path.display()
            )
        })?;
        crate::atomic_write::write_file_atomically(&path, &bytes)
            .with_context(|| format!("failed to write {}", path.display()))
    }

    pub fn engine_config(&self, engine: &str) -> Option<&EngineUserConfig> {
        self.engines.get(engine)
    }

    pub fn engine_config_mut(&mut self, engine: &str) -> &mut EngineUserConfig {
        self.engines.entry(engine.to_owned()).or_default()
    }

    pub fn provider_config(&self, provider: &str) -> Option<&ProviderUserConfig> {
        self.providers.get(provider)
    }

    pub fn provider_config_mut(&mut self, provider: &str) -> &mut ProviderUserConfig {
        self.providers.entry(provider.to_owned()).or_default()
    }

    pub fn provider_enabled(&self, provider: &str) -> bool {
        provider.eq_ignore_ascii_case("local")
            || self
                .provider_config(provider)
                .is_some_and(|cfg| cfg.enabled)
    }

    pub fn watcher_config(&self, watcher: &str) -> Option<&WatcherUserConfig> {
        self.automations.watchers.get(watcher)
    }

    pub fn watcher_config_mut(&mut self, watcher: &str) -> &mut WatcherUserConfig {
        self.automations
            .watchers
            .entry(watcher.to_owned())
            .or_default()
    }

    /// Whether any automation watcher is enabled, i.e. whether the background
    /// helper (`rocm daemon`) has work. This is the single predicate behind the
    /// helper's autostart, its self-exit and the "background checks" display, so
    /// they cannot disagree. The stored `automations.daemon_enabled` flag is
    /// deliberately not consulted: `automations enable`/`disable` keep it in
    /// step with the watchers, and on its own it would describe a daemon with
    /// nothing to run.
    pub fn automation_daemon_enabled(&self) -> bool {
        self.automations.watchers.values().any(|cfg| cfg.enabled)
    }

    pub fn watcher_enabled(&self, watcher: &BuiltinWatcherSpec) -> bool {
        self.watcher_config(watcher.id)
            .is_some_and(|cfg| cfg.enabled)
    }

    pub fn effective_watcher_mode(&self, watcher: &BuiltinWatcherSpec) -> WatcherMode {
        self.watcher_config(watcher.id)
            .and_then(|cfg| cfg.mode)
            .unwrap_or(watcher.default_mode)
    }

    /// Location of the legacy rocm-dash TOML config, honoring `XDG_CONFIG_HOME`
    /// (`~/.config/rocm-dash/config.toml` on Linux).
    fn legacy_dashboard_toml_path() -> Option<PathBuf> {
        directories::BaseDirs::new()
            .map(|dirs| dirs.config_dir().join("rocm-dash").join("config.toml"))
    }

    /// One-shot migration of a legacy rocm-dash `config.toml` into the unified
    /// JSON config. If nothing is at the `config.json` path yet **and** a
    /// legacy TOML is present, its knobs are mapped into `dashboard` (and the
    /// canonical `default_engine`/`engines`), `config.json` is written once,
    /// and the migrated legacy path is returned so the caller can print a
    /// notice. The TOML is left untouched.
    ///
    /// Returns `Ok(None)` when there is nothing to do: no legacy file, or
    /// anything at all already at the `config.json` path — a settings file,
    /// but also a directory or a symbolic link, dangling or not. Only an empty
    /// path is "no settings yet" here, so the migration never writes over,
    /// beside or through something the user put there; `load` reports a
    /// directory itself. Returns an error, writing nothing and leaving the TOML
    /// alone, when a daemon tick is not a valid `Duration` (rocm-dash's own
    /// reader rejects such a file) or the TOML cannot be read or parsed.
    pub fn migrate_legacy_dashboard_toml(paths: &AppPaths) -> Result<Option<PathBuf>> {
        let Some(legacy) = Self::legacy_dashboard_toml_path() else {
            return Ok(None);
        };
        Self::migrate_legacy_dashboard_toml_from(paths, &legacy)
    }

    /// Testable core of [`migrate_legacy_dashboard_toml`] with an explicit legacy
    /// path. Same one-shot, non-clobbering semantics.
    pub fn migrate_legacy_dashboard_toml_from(
        paths: &AppPaths,
        legacy: &Path,
    ) -> Result<Option<PathBuf>> {
        if !legacy.is_file() || config_path_is_occupied(paths)? {
            return Ok(None);
        }

        let raw = fs::read_to_string(legacy)
            .with_context(|| format!("failed to read {}", legacy.display()))?;
        let parsed: LegacyDashToml = toml::from_str(&raw)
            .with_context(|| format!("failed to parse legacy config {}", legacy.display()))?;

        let mut config = Self::default();

        // Dashboard-specific knobs map into the new sub-config.
        let d = &parsed.daemon;
        // rocm-dash's own reader (`rocm_dash_core::config`) rejects a tick that
        // is not a valid `Duration` — NaN, infinite, negative, or too large —
        // so it already treats this file as unreadable. Migrating it anyway
        // would also write a non-finite value as JSON `null`, which `load`
        // rejects. Refuse on the same rule, leaving the TOML untouched.
        for (key, value) in [
            ("gpu_tick", d.gpu_tick),
            ("discovery_tick", d.discovery_tick),
            ("instance_tick", d.instance_tick),
        ] {
            if let Some(secs) = value
                && let Err(error) = Duration::try_from_secs_f64(secs)
            {
                bail!(
                    "legacy config {} sets daemon.{key} = {secs}, which is not a valid tick \
                     ({error}); set it to a finite, non-negative number of seconds to migrate the file. \
                     Migration only runs while {} does not exist, so fix it before any rocm command \
                     saves settings, or re-enter the dashboard settings by hand afterwards",
                    legacy.display(),
                    paths.config_path().display()
                );
            }
        }
        if let Some(v) = &d.listen {
            config.dashboard.daemon.listen = v.clone();
        }
        config.dashboard.daemon.token = d.token.clone();
        if let Some(v) = d.gpu_tick {
            config.dashboard.daemon.gpu_tick_secs = v;
        }
        if let Some(v) = d.discovery_tick {
            config.dashboard.daemon.discovery_tick_secs = v;
        }
        if let Some(v) = d.instance_tick {
            config.dashboard.daemon.instance_tick_secs = v;
        }
        config.dashboard.daemon.bench_results_dir = d.bench_results_dir.clone();

        let t = &parsed.tui;
        if let Some(v) = &t.connect {
            config.dashboard.tui.connect = v.clone();
        }
        if let Some(v) = &t.theme {
            config.dashboard.tui.theme = v.clone();
        }
        config.dashboard.tui.chat_url = t.chat_url.clone();
        config.dashboard.tui.chat_model = t.chat_model.clone();
        config.dashboard.tui.chat_auth_header = t.chat_auth_header.clone();

        // `default_engine` / `engines` map onto the canonical rocm-cli fields
        // (identical shape) — not a second source of truth inside `dashboard`.
        config.default_engine = parsed.default_engine.clone();
        config.engines = parsed.engines.clone();

        // Checked again under the config lock, held to the save, so a
        // `config.json` another command wrote since the first check is never
        // replaced by the migrated one.
        let lock = Self::lock(paths)?;
        if config_path_is_occupied(paths)? {
            return Ok(None);
        }
        lock.save(&config)?;
        Ok(Some(legacy.to_path_buf()))
    }
}

/// Whether anything at all is at the `config.json` path.
///
/// `symlink_metadata`, not `exists`/`is_file`: a directory, or a link whose
/// target is missing, is something the user put there, not an empty slot to
/// migrate into.
fn config_path_is_occupied(paths: &AppPaths) -> Result<bool> {
    match fs::symlink_metadata(paths.config_path()) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => {
            Err(error).with_context(|| format!("failed to check {}", paths.config_path().display()))
        }
    }
}

// Property tests of save, load and the legacy migration, a child module so they
// can use the crate's `proptest_cases`.
#[cfg(test)]
#[path = "config_proptests.rs"]
mod props;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foreign_temp_probe::assert_write_spares_foreign_temp_files;
    use crate::test_support::{retired_temp_path, temp_app_paths};

    #[test]
    fn builtin_watchers_include_read_only_gpu_metrics() {
        let watcher = builtin_watcher("gpu-metrics").expect("gpu-metrics watcher should exist");

        assert_eq!(watcher.default_mode, WatcherMode::Observe);
        assert!(watcher.trigger.contains("gpu.metrics"));
        assert_eq!(watcher.actions, &["record_gpu_metrics"]);
    }

    #[test]
    fn builtin_watchers_include_reviewed_cache_warm() {
        let watcher = builtin_watcher("cache-warm").expect("cache-warm watcher should exist");

        assert_eq!(watcher.default_mode, WatcherMode::Propose);
        assert!(watcher.trigger.contains("cache.warm"));
        assert_eq!(watcher.actions, &["queue_prefetch_proposal"]);
    }

    #[test]
    fn builtin_watchers_include_reviewed_driver_upgrade() {
        let watcher =
            builtin_watcher("driver-upgrade").expect("driver-upgrade watcher should exist");

        assert_eq!(watcher.default_mode, WatcherMode::Propose);
        assert!(watcher.trigger.contains("update.available"));
        assert!(watcher.trigger.contains("component=driver"));
        assert_eq!(watcher.actions, &["prepare_driver_plan"]);
    }

    #[test]
    fn builtin_watchers_include_reviewed_gpu_thermal_protect() {
        let watcher = builtin_watcher("gpu-thermal-protect")
            .expect("gpu-thermal-protect watcher should exist");

        assert_eq!(watcher.default_mode, WatcherMode::Propose);
        assert!(watcher.trigger.contains("gpu.thermal_pressure"));
        assert!(watcher.trigger.contains("gpu.memory_pressure"));
        assert_eq!(watcher.actions, &["queue_stop_server_proposal"]);
    }

    // The socket-path precedence is mirrored in `rocm-dash-core`; these tests
    // mirror the ones there so a divergence in either crate is caught.

    #[test]
    fn dashboard_socket_path_prefers_xdg_runtime_dir() {
        // Tier 1: $XDG_RUNTIME_DIR is already mode 0700 on systemd systems, so it
        // must win over $HOME and the temp dir.
        let path = dashboard_socket_path(
            Some("/run/user/1000".into()),
            Some("/home/alice".into()),
            Some("alice".to_owned()),
            PathBuf::from("/tmp"),
        );
        assert_eq!(path, PathBuf::from("/run/user/1000/rocmdashd.sock"));
    }

    #[test]
    fn dashboard_socket_path_falls_back_to_home_then_temp() {
        // Tier 2: no XDG → per-user data dir under $HOME.
        let path = dashboard_socket_path(
            None,
            Some("/home/alice".into()),
            Some("alice".to_owned()),
            PathBuf::from("/tmp"),
        );
        assert_eq!(
            path,
            PathBuf::from("/home/alice/.rocm/data/telemetry/rocmdashd.sock")
        );

        // Tier 3: no XDG and no HOME → user-named subdir of the temp dir, never
        // the bare temp dir itself.
        let path =
            dashboard_socket_path(None, None, Some("alice".to_owned()), PathBuf::from("/tmp"));
        assert_eq!(path, PathBuf::from("/tmp/rocm-alice/rocmdashd.sock"));
    }

    #[test]
    fn dashboard_socket_path_sanitizes_user_and_skips_empty_env() {
        // An empty XDG/HOME value is treated as unset (falls through), and a user
        // name with path separators cannot escape the intended subdirectory.
        let path = dashboard_socket_path(
            Some("".into()),
            Some("".into()),
            Some("../../etc".to_owned()),
            PathBuf::from("/tmp"),
        );
        assert_eq!(path, PathBuf::from("/tmp/rocm-______etc/rocmdashd.sock"));

        // No user name at all still yields a valid per-user subdir.
        let path = dashboard_socket_path(None, None, None, PathBuf::from("/tmp"));
        assert_eq!(path, PathBuf::from("/tmp/rocm-user/rocmdashd.sock"));

        // A bare empty user name (as opposed to unset) also falls back to "user".
        let path = dashboard_socket_path(None, None, Some(String::new()), PathBuf::from("/tmp"));
        assert_eq!(path, PathBuf::from("/tmp/rocm-user/rocmdashd.sock"));
    }

    #[test]
    fn config_defaults_to_local_telemetry_policy() {
        let config = RocmCliConfig::default();

        assert_eq!(config.telemetry.mode_label(), TELEMETRY_MODE_LOCAL);
        assert!(config.telemetry.local_inspection_enabled());
        assert!(config.telemetry.known_mode());
    }

    #[test]
    fn config_defaults_to_ask_permissions_and_incomplete_setup() {
        let config = RocmCliConfig::default();

        assert_eq!(config.permissions.mode_label(), PERMISSIONS_MODE_ASK);
        assert!(!config.permissions.full_access_enabled());
        assert!(!config.setup.completed);
        assert!(config.setup.therock_venv.is_none());
        assert!(config.planner_provider.is_none());
        assert!(config.tools.is_empty());
    }

    #[test]
    fn config_persists_setup_permissions_and_managed_tools() -> Result<()> {
        let (root, paths) = temp_app_paths("config-managed-state");
        let mut config = RocmCliConfig::default();
        let venv = paths.data_dir.join("runtimes").join("therock");
        let python = paths
            .data_dir
            .join("tools")
            .join("python")
            .join("python.exe");

        config.permissions.mode = PERMISSIONS_MODE_FULL_ACCESS.to_owned();
        config.planner_provider = Some("local".to_owned());
        config.setup.completed = true;
        config.setup.therock_venv = Some(venv.clone());
        config.tools.insert(
            "python".to_owned(),
            ManagedToolConfig {
                path: Some(python.clone()),
                managed: true,
            },
        );
        config.save(&paths)?;

        let loaded = RocmCliConfig::load(&paths)?;
        fs::remove_dir_all(root).ok();

        assert!(loaded.permissions.full_access_enabled());
        assert_eq!(loaded.planner_provider.as_deref(), Some("local"));
        assert!(loaded.setup.completed);
        assert_eq!(loaded.setup.therock_venv.as_deref(), Some(venv.as_path()));
        let tool = loaded.tools.get("python").expect("python tool should load");
        assert!(tool.managed);
        assert_eq!(tool.path.as_deref(), Some(python.as_path()));
        Ok(())
    }

    /// Every strict load of an unreadable file says how to recover, naming the
    /// exact file to rename and the name to give it, and leaves the file
    /// alone; renaming it as told makes the next load start from defaults.
    #[test]
    fn load_of_an_unreadable_config_says_which_file_to_rename() -> Result<()> {
        // The advice reads `ROCM_CLI_DATA_DIR`, which other tests set.
        let _guard = crate::test_env::DATA_DIR_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (root, paths) = temp_app_paths("config-load-advice");
        fs::create_dir_all(&paths.config_dir)?;
        let damaged = br#"{"active_runtime_key": "kept", "onboarding_dismissed": "yes"}"#;
        fs::write(paths.config_path(), damaged)?;

        let error = RocmCliConfig::load(&paths).expect_err("a retyped field must not load");
        let message = format!("{error:#}");
        let after = fs::read(paths.config_path())?;
        let rename = format!(
            "rename \"{config}\" to \"{config}.broken\"",
            config = paths.config_path().display()
        );
        let renamed = paths.config_dir.join("config.json.broken");
        let followed = message
            .contains(&rename)
            .then(|| fs::rename(paths.config_path(), &renamed));
        let reloaded = RocmCliConfig::load(&paths);
        let kept = fs::read(&renamed);
        fs::remove_dir_all(root).ok();

        assert!(
            message.contains("failed to parse")
                && message.contains("Repair that file")
                && message.contains(&paths.config_aside_advice()),
            "unexpected error: {message}"
        );
        assert_eq!(after, damaged, "load changed config.json");
        assert!(
            followed.is_some(),
            "the error does not say {rename:?}: {message}"
        );
        assert_eq!(reloaded?.active_runtime_key, None);
        assert_eq!(kept?, damaged, "the renamed file lost its contents");
        Ok(())
    }

    /// A value that serializes but cannot be read back (a non-finite tick is
    /// written as JSON `null`) must fail the save and leave the existing file
    /// exactly as it was, rather than replace a good config with one `load`
    /// rejects.
    #[test]
    fn config_save_refuses_contents_load_would_reject_and_keeps_the_old_file() -> Result<()> {
        let (root, paths) = temp_app_paths("config-save-refuses");
        let good = RocmCliConfig {
            active_runtime_key: Some("kept-runtime".to_owned()),
            ..RocmCliConfig::default()
        };
        good.save(&paths)?;
        let before = fs::read(paths.config_path())?;

        let mut bad = good;
        bad.dashboard.daemon.gpu_tick_secs = f64::NAN;
        let error = bad
            .save(&paths)
            .expect_err("a config load would reject must not be saved");
        let after = fs::read(paths.config_path())?;
        let reloaded = RocmCliConfig::load(&paths)?;
        fs::remove_dir_all(root).ok();

        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("refusing to write") && rendered.contains("config.json"),
            "unexpected error: {rendered}"
        );
        assert_eq!(after, before, "the existing config.json was changed");
        assert_eq!(reloaded.active_runtime_key.as_deref(), Some("kept-runtime"));
        Ok(())
    }

    #[test]
    fn legacy_config_without_telemetry_uses_default_policy() -> Result<()> {
        let config = serde_json::from_value::<RocmCliConfig>(serde_json::json!({
            "default_engine": "vllm"
        }))?;

        assert_eq!(config.default_engine.as_deref(), Some("vllm"));
        assert_eq!(config.telemetry.mode_label(), TELEMETRY_MODE_LOCAL);
        Ok(())
    }

    #[test]
    fn provider_config_defaults_to_local_only() {
        let mut config = RocmCliConfig::default();

        assert!(config.provider_enabled("local"));
        assert!(!config.provider_enabled("openai"));
        assert!(!config.provider_enabled("anthropic"));

        config.provider_config_mut("openai").enabled = true;
        assert!(config.provider_enabled("openai"));
    }

    // ===== Dashboard sub-config + migration =====

    #[test]
    #[allow(clippy::float_cmp)]
    fn dashboard_config_defaults_and_json_round_trip() {
        let cfg = DashboardConfig::default();
        assert!(
            cfg.daemon.listen.starts_with("unix:") && cfg.daemon.listen.ends_with("rocmdashd.sock"),
            "default listen must be a unix socket path ending with rocmdashd.sock, got: {}",
            cfg.daemon.listen
        );
        assert_eq!(cfg.daemon.gpu_tick_secs, 1.0);
        assert_eq!(cfg.daemon.discovery_tick_secs, 5.0);
        assert_eq!(cfg.daemon.instance_tick_secs, 2.0);
        assert_eq!(cfg.tui.theme, "default-dark");
        assert_eq!(cfg.tui.chat_url, None);
        // daemon and tui defaults must agree so a default client finds the daemon.
        assert_eq!(cfg.daemon.listen, cfg.tui.connect);

        let json = serde_json::to_string(&cfg).unwrap();
        let back: DashboardConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
    }

    #[test]
    fn rocm_cli_config_dashboard_section_is_optional() {
        // A config.json with no `dashboard` key parses to the default sub-config.
        let json = r#"{"default_engine":"vllm"}"#;
        let cfg: RocmCliConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.default_engine.as_deref(), Some("vllm"));
        assert_eq!(cfg.dashboard, DashboardConfig::default());
    }

    #[test]
    fn dashboard_with_transforms_are_immutable_and_scoped() {
        let base = DashboardConfig::default();
        let chat = base
            .clone()
            .with_chat_endpoint("http://127.0.0.1:8000", "llama-3.1-8b");
        // Original is untouched (immutable transform).
        assert_eq!(base.tui.chat_url, None);
        assert_eq!(chat.tui.chat_url.as_deref(), Some("http://127.0.0.1:8000"));
        assert_eq!(chat.tui.chat_model.as_deref(), Some("llama-3.1-8b"));
        assert_eq!(chat.tui.chat_auth_header, None);

        let themed = base.clone().with_theme("nord");
        assert_eq!(base.tui.theme, "default-dark");
        assert_eq!(themed.tui.theme, "nord");

        let relisten = base.clone().with_daemon_listen("tcp:127.0.0.1:9000");
        assert!(
            base.daemon.listen.starts_with("unix:"),
            "default listen must use unix scheme"
        );
        assert_eq!(relisten.daemon.listen, "tcp:127.0.0.1:9000");
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn dashboard_tui_inference_params_round_trip_and_default_absent() {
        // Defaults leave the sampling knobs unset and out of the serialized JSON
        // (skip_serializing_if), so a stock config carries no sampling override.
        let default_json = serde_json::to_value(DashboardTuiConfig::default()).unwrap();
        assert!(default_json.get("chat_temperature").is_none());
        assert!(default_json.get("chat_top_p").is_none());
        assert!(default_json.get("chat_max_tokens").is_none());

        // When set, all three round-trip through JSON unchanged.
        let cfg = DashboardTuiConfig {
            chat_temperature: Some(0.25),
            chat_top_p: Some(0.5),
            chat_max_tokens: Some(512),
            ..Default::default()
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let back: DashboardTuiConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.chat_temperature, Some(0.25));
        assert_eq!(back.chat_top_p, Some(0.5));
        assert_eq!(back.chat_max_tokens, Some(512));
    }

    #[test]
    fn dashboard_tui_rejects_invalid_inference_params() {
        for (field, value, expected) in [
            ("chat_temperature", "-0.1", "chat_temperature"),
            ("chat_top_p", "1.1", "chat_top_p"),
            ("chat_max_tokens", "0", "chat_max_tokens"),
        ] {
            let json = format!(r#"{{"{field}":{value}}}"#);
            let error = serde_json::from_str::<DashboardTuiConfig>(&json)
                .expect_err("invalid inference parameter must be rejected")
                .to_string();
            assert!(
                error.contains(expected),
                "unexpected error for {field}: {error}"
            );
        }
    }

    #[test]
    fn dashboard_daemon_defaults_enable_local_lemonade_discovery() {
        let old_config: DashboardDaemonConfig = serde_json::from_str("{}").unwrap();
        let json = serde_json::to_value(old_config).unwrap();
        assert_eq!(json["enable_lemonade"], true);
        assert_eq!(json["lemonade_host"], "127.0.0.1");
        assert_eq!(json["lemonade_port"], 13305);
    }

    #[test]
    fn dashboard_daemon_lemonade_config_overrides_round_trip() {
        let config: DashboardDaemonConfig = serde_json::from_str(
            r#"{
            "enable_lemonade": false, "lemonade_host": "localhost", "lemonade_port": 14567
        }"#,
        )
        .unwrap();
        assert!(!config.enable_lemonade);
        assert_eq!(config.lemonade_host, "localhost");
        assert_eq!(config.lemonade_port, 14567);
        let restored: DashboardDaemonConfig =
            serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
        assert_eq!(restored, config);
    }

    #[test]
    fn dashboard_daemon_tick_accessors_map_secs_to_duration() {
        let d = DashboardDaemonConfig {
            gpu_tick_secs: 0.5,
            discovery_tick_secs: 10.0,
            instance_tick_secs: 3.0,
            ..Default::default()
        };
        assert_eq!(d.gpu_tick(), Duration::from_secs_f64(0.5));
        assert_eq!(d.discovery_tick(), Duration::from_secs(10));
        assert_eq!(d.instance_tick(), Duration::from_secs(3));
    }

    #[test]
    fn dashboard_bench_results_path_is_derived_not_persisted() {
        let config = DashboardDaemonConfig::default();
        assert_eq!(config.bench_results_dir, None);

        let json = serde_json::to_value(config).unwrap();
        assert!(
            json.get("bench_results_dir").is_none(),
            "machine-specific derived path must not be serialized"
        );
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn migrate_legacy_dashboard_toml_maps_knobs_and_is_one_shot() -> Result<()> {
        let (root, paths) = temp_app_paths("migrate-dash");
        paths.ensure()?;
        let legacy = root.join("legacy-config.toml");
        fs::write(
            &legacy,
            r#"
default_engine = "vllm"

[daemon]
listen = "unix:/tmp/custom.sock"
token = "secret"
gpu_tick = 0.5
discovery_tick = 10
instance_tick = 3

[tui]
connect = "unix:/tmp/custom.sock"
theme = "nord"
chat_url = "http://127.0.0.1:8000"
chat_model = "llama-3.1-8b"

[engines.vllm]
preferred_env_id = "env-1"
last_installed_runtime_id = "therock-release"
"#,
        )?;

        // First migration writes config.json once and reports the legacy path.
        let migrated = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)?;
        assert_eq!(migrated.as_deref(), Some(legacy.as_path()));
        assert!(paths.config_path().is_file());
        // The legacy TOML is left untouched.
        assert!(legacy.is_file());

        // The written config maps every knob into the dashboard sub-config and
        // the canonical engine fields.
        let loaded = RocmCliConfig::load(&paths)?;
        assert_eq!(loaded.dashboard.daemon.listen, "unix:/tmp/custom.sock");
        assert_eq!(loaded.dashboard.daemon.token.as_deref(), Some("secret"));
        assert_eq!(loaded.dashboard.daemon.gpu_tick_secs, 0.5);
        assert_eq!(loaded.dashboard.daemon.discovery_tick_secs, 10.0);
        assert_eq!(loaded.dashboard.daemon.instance_tick_secs, 3.0);
        assert_eq!(loaded.dashboard.tui.connect, "unix:/tmp/custom.sock");
        assert_eq!(loaded.dashboard.tui.theme, "nord");
        assert_eq!(
            loaded.dashboard.tui.chat_url.as_deref(),
            Some("http://127.0.0.1:8000")
        );
        assert_eq!(
            loaded.dashboard.tui.chat_model.as_deref(),
            Some("llama-3.1-8b")
        );
        assert_eq!(loaded.default_engine.as_deref(), Some("vllm"));
        assert_eq!(
            loaded.engines["vllm"].preferred_env_id.as_deref(),
            Some("env-1")
        );

        // Second call is a no-op (config.json already exists — never clobbers).
        let again = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)?;
        assert_eq!(again, None);

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    /// A tick that is not a valid duration is refused, naming the key, and the
    /// refusal writes nothing: no `config.json` appears and the TOML is
    /// unchanged, so the startup notice "skipped legacy dashboard config
    /// migration" is true and fixing the value lets the next run migrate —
    /// provided nothing has created `config.json` meanwhile, which the refusal
    /// itself warns about.
    #[test]
    fn migrate_legacy_dashboard_toml_refuses_an_invalid_tick_and_writes_nothing() -> Result<()> {
        // Every tick key, and every way a value can fail to be a Duration:
        // not a number, infinite, negative, and finite but too large.
        for key in ["gpu_tick", "discovery_tick", "instance_tick"] {
            for (value, rendered) in [
                ("nan", "NaN"),
                ("inf", "inf"),
                ("-inf", "-inf"),
                ("-1.0", "-1"),
                // Above `Duration::MAX` (about 1.8e19 seconds).
                ("1e20", "100000000000000000000"),
            ] {
                let (root, paths) = temp_app_paths("migrate-dash-bad-tick");
                fs::create_dir_all(&root)?;
                let legacy = root.join("legacy-config.toml");
                let text = format!(
                    "default_engine = \"vllm\"\n[daemon]\n{key} = {value}\n[tui]\ntheme = \"nord\"\n"
                );
                fs::write(&legacy, &text)?;

                let error = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)
                    .expect_err("an invalid tick must not migrate");
                let config_written = paths.config_path().exists();
                let legacy_after = fs::read_to_string(&legacy)?;
                let _ = fs::remove_dir_all(&root);

                let message = format!("{error:#}");
                assert!(
                    message.contains(&format!("daemon.{key} = {rendered}")),
                    "{key} = {value}: unexpected error: {message}"
                );
                assert!(!config_written, "{key} = {value}: config.json was written");
                assert_eq!(
                    legacy_after, text,
                    "{key} = {value}: the legacy TOML was modified"
                );
            }
        }

        // The refusal warns that the window closes once config.json exists —
        // and it does: after any save, the still-broken legacy file is skipped
        // without a word, and fixing it later no longer migrates it either.
        let (root, paths) = temp_app_paths("migrate-dash-window-closes");
        fs::create_dir_all(&root)?;
        let legacy = root.join("legacy-config.toml");
        fs::write(
            &legacy,
            "[daemon]\ngpu_tick = nan\n[tui]\ntheme = \"nord\"\n",
        )?;
        let error = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)
            .expect_err("an invalid tick must not migrate");
        let message = format!("{error:#}");
        RocmCliConfig::default().save(&paths)?;
        let while_broken = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)?;
        fs::write(
            &legacy,
            "[daemon]\ngpu_tick = 1.0\n[tui]\ntheme = \"nord\"\n",
        )?;
        let once_fixed = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)?;
        let theme = RocmCliConfig::load(&paths)?.dashboard.tui.theme;
        let _ = fs::remove_dir_all(&root);
        assert!(
            message.contains(&format!(
                "Migration only runs while {} does not exist",
                paths.config_path().display()
            )) && message.contains("re-enter the dashboard settings by hand"),
            "unexpected error: {message}"
        );
        assert_eq!(while_broken, None);
        assert_eq!(once_fixed, None);
        assert_ne!(theme, "nord", "the legacy theme was migrated after all");

        // Zero is a valid duration for rocm-dash too, so it still migrates.
        let (root, paths) = temp_app_paths("migrate-dash-zero-tick");
        fs::create_dir_all(&root)?;
        let legacy = root.join("legacy-config.toml");
        fs::write(&legacy, "[daemon]\ngpu_tick = 0\n")?;
        let migrated = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)?;
        let loaded = RocmCliConfig::load(&paths);
        let _ = fs::remove_dir_all(&root);
        assert!(migrated.is_some());
        assert!(loaded.is_ok());
        Ok(())
    }

    /// Only an empty `config.json` path is "no settings yet". A directory
    /// there (which `load` rejects) and a link whose target is missing are the
    /// user's, so the migration writes nothing: not into the directory, not
    /// through the link, and the TOML stays as it was.
    #[test]
    fn migrate_legacy_dashboard_toml_leaves_a_directory_or_link_at_config_json_alone() -> Result<()>
    {
        let legacy_text = "default_engine = \"vllm\"\n[tui]\ntheme = \"nord\"\n";

        let (root, paths) = temp_app_paths("migrate-dash-dir-at-config");
        fs::create_dir_all(paths.config_path())?;
        let legacy = root.join("legacy-config.toml");
        fs::write(&legacy, legacy_text)?;
        let migrated = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy);
        let entries = fs::read_dir(paths.config_path())?.count();
        let still_a_dir = paths.config_path().is_dir();
        let legacy_after = fs::read_to_string(&legacy)?;
        let leftovers: Vec<String> = fs::read_dir(&paths.config_dir)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name != "config.json")
            .collect();
        fs::remove_dir_all(&root).ok();
        assert_eq!(migrated?, None, "migrated over a directory at config.json");
        assert!(still_a_dir && entries == 0, "the directory was changed");
        assert!(
            leftovers.is_empty(),
            "files were left beside it: {leftovers:?}"
        );
        assert_eq!(legacy_after, legacy_text);

        #[cfg(unix)]
        {
            let (root, paths) = temp_app_paths("migrate-dash-dangling-link");
            fs::create_dir_all(&paths.config_dir)?;
            let target = root.join("dotfiles").join("rocm-config.json");
            std::os::unix::fs::symlink(&target, paths.config_path())?;
            let legacy = root.join("legacy-config.toml");
            fs::write(&legacy, legacy_text)?;
            let migrated = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy);
            let target_written = target.exists();
            let still_a_link = fs::symlink_metadata(paths.config_path())?
                .file_type()
                .is_symlink();
            fs::remove_dir_all(&root).ok();
            assert_eq!(migrated?, None, "migrated through a dangling link");
            assert!(!target_written, "the link's target was created");
            assert!(still_a_link, "the link was replaced");
        }
        Ok(())
    }

    #[test]
    fn migrate_legacy_dashboard_toml_without_legacy_is_noop() -> Result<()> {
        let (root, paths) = temp_app_paths("migrate-dash-absent");
        paths.ensure()?;
        let legacy = root.join("does-not-exist.toml");
        let migrated = RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy)?;
        assert_eq!(migrated, None);
        assert!(!paths.config_path().is_file());
        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    /// Saving the config often creates the config folder; when it does, the
    /// folder is marked as ROCm CLI's own, so `rocm uninstall` can later remove
    /// it outside the home folder. A config folder that already existed is not
    /// marked.
    #[test]
    fn the_config_folder_a_save_creates_is_marked_and_an_existing_one_is_not() -> Result<()> {
        let (root, fresh) = temp_app_paths("config-save-marks-root");
        RocmCliConfig::default().save(&fresh)?;
        let fresh_marked = fresh
            .config_dir
            .join(crate::runtime::ROCM_CLI_ROOT_MARKER)
            .is_file();
        let (other_root, existing) = temp_app_paths("config-save-keeps-existing-root");
        fs::create_dir_all(&existing.config_dir)?;
        RocmCliConfig::default().save(&existing)?;
        let existing_marked = existing
            .config_dir
            .join(crate::runtime::ROCM_CLI_ROOT_MARKER)
            .exists();
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&other_root);
        assert!(
            fresh_marked,
            "the config folder a save created is not marked"
        );
        assert!(!existing_marked, "an existing config folder was marked");
        Ok(())
    }

    /// The temp-file cleanup when the publish step fails (in
    /// `atomic_write::publish_staged_file_with`), which the happy-path test above
    /// cannot reach: it only ever asserts that a SUCCESSFUL save leaves nothing
    /// behind, so deleting the cleanup would go unnoticed until a user with a
    /// failing disk accumulated one `config.json.tmp-<pid>-<ts>-<attempt>` per attempt.
    ///
    /// A directory at the destination is what makes the publish fail on both
    /// supported platforms without needing permissions a root CI lane ignores —
    /// the same device `write_file_atomically_cleans_up_temp_when_the_rename_fails`
    /// uses in `rocm_core::atomic_write`.
    #[test]
    fn a_config_save_that_cannot_publish_cleans_up_its_temp_file() -> Result<()> {
        let (root, paths) = temp_app_paths("config-save-rename-fails");
        fs::create_dir_all(&paths.config_dir)?;
        let occupied = paths.config_path();
        fs::create_dir_all(occupied.join("nested"))?;
        fs::write(occupied.join("nested").join("keep"), b"x")?;

        RocmCliConfig::default()
            .save(&paths)
            .expect_err("renaming onto a non-empty directory must fail");

        let leftovers: Vec<String> = fs::read_dir(&paths.config_dir)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-"))
            .collect();
        let _ = fs::remove_dir_all(&root);

        assert!(
            leftovers.is_empty(),
            "a save that could not publish must not strand its temp file: {leftovers:?}"
        );
        Ok(())
    }

    #[test]
    fn saving_the_config_replaces_it_without_leaving_a_temp_file_behind() -> Result<()> {
        let (root, paths) = temp_app_paths("config-save-atomic");
        let mut config = RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        };
        config.save(&paths)?;
        // Overwriting is the interesting case: the save goes through a temp file
        // and a rename rather than truncating the live config, so an interrupted
        // save can never leave a half-written file that `load` refuses to parse.
        config.default_engine = Some("lemonade".to_owned());
        config.save(&paths)?;

        let loaded = RocmCliConfig::load(&paths)?;
        let leftovers = fs::read_dir(&paths.config_dir)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-"))
            .collect::<Vec<_>>();
        let _ = fs::remove_dir_all(&root);

        assert_eq!(loaded.default_engine.as_deref(), Some("lemonade"));
        assert!(
            leftovers.is_empty(),
            "a completed save must leave no temp file in the config folder: {leftovers:?}"
        );
        Ok(())
    }

    /// A save never writes through a file another writer already staged next
    /// to `config.json`. The names occupied are the ones the retired
    /// clock-and-pid temp naming would have picked, so a save that still wrote
    /// to one would truncate a foreign file and rename it into place, taking
    /// the other writer's bytes with it. The save-and-load assertions below
    /// would pass for either writer; the foreign files are what tell them apart.
    #[test]
    fn saving_the_config_never_reuses_another_writers_temp_file() -> Result<()> {
        let (root, paths) = temp_app_paths("config-save-foreign-temp");
        fs::create_dir_all(&paths.config_dir)?;
        let config_path = paths.config_path();
        let mut config = RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        };
        config.save(&paths)?;
        config.default_engine = Some("lemonade".to_owned());

        assert_write_spares_foreign_temp_files(
            |millis| retired_temp_path(&config_path, millis),
            || config.save(&paths),
        )?;

        let loaded = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(&root);
        assert_eq!(loaded.default_engine.as_deref(), Some("lemonade"));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn saving_the_config_replaces_the_file_rather_than_rewriting_it_in_place() -> Result<()> {
        use std::os::unix::fs::MetadataExt;

        // The inode is the observable difference between a rewrite in place and
        // a replacement, and the reason the doc comment can promise what it
        // promises. A `fs::write` over the live path truncates and refills the
        // SAME file, so a reader holding it open — or one that opens it mid-save
        // — can see an empty or half-written config, which `load` hard-errors
        // on. A rename publishes a DIFFERENT file over the name, so a reader
        // sees either the old config or the new one and never the gap between.
        //
        // The sibling test above only checks that no temp file is left behind,
        // which holds just as well for an implementation with no temp file at
        // all, so it cannot tell the two apart.
        //
        // The `#[cfg(windows)]` function of the same name below asserts the same
        // guarantee through `GetFileInformationByHandle`.
        let (root, paths) = temp_app_paths("config-save-replaces");
        let mut config = RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        };
        config.save(&paths)?;
        let before = fs::metadata(paths.config_path())?.ino();
        let before_bytes = fs::read(paths.config_path())?;
        // A second name for the old file: if the save rewrote it in place, the
        // new contents would show through this link too.
        let witness = root.join("config-before-save.json");
        fs::hard_link(paths.config_path(), &witness)?;

        config.default_engine = Some("lemonade".to_owned());
        config.save(&paths)?;
        let after = fs::metadata(paths.config_path())?.ino();

        let witnessed = fs::read(&witness)?;
        let loaded = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(&root);

        assert_ne!(
            before, after,
            "an overwrite that keeps the same inode rewrote the live config in \
             place, so an interrupted save can leave it truncated"
        );
        assert_eq!(
            witnessed, before_bytes,
            "save rewrote the existing config.json in place"
        );
        assert_eq!(loaded.default_engine.as_deref(), Some("lemonade"));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn saving_the_config_replaces_the_file_rather_than_rewriting_it_in_place() -> Result<()> {
        use crate::test_support::windows_file_identity;

        // The Windows counterpart of the Unix test above. The file index
        // together with the volume serial number is this platform's file
        // identity, the way an inode is on Unix: a `fs::write` over the live
        // path refills the SAME file and keeps the pair, while a
        // publish-by-rename puts a DIFFERENT file behind the name. This keeps a
        // Windows-only regression to a plain `fs::write` from passing every
        // gate.
        //
        // The identity is not optional: `GetFileInformationByHandle` either
        // fills both fields or fails, and a failure is a test error rather than
        // a silently skipped assertion.
        let (root, paths) = temp_app_paths("config-save-replaces");
        let mut config = RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        };
        config.save(&paths)?;
        let before = windows_file_identity(&paths.config_path())?;

        config.default_engine = Some("lemonade".to_owned());
        config.save(&paths)?;
        let after = windows_file_identity(&paths.config_path())?;

        let loaded = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(&root);

        assert_ne!(
            before, after,
            "an overwrite that keeps the same file identity rewrote the live \
             config in place, so an interrupted save can leave it truncated"
        );
        assert_eq!(loaded.default_engine.as_deref(), Some("lemonade"));
        Ok(())
    }

    // ── Concurrent changes ─────────────────────────────────────────

    /// The engine entry `writer` adds at `step` in [`add_engine_entries`].
    fn writer_entry(writer: &str, step: usize) -> String {
        format!("{writer}-{step}")
    }

    /// `count` updates from `writer`, each adding its own engine entry. A lost
    /// update shows up afterwards as a missing entry.
    fn add_engine_entries(paths: &AppPaths, writer: &str, count: usize) -> Result<()> {
        for step in 0..count {
            RocmCliConfig::update(paths, |config| {
                config.engine_config_mut(&writer_entry(writer, step));
                Ok(())
            })?;
        }
        Ok(())
    }

    fn missing_entries(paths: &AppPaths, writers: &[String], count: usize) -> Result<Vec<String>> {
        let config = RocmCliConfig::load(paths)?;
        Ok(writers
            .iter()
            .flat_map(|writer| (0..count).map(move |step| writer_entry(writer, step)))
            .filter(|entry| config.engine_config(entry).is_none())
            .collect())
    }

    /// Updates from several threads at once lose nothing: every entry each
    /// thread added is in the file at the end. Without the lock, a thread that
    /// loaded before another saved writes its stale copy back over that save.
    #[test]
    fn concurrent_updates_from_threads_keep_every_change() -> Result<()> {
        const STEPS: usize = 25;
        let (root, paths) = temp_app_paths("config-update-threads");
        let writers: Vec<String> = (0..4).map(|n| format!("thread{n}")).collect();
        std::thread::scope(|scope| {
            // Every writer is started before any is joined, so they overlap.
            let mut handles = Vec::new();
            for writer in &writers {
                handles.push(scope.spawn(|| add_engine_entries(&paths, writer, STEPS)));
            }
            handles
                .into_iter()
                .try_for_each(|handle| handle.join().expect("writer thread panicked"))
        })?;
        let missing = missing_entries(&paths, &writers, STEPS)?;
        let _ = fs::remove_dir_all(&root);
        assert!(missing.is_empty(), "updates were lost: {missing:?}");
        Ok(())
    }

    const UPDATE_CHILD_ROOT_ENV: &str = "ROCM_CORE_TEST_CONFIG_UPDATE_ROOT";
    const UPDATE_CHILD_WRITER_ENV: &str = "ROCM_CORE_TEST_CONFIG_UPDATE_WRITER";
    const UPDATE_CHILD_STEPS: usize = 20;

    fn paths_under(root: &Path) -> AppPaths {
        AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        }
    }

    #[test]
    #[ignore = "spawned as a child process by concurrent_updates_from_processes_keep_every_change"]
    fn config_update_child_writer() -> Result<()> {
        let (Ok(root), Ok(writer)) = (
            std::env::var(UPDATE_CHILD_ROOT_ENV),
            std::env::var(UPDATE_CHILD_WRITER_ENV),
        ) else {
            return Ok(());
        };
        add_engine_entries(&paths_under(Path::new(&root)), &writer, UPDATE_CHILD_STEPS)
    }

    /// The thread test across processes, which is how the lost updates were
    /// found: `rocm config set-*` loops run side by side. Each child is this
    /// test binary running [`config_update_child_writer`].
    #[test]
    fn concurrent_updates_from_processes_keep_every_change() -> Result<()> {
        let (root, _) = temp_app_paths("config-update-processes");
        let paths = paths_under(&root);
        let writers: Vec<String> = (0..3).map(|n| format!("process{n}")).collect();
        let exe = std::env::current_exe()?;
        let children = writers
            .iter()
            .map(|writer| {
                std::process::Command::new(&exe)
                    .args([
                        "config::tests::config_update_child_writer",
                        "--exact",
                        "--ignored",
                        "--test-threads",
                        "1",
                    ])
                    .env(UPDATE_CHILD_ROOT_ENV, &root)
                    .env(UPDATE_CHILD_WRITER_ENV, writer)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        let mut failed = Vec::new();
        for (writer, mut child) in writers.iter().zip(children) {
            let status = child.wait()?;
            if !status.success() {
                failed.push(format!("{writer}: {status}"));
            }
        }
        let missing = missing_entries(&paths, &writers, UPDATE_CHILD_STEPS)?;
        let _ = fs::remove_dir_all(&root);
        assert!(failed.is_empty(), "writer processes failed: {failed:?}");
        assert!(missing.is_empty(), "updates were lost: {missing:?}");
        Ok(())
    }

    /// An update that starts while another is between its load and its save
    /// waits for that save and starts from it. Deterministic, unlike the two
    /// tests above: the first update is held open until the second has had its
    /// chance to finish. The wait only bounds how long the second is given to
    /// get through wrongly, so a slow machine can make this pass, never fail.
    #[test]
    fn an_update_waits_for_the_one_in_progress_and_keeps_its_change() -> Result<()> {
        use std::sync::mpsc;

        let (root, paths) = temp_app_paths("config-update-waits");
        let (inside_tx, inside_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel();
        let paths_ref = &paths;
        let early = std::thread::scope(|scope| -> Result<bool> {
            let first = scope.spawn(move || {
                RocmCliConfig::update(paths_ref, |config| {
                    config.default_engine = Some("vllm".to_owned());
                    inside_tx.send(()).expect("test thread listens");
                    release_rx.recv().expect("test thread releases the update");
                    Ok(())
                })
            });
            inside_rx
                .recv()
                .expect("the first update reaches its change");
            let second = scope.spawn(move || {
                let result = RocmCliConfig::update(paths_ref, |config| {
                    config.telemetry.mode = TELEMETRY_MODE_OFF.to_owned();
                    Ok(())
                });
                let _ = done_tx.send(());
                result
            });
            let early = done_rx.recv_timeout(Duration::from_millis(500)).is_ok();
            release_tx.send(()).expect("first update waits for release");
            first.join().expect("first update panicked")?;
            second.join().expect("second update panicked")?;
            Ok(early)
        })?;
        let loaded = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(&root);

        assert!(
            !early,
            "the second update finished while the first was between its load and its save"
        );
        assert_eq!(loaded.default_engine.as_deref(), Some("vllm"));
        assert_eq!(loaded.telemetry.mode, TELEMETRY_MODE_OFF);
        Ok(())
    }

    /// The timeout error says the change was not saved, and it was not: the
    /// change never ran and the bytes on disk are the ones from before.
    #[test]
    fn an_update_that_cannot_get_the_lock_says_so_and_changes_nothing() -> Result<()> {
        use std::sync::mpsc;

        let (root, paths) = temp_app_paths("config-update-timeout");
        RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        }
        .save(&paths)?;
        let before = fs::read(paths.config_path())?;
        let (held_tx, held_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let mut ran = false;
        let paths_ref = &paths;
        let outcome = std::thread::scope(|scope| -> Result<Result<()>> {
            let holder = scope.spawn(move || -> Result<()> {
                let _lock = RocmCliConfig::lock(paths_ref)?;
                held_tx.send(()).expect("test thread listens");
                release_rx.recv().expect("test thread releases the lock");
                Ok(())
            });
            held_rx.recv().expect("the holder takes the lock");
            let outcome =
                RocmCliConfig::update_within(&paths, Duration::from_millis(100), |config| {
                    ran = true;
                    config.default_engine = Some("lemonade".to_owned());
                    Ok(())
                });
            release_tx.send(()).expect("holder waits for release");
            holder.join().expect("holder panicked")?;
            Ok(outcome)
        })?;
        let after = fs::read(paths.config_path())?;
        let _ = fs::remove_dir_all(&root);

        let message = format!("{:#}", outcome.expect_err("the lock was held"));
        assert!(
            message.contains(&paths.config_path().display().to_string())
                && message.contains("did not save its change to that file")
                && message.contains("Do not delete"),
            "{message}"
        );
        assert!(!ran, "the change ran without the lock");
        assert_eq!(
            after, before,
            "config.json changed although the update failed"
        );
        Ok(())
    }

    /// Taking the lock twice on one thread would wait for itself until the
    /// timeout; it fails at once instead, and the lock is free again once the
    /// first guard is dropped.
    #[test]
    fn a_nested_config_lock_fails_at_once_instead_of_waiting_for_itself() -> Result<()> {
        let (root, paths) = temp_app_paths("config-lock-nested");
        let held = RocmCliConfig::lock(&paths)?;
        let nested = RocmCliConfig::update(&paths, |_| Ok(()));
        drop(held);
        let after_release = RocmCliConfig::update(&paths, |config| {
            config.default_engine = Some("vllm".to_owned());
            Ok(())
        });
        let loaded = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(&root);

        let message = format!("{:#}", nested.expect_err("nested lock must fail"));
        assert!(message.contains("already holds the lock"), "{message}");
        after_release?;
        assert_eq!(loaded.default_engine.as_deref(), Some("vllm"));
        Ok(())
    }

    /// The guard cannot be moved to another thread, where dropping it would
    /// leave this thread's record of held locks behind. This compiles only
    /// while `ConfigLock` is not `Send`: for a `Send` type both impls apply
    /// and the call is ambiguous.
    #[test]
    fn a_config_lock_guard_is_not_send() {
        trait AmbiguousIfSend<A> {
            fn check() {}
        }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        #[allow(dead_code)]
        struct IsSend;
        impl<T: ?Sized + Send> AmbiguousIfSend<IsSend> for T {}
        <ConfigLock as AmbiguousIfSend<_>>::check();
    }

    const HOLDER_CHILD_ROOT_ENV: &str = "ROCM_CORE_TEST_CONFIG_LOCK_HOLDER_ROOT";

    #[test]
    #[ignore = "spawned as a child process by a_killed_holder_releases_the_config_lock"]
    fn config_lock_child_holder() -> Result<()> {
        let Ok(root) = std::env::var(HOLDER_CHILD_ROOT_ENV) else {
            return Ok(());
        };
        let root = PathBuf::from(root);
        let _lock = RocmCliConfig::lock(&paths_under(&root))?;
        fs::write(root.join("held"), b"")?;
        // Held until the parent kills this process; never released by a drop.
        std::thread::sleep(Duration::from_mins(2));
        Ok(())
    }

    /// The README's promise behind "do not delete the lock file": a command
    /// that dies while holding the lock does not leave the settings locked.
    /// A child process takes the lock and is killed without releasing it; the
    /// lock is busy while it lives and free once it is gone.
    #[test]
    fn a_killed_holder_releases_the_config_lock() -> Result<()> {
        let (root, _) = temp_app_paths("config-lock-killed-holder");
        fs::create_dir_all(&root)?;
        let paths = paths_under(&root);
        let mut child = std::process::Command::new(std::env::current_exe()?)
            .args([
                "config::tests::config_lock_child_holder",
                "--exact",
                "--ignored",
                "--test-threads",
                "1",
            ])
            .env(HOLDER_CHILD_ROOT_ENV, &root)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()?;
        let deadline = std::time::Instant::now() + Duration::from_mins(1);
        while !root.join("held").exists() && std::time::Instant::now() < deadline {
            if child.try_wait()?.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let held = root.join("held").exists();
        let while_alive =
            held.then(|| RocmCliConfig::lock_within(&paths, Duration::from_millis(100)).map(drop));
        child.kill()?;
        child.wait()?;
        let after_kill = RocmCliConfig::lock_within(&paths, Duration::from_secs(10)).map(drop);
        let _ = fs::remove_dir_all(&root);

        assert!(held, "the child process never took the lock");
        let while_alive = while_alive.expect("checked only once the child held the lock");
        assert!(
            while_alive.is_err(),
            "the lock was free while the child process held it"
        );
        after_kill.map_err(|error| error.context("the killed holder left the lock taken"))?;
        Ok(())
    }

    /// The legacy migration checks again, under the lock, that no
    /// `config.json` has appeared: one written by another command after the
    /// first check is kept, and the migration reports nothing migrated.
    ///
    /// The lock is held while the migration starts, so it passes its first
    /// check and waits; `config.json` is written and the lock released. A slow
    /// machine can make the migration reach its first check only after the
    /// write, which passes without testing the second check, never fails.
    #[test]
    fn a_legacy_migration_keeps_a_config_written_while_it_waited() -> Result<()> {
        let (root, paths) = temp_app_paths("migrate-dash-raced");
        fs::create_dir_all(&root)?;
        let legacy = root.join("legacy-config.toml");
        fs::write(&legacy, "default_engine = \"vllm\"\n")?;
        let written = RocmCliConfig {
            default_engine: Some("lemonade".to_owned()),
            ..RocmCliConfig::default()
        };
        let held = RocmCliConfig::lock(&paths)?;
        let migrated = std::thread::scope(|scope| -> Result<Option<PathBuf>> {
            let migration =
                scope.spawn(|| RocmCliConfig::migrate_legacy_dashboard_toml_from(&paths, &legacy));
            std::thread::sleep(Duration::from_millis(300));
            held.save(&written)?;
            drop(held);
            migration.join().expect("migration thread panicked")
        })?;
        let loaded = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(&root);

        assert_eq!(migrated, None, "the migration replaced a newer config.json");
        assert_eq!(loaded.default_engine.as_deref(), Some("lemonade"));
        Ok(())
    }

    /// An unreadable `config.json` stops the update before the change runs and
    /// is left byte for byte as it was, so defaults are never saved over the
    /// user's settings.
    #[test]
    fn an_update_of_an_unreadable_config_leaves_the_file_alone() -> Result<()> {
        let (root, paths) = temp_app_paths("config-update-unreadable");
        fs::create_dir_all(&paths.config_dir)?;
        let damaged: &[u8] = b"{\n  \"default_engine\": \"vllm\",\n  \"setup\": {\n    \"therock_v";
        fs::write(paths.config_path(), damaged)?;
        let mut ran = false;
        let outcome = RocmCliConfig::update(&paths, |config| {
            ran = true;
            config.telemetry.mode = TELEMETRY_MODE_OFF.to_owned();
            Ok(())
        });
        let after = fs::read(paths.config_path())?;
        let _ = fs::remove_dir_all(&root);

        let message = format!("{:#}", outcome.expect_err("an unreadable config must fail"));
        assert!(message.contains("Repair that file"), "{message}");
        assert!(!ran, "the change ran on settings that were never loaded");
        assert_eq!(after, damaged, "the unreadable config.json was rewritten");
        Ok(())
    }

    /// When the change itself fails, nothing is saved: a field it set before
    /// failing never reaches the file, which keeps its bytes from before.
    #[test]
    fn an_update_whose_change_fails_saves_nothing() -> Result<()> {
        let (root, paths) = temp_app_paths("config-update-change-fails");
        RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        }
        .save(&paths)?;
        let before = fs::read(paths.config_path())?;
        let outcome = RocmCliConfig::update(&paths, |config| -> Result<()> {
            config.default_engine = Some("lemonade".to_owned());
            bail!("the change refused")
        });
        let after = fs::read(paths.config_path())?;
        let _ = fs::remove_dir_all(&root);

        let message = format!("{:#}", outcome.expect_err("the change failed"));
        assert!(message.contains("the change refused"), "{message}");
        assert_eq!(after, before, "a failed change was saved");
        Ok(())
    }

    /// Production code changes `config.json` only under [`ConfigLock`]. Saving
    /// through the lock is `lock.save(&config)`, which names no paths, so a
    /// `.save(` whose argument mentions `paths` saves settings without the
    /// lock, and loses whatever another command saved since they were loaded.
    /// So does `RocmCliConfig::save(&config, &paths)`, and so does writing,
    /// renaming or copying onto `config_path()` directly. This reads the
    /// sources of the apps, crates, engines and `xtask`, cut at their test
    /// modules. The fixture files below are test-only modules, declared under
    /// `#[cfg(test)]` where they are used.
    ///
    /// What it does not catch: a save whose paths variable is named something
    /// else, code after a test module that is named differently, or a
    /// `lock.save(&settings)` of settings loaded before the lock was taken.
    /// The last is what each locked change's own test catches (they pass a
    /// stale copy in and check that the change on disk survives); review
    /// catches the rest. This catches the ordinary way of adding such a writer.
    #[test]
    fn production_code_saves_the_config_only_under_its_lock() {
        fn rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
            for entry in fs::read_dir(dir).expect("source folder readable").flatten() {
                let path = entry.path();
                if path.is_dir() {
                    rust_files(&path, found);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    found.push(path);
                }
            }
        }
        /// `source` up to its test module, without `//` comments.
        fn production_code(source: &str) -> String {
            // An inline test module only: an out-of-line `mod tests;` is a
            // declaration, and the production code after it is scanned.
            let end = [
                "#[cfg(test)]\nmod tests {",
                "#[cfg(test)]\npub(crate) mod tests {",
            ]
            .iter()
            .filter_map(|marker| source.find(marker))
            .min()
            .unwrap_or(source.len());
            source[..end]
                .lines()
                .map(|line| line.split("//").next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n")
        }
        /// The argument text of every `.save(` call in `code`.
        fn save_arguments(code: &str) -> Vec<&str> {
            code.match_indices(".save(")
                .map(|(at, call)| {
                    let rest = &code[at + call.len()..];
                    &rest[..rest.find(')').unwrap_or(rest.len())]
                })
                .collect()
        }

        let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("the crate sits two levels below the workspace root");
        let mut roots = vec![
            workspace.join("apps/rocm/src"),
            workspace.join("apps/rocmd/src"),
            workspace.join("xtask/src"),
        ];
        for parent in ["crates", "engines"] {
            for member in fs::read_dir(workspace.join(parent))
                .expect("workspace folder readable")
                .flatten()
            {
                let src = member.path().join("src");
                if src.is_dir() {
                    roots.push(src);
                }
            }
        }
        let mut sources = Vec::new();
        for root in &roots {
            rust_files(root, &mut sources);
        }
        assert!(sources.len() > 100, "the scan found the source tree");

        // Test-only modules, each declared under `#[cfg(test)]` where it is used.
        let fixtures = [
            "apps/rocm/src/test_support.rs",
            "apps/rocm/src/therock/python_config_props.rs",
            "crates/rocm-core/src/config_proptests.rs",
            "crates/rocm-core/src/persisted_paths_props.rs",
        ];
        let mut findings = Vec::new();
        for path in sources {
            let relative = path
                .strip_prefix(workspace)
                .expect("source under the workspace")
                .to_string_lossy()
                .replace('\\', "/");
            if fixtures.contains(&relative.as_str()) {
                continue;
            }
            let code = production_code(&fs::read_to_string(&path).expect("source readable"));
            for argument in save_arguments(&code) {
                if argument.contains("paths") {
                    findings.push(format!("{relative}: .save({argument})"));
                }
            }
            for line in code.lines() {
                let line = line.trim();
                let direct_write = line.contains("config_path()")
                    && [
                        "fs::write(",
                        "write_file_atomically(",
                        "fs::rename(",
                        "fs::copy(",
                    ]
                    .iter()
                    .any(|write| line.contains(write));
                if line.contains("RocmCliConfig::save(") || direct_write {
                    findings.push(format!("{relative}: {line}"));
                }
            }
        }
        assert!(
            findings.is_empty(),
            "these save the config without its lock; load and save through \
             `RocmCliConfig::update` or `RocmCliConfig::lock` instead: {findings:?}"
        );
    }
}
