// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! TOML config loaded from `~/.config/rocm-dash/config.toml`. Missing = defaults.
//!
//! This standalone dashboard config (daemon, TUI and per-engine sections) is separate from the
//! unified `rocm` configuration, `rocm-core`'s `RocmCliConfig`, whose dashboard section
//! `rocm dash` reads. Outside tests, only the TUI's chat-endpoint save (`persist_chat_endpoint`
//! in `rocm-dash-tui`'s `app/chat.rs`) loads and writes this file.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tracing::{debug, warn};

/// Default config location: `$XDG_CONFIG_HOME/rocm-dash/config.toml`
/// (or `~/.config/rocm-dash/config.toml` on Linux).
pub fn default_config_path() -> Option<PathBuf> {
    dirs::config_dir().map(|p| p.join("rocm-dash").join("config.toml"))
}

impl Config {
    /// Load config from the given path. Returns `Ok(Config::default())` if the
    /// file does not exist; `Err` only on read/parse failure.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            debug!(path = %path.display(), "config file not found, using defaults");
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path).map_err(ConfigError::Io)?;
        let cfg: Self = toml::from_str(&raw).map_err(|e| ConfigError::Parse(e.to_string()))?;
        Ok(cfg)
    }

    /// Load from the default path. Missing file → defaults; bad file → warn + defaults.
    pub fn load_default() -> Self {
        let Some(path) = default_config_path() else {
            return Self::default();
        };
        match Self::load(&path) {
            Ok(c) => c,
            Err(e) => {
                warn!(path = %path.display(), error = %e, "failed to load config; using defaults");
                Self::default()
            }
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse: {0}")]
    Parse(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    /// Default serving engine (rocm-cli parity). `None` → platform default.
    /// Plain data only — `serve`/`engines` read this; no behavior lives in core.
    /// Declared first so it serializes as a top-level scalar before the tables.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_engine: Option<String>,
    #[serde(default)]
    pub daemon: DaemonConfig,
    #[serde(default)]
    pub tui: TuiConfig,
    /// Per-engine user preferences (runtime/env ids), keyed by engine name.
    /// Plain data mirrored from rocm-cli's `EngineUserConfig`. Serialized last
    /// (a map of tables). Empty map is omitted.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub engines: BTreeMap<String, EngineConfig>,
}

/// Per-engine user preferences. Plain data only (mirrors rocm-cli's `EngineUserConfig`).
///
/// No I/O or behavior lives in core. Immutable config transforms + persistence
/// live in the `rocm` binary, off the core boundary.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_runtime_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_env_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_installed_runtime_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_installed_env_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonConfig {
    /// `unix:/path/to.sock` or `tcp:host:port`.
    pub listen: String,
    /// Optional shared secret. Required for TCP, ignored for Unix sockets.
    pub token: Option<String>,
    #[serde(with = "duration_secs")]
    pub gpu_tick: Duration,
    #[serde(with = "duration_secs")]
    pub discovery_tick: Duration,
    #[serde(with = "duration_secs")]
    pub instance_tick: Duration,
    /// Tail this single CSV file for new normalized benchmark rows (despite
    /// the field name, `CsvBenchTailer` opens it as one file, not a directory).
    pub bench_results_dir: Option<PathBuf>,
}

/// Default Unix-socket address for the telemetry daemon.
///
/// Chooses a socket location whose *parent* directory is always user-owned, so
/// the daemon can tighten it to mode `0o700` without the `EPERM` that results
/// from trying to `chmod` a shared, root-owned `/tmp` (mode `1777`). Precedence
/// mirrors `rocm-core`'s `default_dashboard_socket` so the canonical `rocm`
/// config and a standalone `rocm-dash` config resolve to the same place:
///
/// 1. `$XDG_RUNTIME_DIR` — already mode `0700` on systemd systems, ideal.
/// 2. `$HOME/.rocm/data/telemetry` — standard per-user data dir.
/// 3. `temp_dir()/rocm-<user>` — user-named subdir so the parent is something
///    the daemon creates and owns, not `/tmp` itself.
///
/// In `rocm-core` the tier chain is shared as `runtime::user_runtime_dir`. This
/// crate keeps its own copy on purpose: it is a standalone library with a
/// deliberately lean dependency set, and depending on `rocm-core` to share ~30
/// lines would pull in that crate's whole graph. Keep the two in sync — the
/// tests below mirror `rocm-core`'s so a divergence is caught.
fn default_socket() -> String {
    let path = socket_path(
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

/// Pure core of [`default_socket`]: resolve the socket path from explicit env
/// inputs so the precedence is testable without mutating process-global env vars
/// (unsafe and racy under parallel tests in edition 2024). Precedence:
///
/// 1. `$XDG_RUNTIME_DIR` — already mode `0700` on systemd systems, ideal.
/// 2. `$HOME/.rocm/data/telemetry` — standard per-user data dir.
/// 3. `temp_dir()/rocm-<user>` — user-named subdir so the parent is something
///    the daemon creates and owns, not `/tmp` itself.
fn socket_path(
    xdg_runtime_dir: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
    user: Option<String>,
    temp_dir: PathBuf,
) -> PathBuf {
    xdg_runtime_dir
        .filter(|v| !v.is_empty())
        .map(|d| PathBuf::from(d).join("rocmdashd.sock"))
        .or_else(|| {
            home.filter(|v| !v.is_empty()).map(|h| {
                PathBuf::from(h)
                    .join(".rocm")
                    .join("data")
                    .join("telemetry")
                    .join("rocmdashd.sock")
            })
        })
        .unwrap_or_else(|| {
            let raw = user.unwrap_or_else(|| "user".to_owned());
            // Sanitize: keep only alphanumeric, hyphen, and underscore so a path
            // separator or `..` in the env var cannot escape the subdirectory.
            let sanitized: String = raw
                .chars()
                .map(|c| {
                    if c.is_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let sanitized = if sanitized.is_empty() {
                "user".to_owned()
            } else {
                sanitized
            };
            temp_dir
                .join(format!("rocm-{sanitized}"))
                .join("rocmdashd.sock")
        })
}

/// Default CSV file the standalone dashboard daemon tails for normalized
/// benchmark rows. The data-dir override wins; otherwise this legacy config
/// surface uses `$HOME/.rocm/bench/results.csv`.
///
/// The unified `rocm` command and daemon share `rocm_core::AppPaths`, including
/// managed-root resolution. This standalone config does not read rocm-core's
/// JSON config, so managed-root users must set `ROCM_CLI_DATA_DIR` when launching
/// a standalone dashboard daemon. Normal `rocm daemon` usage is unaffected.
fn default_bench_results_dir() -> Option<PathBuf> {
    bench_results_dir_from_env(
        std::env::var_os("ROCM_CLI_DATA_DIR"),
        std::env::var_os("HOME"),
    )
}

/// Resolve the standalone daemon's tailed bench CSV from explicit environment
/// inputs without mutating process-global variables in tests.
fn bench_results_dir_from_env(
    data_dir_override: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    data_dir_override
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            home.filter(|v| !v.is_empty())
                .map(|home| PathBuf::from(home).join(".rocm"))
        })
        .map(|data_dir| data_dir.join("bench").join("results.csv"))
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            listen: default_socket(),
            token: None,
            gpu_tick: Duration::from_secs(1),
            discovery_tick: Duration::from_secs(5),
            instance_tick: Duration::from_secs(2),
            bench_results_dir: default_bench_results_dir(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuiConfig {
    pub connect: String,
    pub theme: String,
    /// Base URL of an OpenAI-compatible endpoint for the chat surface.
    /// Plain data only — the actual HTTP/async client lives in the TUI crate
    /// (core stays render/async-free; no tokio/ratatui at this boundary).
    #[serde(default)]
    pub chat_url: Option<String>,
    /// Model name to request on the chat endpoint. Plain data only.
    #[serde(default)]
    pub chat_model: Option<String>,
    /// Optional custom auth header NAME for gateways that don't use
    /// `Authorization: Bearer` (e.g. `Ocp-Apim-Subscription-Key` for Azure APIM).
    /// The header NAME is plain data; the secret VALUE is still env-only.
    #[serde(default)]
    pub chat_auth_header: Option<String>,
}

impl Default for TuiConfig {
    fn default() -> Self {
        Self {
            connect: default_socket(),
            theme: "default-dark".into(),
            chat_url: None,
            chat_model: None,
            chat_auth_header: None,
        }
    }
}

mod duration_secs {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::time::Duration;

    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        d.as_secs_f64().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        let secs = f64::deserialize(d)?;
        // try_from_secs_f64 rejects NaN, negative, inf, and overflow.
        Duration::try_from_secs_f64(secs)
            .map_err(|e| serde::de::Error::custom(format!("invalid duration: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn daemon_toml_with_gpu_tick(gpu_tick: &str) -> String {
        format!(
            "[daemon]\nlisten = \"unix:/tmp/test.sock\"\n\
             discovery_tick = 5.0\ninstance_tick = 2.0\ngpu_tick = {gpu_tick}\n"
        )
    }

    #[test]
    fn duration_rejects_negative_gpu_tick() {
        assert!(
            toml::from_str::<Config>(&daemon_toml_with_gpu_tick("-1.0")).is_err(),
            "negative gpu_tick must be rejected"
        );
    }

    #[test]
    fn duration_rejects_negative_discovery_tick() {
        let toml = "[daemon]\nlisten = \"unix:/tmp/test.sock\"\n\
                    gpu_tick = 1.0\ninstance_tick = 2.0\ndiscovery_tick = -0.001\n";
        assert!(
            toml::from_str::<Config>(toml).is_err(),
            "negative discovery_tick must be rejected"
        );
    }

    #[test]
    fn duration_accepts_valid_positive() {
        let c: Config = toml::from_str(&daemon_toml_with_gpu_tick("0.5")).unwrap();
        assert_eq!(c.daemon.gpu_tick, std::time::Duration::from_millis(500));
    }

    #[test]
    fn defaults_serialize_and_round_trip() {
        let c = Config::default();
        let s = toml::to_string(&c).unwrap();
        let back: Config = toml::from_str(&s).unwrap();
        assert_eq!(back.daemon.listen, c.daemon.listen);
        assert_eq!(back.tui.theme, c.tui.theme);
        // Chat fields default to None and survive a round-trip.
        assert_eq!(back.tui.chat_url, None);
        assert_eq!(back.tui.chat_model, None);
    }

    #[test]
    fn chat_fields_round_trip_when_set_and_default_when_absent() {
        // Explicit values survive a TOML round-trip.
        let mut c = Config::default();
        c.tui.chat_url = Some("http://127.0.0.1:8000".into());
        c.tui.chat_model = Some("llama-3.1-8b".into());
        c.tui.chat_auth_header = Some("Ocp-Apim-Subscription-Key".into());
        let s = toml::to_string(&c).unwrap();
        let back: Config = toml::from_str(&s).unwrap();
        assert_eq!(back.tui.chat_url.as_deref(), Some("http://127.0.0.1:8000"));
        assert_eq!(back.tui.chat_model.as_deref(), Some("llama-3.1-8b"));
        assert_eq!(
            back.tui.chat_auth_header.as_deref(),
            Some("Ocp-Apim-Subscription-Key")
        );

        // A [tui] table omitting the chat keys still parses (serde default).
        let partial = "[tui]\nconnect = \"unix:/tmp/x.sock\"\ntheme = \"nord\"\n";
        let parsed: Config = toml::from_str(partial).expect("partial tui parses");
        assert_eq!(parsed.tui.chat_url, None);
        assert_eq!(parsed.tui.chat_model, None);
    }

    #[test]
    fn engine_fields_round_trip_and_default_when_absent() {
        // default_engine + per-engine prefs survive a TOML round-trip.
        let mut c = Config {
            default_engine: Some("vllm".into()),
            ..Default::default()
        };
        c.engines.insert(
            "vllm".into(),
            EngineConfig {
                preferred_env_id: Some("env-1".into()),
                last_installed_runtime_id: Some("therock-release".into()),
                ..Default::default()
            },
        );
        let s = toml::to_string(&c).unwrap();
        let back: Config = toml::from_str(&s).unwrap();
        assert_eq!(back.default_engine.as_deref(), Some("vllm"));
        assert_eq!(
            back.engines["vllm"].preferred_env_id.as_deref(),
            Some("env-1")
        );
        assert_eq!(
            back.engines["vllm"].last_installed_runtime_id.as_deref(),
            Some("therock-release")
        );
        // The chat fields shipped earlier still round-trip alongside the new ones.
        assert_eq!(back.tui.theme, c.tui.theme);

        // A config omitting the engine keys parses to defaults (no engine config).
        let parsed: Config =
            toml::from_str("[tui]\nconnect = \"unix:/tmp/x.sock\"\ntheme = \"nord\"\n")
                .expect("partial config parses");
        assert_eq!(parsed.default_engine, None);
        assert!(parsed.engines.is_empty());
    }

    #[test]
    fn load_missing_file_returns_defaults() {
        let mut p = std::env::temp_dir();
        p.push(format!("rocm-dash-no-such-{}.toml", std::process::id()));
        let c = Config::load(&p).expect("missing file is not an error");
        assert_eq!(c.daemon.listen, Config::default().daemon.listen);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn load_overrides_only_specified_fields() {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "rocm-dash-partial-{}-{}.toml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(
            &p,
            r#"
[daemon]
listen = "unix:/tmp/custom.sock"
token = "secret"
gpu_tick = 0.5
discovery_tick = 10
instance_tick = 3

[tui]
connect = "unix:/tmp/custom.sock"
theme = "default-dark"
"#,
        )
        .unwrap();
        let c = Config::load(&p).expect("load");
        assert_eq!(c.daemon.listen, "unix:/tmp/custom.sock");
        assert_eq!(c.daemon.token.as_deref(), Some("secret"));
        assert_eq!(c.daemon.gpu_tick.as_secs_f64(), 0.5);
        assert_eq!(c.daemon.discovery_tick.as_secs(), 10);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn load_bad_toml_is_error() {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "rocm-dash-bad-{}-{}.toml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&p, "this is = not = valid = toml").unwrap();
        assert!(Config::load(&p).is_err());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn default_socket_never_parents_at_bare_temp_dir() {
        // Regression: whatever tier is chosen, the default socket must NOT sit
        // directly in the temp dir. A bare `/tmp/rocmdashd.sock` makes the daemon
        // try to chmod /tmp (a shared, root-owned dir) and abort with EPERM. The
        // parent must be a directory the daemon can create or already owns.
        let socket = Config::default().daemon.listen;
        let path = socket
            .strip_prefix("unix:")
            .expect("default socket must be a unix: address");
        let parent = std::path::Path::new(path)
            .parent()
            .expect("socket must have a parent directory");
        assert_ne!(
            parent,
            std::env::temp_dir(),
            "socket parent must be a subdir, not the bare temp dir: {socket}"
        );
        // daemon and tui defaults must agree so a default client finds the daemon.
        assert_eq!(
            Config::default().daemon.listen,
            Config::default().tui.connect
        );
    }

    #[test]
    fn socket_path_prefers_xdg_runtime_dir() {
        // Tier 1: $XDG_RUNTIME_DIR is already mode 0700 on systemd systems, so it
        // is the ideal parent and must win over $HOME and the temp dir.
        let path = socket_path(
            Some("/run/user/1000".into()),
            Some("/home/alice".into()),
            Some("alice".to_owned()),
            PathBuf::from("/tmp"),
        );
        assert_eq!(path, PathBuf::from("/run/user/1000/rocmdashd.sock"));
    }

    #[test]
    fn socket_path_falls_back_to_home_then_temp() {
        // Tier 2: no XDG → per-user data dir under $HOME.
        let path = socket_path(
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
        let path = socket_path(None, None, Some("alice".to_owned()), PathBuf::from("/tmp"));
        assert_eq!(path, PathBuf::from("/tmp/rocm-alice/rocmdashd.sock"));
    }

    #[test]
    fn socket_path_sanitizes_user_and_skips_empty_env() {
        // An empty XDG/HOME value is treated as unset (falls through), and a user
        // name with path separators cannot escape the intended subdirectory.
        let path = socket_path(
            Some("".into()),
            Some("".into()),
            Some("../../etc".to_owned()),
            PathBuf::from("/tmp"),
        );
        assert_eq!(path, PathBuf::from("/tmp/rocm-______etc/rocmdashd.sock"));

        // No user name at all still yields a valid per-user subdir.
        let path = socket_path(None, None, None, PathBuf::from("/tmp"));
        assert_eq!(path, PathBuf::from("/tmp/rocm-user/rocmdashd.sock"));

        // A bare empty user name (as opposed to unset) also falls back to "user".
        let path = socket_path(None, None, Some(String::new()), PathBuf::from("/tmp"));
        assert_eq!(path, PathBuf::from("/tmp/rocm-user/rocmdashd.sock"));
    }

    #[test]
    fn bench_results_dir_from_env_uses_home_rocm_without_extra_data_segment() {
        // EAI-7361: the Bench panel stayed permanently empty because this
        // default was `None` — the daemon never tailed any file unless the
        // user hand-edited a config file, even after running `rocm bench
        // load`. Must resolve to the SAME absolute path `rocm bench load`
        // writes to by default: `$HOME/.rocm/bench/results.csv`. Critically
        // there is NO `/data/` segment — rocm-core's `default_data_dir()` is
        // `$HOME/.rocm` itself, so an earlier `$HOME/.rocm/data/...` default
        // would never line up with the producer.
        let dir = bench_results_dir_from_env(None, Some("/home/alice".into()));
        assert_eq!(
            dir,
            Some(PathBuf::from("/home/alice/.rocm/bench/results.csv"))
        );
    }

    #[test]
    fn bench_results_dir_from_env_honors_the_data_dir_override() {
        // Mirrors `AppPaths::discover`: `ROCM_CLI_DATA_DIR` wins over `$HOME`
        // so the standalone daemon tails exactly what a producer with the same
        // override set writes.
        let dir = bench_results_dir_from_env(
            Some("/mnt/scratch/rocm".into()),
            Some("/home/alice".into()),
        );
        assert_eq!(
            dir,
            Some(PathBuf::from("/mnt/scratch/rocm/bench/results.csv"))
        );
    }

    #[test]
    fn bench_results_dir_from_env_is_none_when_unset_or_empty() {
        assert_eq!(bench_results_dir_from_env(None, None), None);
        assert_eq!(
            bench_results_dir_from_env(Some(String::new().into()), Some(String::new().into())),
            None
        );
    }

    #[test]
    fn daemon_config_default_populates_bench_results_dir_when_home_is_set() {
        // Only meaningful where $HOME is actually set (true in this repo's CI
        // and dev environments); skip rather than assert a specific value we
        // don't control.
        if std::env::var_os("HOME").is_some_and(|h| !h.is_empty()) {
            assert!(DaemonConfig::default().bench_results_dir.is_some());
        }
    }
}
