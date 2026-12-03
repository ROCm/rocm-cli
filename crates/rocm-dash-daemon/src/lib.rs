// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! rocm-dash-daemon — daemon library.
//!
//! Runs on the GPU host and serves NDJSON snapshot/bench streams to `rocm`
//! TUI clients over a Unix socket. The composition-root binary (`rocm`)
//! drives this library via its `serve` subcommand.

pub mod bench_ring;
pub mod demo;
pub mod persist;
pub mod registry;
pub mod runner;
pub mod server;
pub mod snapshot_ring;
pub mod transport;

/// Daemon version, surfaced in the `Welcome` handshake. The release version
/// `build-support/version.rs` resolves, not the workspace package version.
pub const DAEMON_VERSION: &str = env!("ROCM_CLI_VERSION_NUMBER");

pub use rocm_dash_collectors::bench_load;
pub use runner::RunnerOptions;
pub use server::run;

#[cfg(test)]
mod tests {
    use super::DAEMON_VERSION;

    /// The dash header prints this as `rocm daemon <version>`. It must be the
    /// version `build-support/version.rs` resolves for `rocm --version`, not the
    /// workspace package version, which is not bumped per release. Reverting
    /// `DAEMON_VERSION` to `CARGO_PKG_VERSION` fails this on any non-release
    /// build, where the resolved version is `0.0.0-dev`.
    #[test]
    fn daemon_version_is_the_version_the_cli_reports() {
        assert_eq!(DAEMON_VERSION, env!("ROCM_CLI_VERSION_NUMBER"));
        assert!(
            env!("ROCM_CLI_VERSION").starts_with(&format!("{DAEMON_VERSION} (")),
            "{DAEMON_VERSION} does not lead {}",
            env!("ROCM_CLI_VERSION")
        );
    }
}
