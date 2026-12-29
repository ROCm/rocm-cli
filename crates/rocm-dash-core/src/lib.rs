// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! rocm-dash-core
//!
//! Pure types, traits, schemas, and the reducer for rocm-dash.
//! No rendering deps. No async deps at the type boundary.
//!
//! `State::apply` in `state` is the pure reducer, in the style of The Elm
//! Architecture.

pub mod bench_rollup;
pub mod bench_schema;
pub mod chat_error;
pub mod chat_template;
pub mod config;
pub mod efficiency;
pub mod metrics;
pub mod observation;
pub mod partition;
pub mod persist;
pub mod protocol;
pub mod service_logs;
pub mod state;
pub mod traits;
pub mod vram;

pub use bench_rollup::{PassNRollup, rollup_pass_n, row_verdict};
pub use bench_schema::BenchmarkRow;
pub use metrics::{
    GpuMetrics, Instance, ObservationFreshness, ObservationMetadata, Snapshot, SystemMetrics,
};
pub use observation::{GenerationObservationTracker, observation_validity, rate_window};
pub use partition::{ComputePartitionMode, MemoryPartitionMode};
pub use protocol::{Command, Event};

/// The phrase for a serve port that is not yet resolved.
///
/// The dash approval card and the `rocm serve` plan output both print it, so the
/// two surfaces cannot drift apart in wording.
///
/// The wizard cannot truthfully promise a concrete port before the CLI leases
/// one, so it says exactly this and the launch output prints the resolved
/// endpoint.
pub const AUTO_PORT_NOTE: &str = "Port: automatic; endpoint shown after launch";
pub use state::{SideEffect, State, StateEvent};
