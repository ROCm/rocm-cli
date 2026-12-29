// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Data returned by the dashboard log readers.

use serde::{Deserialize, Serialize};

pub const DASH_LOG_STREAM_OPTION: &str = "dash-stream";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceLogInfo {
    pub service: String,
    pub engine: String,
    pub status: String,
    pub endpoint: String,
    pub details_file: String,
    pub log_file: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub enum ServiceLogEvent {
    Info(ServiceLogInfo),
    Line(String),
}

pub const DASH_ACTIVITY_OPTION: &str = "dash-activity";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivitySnapshot {
    pub lifecycle_file: String,
    pub cli_directory: String,
    pub tui_directory: String,
    pub entries: Vec<ActivityEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityEntry {
    pub source: ActivitySource,
    pub text: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum ActivitySource {
    Cli,
    Tui,
}

impl ActivitySource {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cli => "CLI",
            Self::Tui => "TUI",
        }
    }
}
