// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The command words the scenarios type after `rocm` and `rocmd`, in one place.
//!
//! A step file builds the arguments of a command from these constants and does
//! not spell a command or subcommand name as a string literal, so renaming a
//! command is an edit here that reaches every scenario, instead of a search
//! through the step files for a word that also means other things (`list`,
//! `status`, `stop`). Each command is a constant; its subcommands are constants
//! in a module named after it (`cmd::services::LIST` after `cmd::SERVICES`).
//!
//! Flags and values stay literals in the step files. A word belongs here when it
//! names a command or subcommand of the binary under test, hidden ones included
//! (the scenarios that drive them), and not when it is another program's
//! (`docker run`, `python -m rocm_sdk version`). `tests/command_words.rs` fails
//! when a step file spells one of these words as a literal in an argument list.

pub const AUTOMATIONS: &str = "automations";
pub const BENCH: &str = "bench";
pub const BOOTSTRAP: &str = "bootstrap";
pub const CHAT: &str = "chat";
pub const COMFYUI: &str = "comfyui";
pub const CONFIG: &str = "config";
pub const DAEMON: &str = "daemon";
pub const DASH: &str = "dash";
pub const DIAGNOSE: &str = "diagnose";
pub const ENGINES: &str = "engines";
pub const EXAMINE: &str = "examine";
pub const FIX: &str = "fix";
pub const HELP: &str = "help";
pub const INSTALL: &str = "install";
pub const LOGS: &str = "logs";
pub const MCP_CALL: &str = "mcp-call";
pub const MODEL: &str = "model";
pub const REMOTE: &str = "remote";
pub const RUNTIMES: &str = "runtimes";
pub const SERVE: &str = "serve";
pub const SERVICES: &str = "services";
pub const STORAGE: &str = "storage";
pub const UNINSTALL: &str = "uninstall";
pub const UPDATE: &str = "update";
pub const VERSION: &str = "version";

/// The subcommands of `rocm automations`.
pub mod automations {
    pub const DISABLE: &str = "disable";
    pub const ENABLE: &str = "enable";
}

/// The subcommands of `rocm bench`.
pub mod bench {
    pub const LOAD: &str = "load";
}

/// The subcommands of `rocm bootstrap`.
pub mod bootstrap {
    pub const SETUP: &str = "setup";
}

/// The subcommands of `rocm comfyui`.
pub mod comfyui {
    pub const INSTALL: &str = "install";
    pub const LOGS: &str = "logs";
    pub const START: &str = "start";
    pub const STATUS: &str = "status";
    pub const STOP: &str = "stop";
}

/// The subcommands of `rocm config`.
pub mod config {
    pub const CLEAR_DEFAULT_ENGINE: &str = "clear-default-engine";
    pub const CLEAR_DEFAULT_RUNTIME: &str = "clear-default-runtime";
    pub const CLEAR_PLANNER_PROVIDER: &str = "clear-planner-provider";
    pub const DATA: &str = "data";
    pub const DISABLE_PROVIDER: &str = "disable-provider";
    pub const ENABLE_PROVIDER: &str = "enable-provider";
    pub const SET_DEFAULT_ENGINE: &str = "set-default-engine";
    pub const SET_DEFAULT_RUNTIME: &str = "set-default-runtime";
    pub const SET_ENGINE: &str = "set-engine";
    pub const SET_PLANNER_PROVIDER: &str = "set-planner-provider";
    pub const SET_PROVIDER_KEY: &str = "set-provider-key";
    pub const SET_TELEMETRY: &str = "set-telemetry";
}

/// The subcommands of `rocm engines`.
pub mod engines {
    pub const INSTALL: &str = "install";
    pub const LIST: &str = "list";
    pub const SHELL: &str = "shell";
}

/// The subcommands of `rocm install`.
pub mod install {
    pub const DRIVER: &str = "driver";
    pub const SDK: &str = "sdk";
    pub const VLLM: &str = "vllm";
}

/// The subcommands of `rocm remote`.
pub mod remote {
    pub const ATTACH: &str = "attach";
    pub const DOCTOR: &str = "doctor";
    pub const SERVE: &str = "serve";
    pub const STATUS: &str = "status";
    pub const STOP: &str = "stop";
    pub const TARGETS: &str = "targets";
}

/// The subcommands of `rocm runtimes`.
pub mod runtimes {
    pub const ACTIVATE: &str = "activate";
    pub const ADOPT: &str = "adopt";
    pub const IMPORT: &str = "import";
    pub const LIST: &str = "list";
    pub const ROLLBACK: &str = "rollback";
    pub const UNINSTALL: &str = "uninstall";
}

/// The subcommands of `rocm services`.
pub mod services {
    pub const LIST: &str = "list";
    pub const LOGS: &str = "logs";
    pub const PRUNE: &str = "prune";
    pub const REMOVE: &str = "remove";
    pub const RESTART: &str = "restart";
    pub const STOP: &str = "stop";
}

/// The subcommands of `rocm storage`.
pub mod storage {
    pub const REMOVE_DOWNLOADS: &str = "remove-downloads";
    pub const REPORT: &str = "report";
}

/// The subcommands only `rocmd` has.
pub mod rocmd {
    pub const BRIDGE_SNAPSHOT: &str = "bridge-snapshot";
    pub const RUN: &str = "run";
    pub const SANDBOX_RUN: &str = "sandbox-run";
    pub const SANDBOX_TOOL: &str = "sandbox-tool";
    pub const STATUS: &str = "status";
}
