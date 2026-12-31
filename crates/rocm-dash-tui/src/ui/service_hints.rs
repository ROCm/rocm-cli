// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm services` commands this crate prints as hints, and the words of the
//! command it runs, in one place.
//!
//! A copy of `rocm_core::service_hints`, which every other message that names a
//! `rocm services` command is built from: this crate may not depend on
//! `rocm-core` (`xtask/src/crate_edges.rs` forbids `rocm-dash-tui ->
//! rocm-core`; its tests may, for their scratch directories). The tests in
//! `apps/rocm/src/service_hints.rs`, the one crate whose own code reaches both,
//! hold each function here to the builder it copies, as they hold
//! [`quote_display_arg`](crate::ui::exec::quote_display_arg) to the CLI's
//! quoter.
//! `a_production_source_names_no_services_command_outside_the_hint_builders`
//! in `apps/rocm/src/advised_commands.rs` fails a hint typed anywhere else.

use crate::ui::exec::quote_display_arg;

/// The subcommand of `rocm` that holds the local-server commands.
const SERVICES: &str = "services";

/// The launcher card's label for the commands the Services overlay runs.
pub const SERVICES_FAMILY_LABEL: &str = "rocm services …";

/// The `rocm services <action> <id> --yes` command as the approval preview
/// shows it.
///
/// `exe` is how the CLI the overlay runs is named
/// ([`exe_label`](crate::ui::exec::exe_label)). `service_id` is quoted, so the
/// line is the argv it names even for an id that is not one inert word.
pub fn service_action_preview(exe: &str, action: &str, service_id: &str) -> String {
    format!(
        "{exe} {SERVICES} {action} {} --yes",
        quote_display_arg(service_id)
    )
}

/// The arguments after the CLI's name that [`service_action_preview`] shows.
pub fn service_action_args(action: &str, service_id: &str) -> Vec<String> {
    vec![
        SERVICES.to_owned(),
        action.to_owned(),
        service_id.to_owned(),
        "--yes".to_owned(),
    ]
}

/// The `services <action>` words of the command the approval preview says it
/// runs.
pub fn service_action_words(action: &str) -> String {
    format!("{SERVICES} {action}")
}

/// The directly-runnable `rocm services stop <id> --yes` hint.
pub fn service_stop_hint(service_id: &str) -> String {
    service_action_preview("rocm", "stop", service_id)
}

/// `rocm services`, which lists the running local servers.
pub fn services_overview_hint() -> String {
    "rocm services".to_owned()
}

/// `rocm services list --all`, which also lists the failed, stopped and old
/// records a plain `list` hides.
pub fn services_list_all_hint() -> String {
    "rocm services list --all".to_owned()
}
