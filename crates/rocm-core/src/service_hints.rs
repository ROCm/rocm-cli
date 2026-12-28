// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Every next-step hint that names a `rocm services` command.
//!
//! A message that sends the user to `rocm services …` calls a builder here
//! instead of typing the command, so renaming the command group, or changing how
//! a hint spells it, is an edit to this file.
//! `a_production_source_names_no_services_command_outside_the_hint_builders` in
//! `apps/rocm/src/advised_commands.rs` fails a hint typed anywhere else, and
//! lists the few files that legitimately hold the command (the help text, and a
//! command sent to a remote machine rather than shown).
//!
//! A service id goes through [`posix_shell_quote`] here, once: an id that is not
//! a single inert word still pastes back as one argument, and an ordinary id is
//! printed unchanged. Where the hint stands for any service rather than one, it
//! takes [`ServiceRef::Placeholder`] and prints [`SERVICE_ID_PLACEHOLDER`]
//! bare.
//!
//! `rocm-dash-tui` may not depend on this crate (`xtask/src/crate_edges.rs`),
//! so it keeps a copy of the few hints it prints in `ui/service_hints.rs`; a
//! test in `apps/rocm/src/service_hints.rs` holds that copy to these builders.
//!
//! The macros at the top exist for the `fix` catalog, whose entries are
//! `&'static str` fields a function cannot fill: a `const` cannot be spliced
//! into `concat!`, a macro that expands to a literal can. The functions below
//! are built from the same macros, so the two cannot differ.

use crate::posix_shell_quote;

/// The words every `rocm services` hint starts with.
macro_rules! services_prefix {
    () => {
        "rocm services"
    };
}

/// What a hint prints where it stands for any service rather than one.
macro_rules! service_id_placeholder {
    () => {
        "<service-id>"
    };
}

/// `rocm services list`.
macro_rules! services_list_text {
    () => {
        concat!($crate::service_hints::services_prefix!(), " list")
    };
}

/// `rocm services list --all`.
macro_rules! services_list_all_text {
    () => {
        concat!($crate::service_hints::services_prefix!(), " list --all")
    };
}

/// `rocm services logs <service-id>`.
macro_rules! services_logs_placeholder_text {
    () => {
        concat!(
            $crate::service_hints::services_prefix!(),
            " logs ",
            $crate::service_hints::service_id_placeholder!()
        )
    };
}

pub(crate) use {
    service_id_placeholder, services_list_all_text, services_list_text,
    services_logs_placeholder_text, services_prefix,
};

/// What a hint prints where it stands for any service rather than one.
pub const SERVICE_ID_PLACEHOLDER: &str = service_id_placeholder!();

/// The service a hint names: one service by id, or any service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceRef<'a> {
    /// One service. Its id is quoted so it is one shell word.
    Named(&'a str),
    /// Any service: [`SERVICE_ID_PLACEHOLDER`], printed bare so the user sees
    /// the slot to fill rather than a quoted literal.
    Placeholder,
}

impl<'a> From<&'a str> for ServiceRef<'a> {
    fn from(service_id: &'a str) -> Self {
        Self::Named(service_id)
    }
}

impl<'a> From<&'a String> for ServiceRef<'a> {
    fn from(service_id: &'a String) -> Self {
        Self::Named(service_id)
    }
}

impl ServiceRef<'_> {
    fn word(self) -> String {
        match self {
            Self::Named(service_id) => posix_shell_quote(service_id),
            Self::Placeholder => SERVICE_ID_PLACEHOLDER.to_owned(),
        }
    }
}

/// How much of the record store `rocm services prune` is advised to sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneHint {
    /// `rocm services prune`, naming the command without choosing a mode.
    Plain,
    /// `rocm services prune --dry-run`: list what it would remove.
    DryRun,
    /// `rocm services prune --yes`: remove what is old enough.
    Yes,
    /// `rocm services prune --any-age --yes`: remove the recent ones too.
    AnyAgeYes,
}

/// The directly-runnable `rocm services <action> <id> --yes` hint.
///
/// `action` is typically `"stop"` or `"restart"`, but any `rocm services`
/// subcommand name that takes `--yes` works, e.g. `"remove"`.
pub fn service_action_hint<'a>(action: &str, service: impl Into<ServiceRef<'a>>) -> String {
    format!(
        concat!(services_prefix!(), " {} {} --yes"),
        action,
        service.into().word()
    )
}

/// The directly-runnable `rocm services stop <id> --yes` hint.
pub fn service_stop_hint<'a>(service: impl Into<ServiceRef<'a>>) -> String {
    service_action_hint("stop", service)
}

/// The directly-runnable `rocm services remove <id> --force --yes` hint.
///
/// It is the removal that goes ahead for a record whose recorded processes
/// cannot be queried.
pub fn service_forced_remove_hint(service_id: &str) -> String {
    format!(
        concat!(services_prefix!(), " remove {} --force --yes"),
        posix_shell_quote(service_id)
    )
}

/// The directly-runnable `rocm services logs <id>` hint.
///
/// `rocm logs --service <id>` ([`service_logs_hint`]) is the top-level spelling
/// of the same read; a message names whichever spelling it already used.
pub fn services_logs_hint<'a>(service: impl Into<ServiceRef<'a>>) -> String {
    format!(
        concat!(services_prefix!(), " logs {}"),
        service.into().word()
    )
}

/// The directly-runnable `rocm logs --service <id>` hint.
///
/// It prints a local managed service's own log, for a message that sends the
/// user there to see why the server exited.
pub fn service_logs_hint(service_id: &str) -> String {
    format!("rocm logs --service {}", posix_shell_quote(service_id))
}

/// The directly-runnable `rocm logs --service <id> --follow` hint, which keeps
/// printing a local managed service's log as it grows.
pub fn service_logs_follow_hint(service_id: &str) -> String {
    // Spelled out rather than built on `service_logs_hint`, so the advised-command
    // contract test reads `--follow` too.
    format!(
        "rocm logs --service {} --follow",
        posix_shell_quote(service_id)
    )
}

/// `rocm services`, which lists the running local servers.
pub fn services_overview_hint() -> String {
    services_prefix!().to_owned()
}

/// `rocm services list`.
pub fn services_list_hint() -> String {
    services_list_text!().to_owned()
}

/// `rocm services list --all`, which also lists the failed, stopped and old
/// records a plain `list` hides.
pub fn services_list_all_hint() -> String {
    services_list_all_text!().to_owned()
}

/// The `rocm services prune` hint for `mode`.
pub fn services_prune_hint(mode: PruneHint) -> String {
    match mode {
        PruneHint::Plain => concat!(services_prefix!(), " prune"),
        PruneHint::DryRun => concat!(services_prefix!(), " prune --dry-run"),
        PruneHint::Yes => concat!(services_prefix!(), " prune --yes"),
        PruneHint::AnyAgeYes => {
            concat!(services_prefix!(), " prune --any-age --yes")
        }
    }
    .to_owned()
}

/// The `<remote_cli> services list` command that lists a remote machine's
/// services.
///
/// `remote_cli` is that machine's own `rocm` binary name, whatever the remote
/// session recorded. It is not quoted: it is the command word itself, which
/// [`posix_shell_quote`] does not cover (see its note on `=`).
pub fn remote_services_list_hint(remote_cli: &str) -> String {
    format!("{remote_cli} services list")
}

/// The directly-runnable `<remote_cli> services stop <id> --yes` hint for a
/// service on a remote machine.
///
/// `service_id` is quoted here, so the same line is both the human-readable
/// hint and the command a transport's `exec` hands to the remote shell; callers
/// pass it unquoted. `remote_cli` is not quoted, as in
/// [`remote_services_list_hint`].
pub fn remote_service_stop_hint(remote_cli: &str, service_id: &str) -> String {
    format!(
        "{remote_cli} services stop {} --yes",
        posix_shell_quote(service_id)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_service_is_quoted_and_the_placeholder_is_not() {
        assert_eq!(
            service_stop_hint("vllm-qwen-8000"),
            "rocm services stop vllm-qwen-8000 --yes"
        );
        assert_eq!(
            service_stop_hint("odd id's"),
            "rocm services stop 'odd id'\\''s' --yes"
        );
        assert_eq!(
            service_stop_hint(ServiceRef::Placeholder),
            "rocm services stop <service-id> --yes"
        );
        assert_eq!(
            service_action_hint("restart", ServiceRef::Placeholder),
            "rocm services restart <service-id> --yes"
        );
        assert_eq!(services_logs_hint("odd id"), "rocm services logs 'odd id'");
        assert_eq!(
            services_logs_hint(ServiceRef::Placeholder),
            services_logs_placeholder_text!()
        );
    }

    #[test]
    fn the_listing_and_prune_hints_are_the_commands_they_name() {
        assert_eq!(services_overview_hint(), "rocm services");
        assert_eq!(services_list_hint(), "rocm services list");
        assert_eq!(services_list_all_hint(), "rocm services list --all");
        assert_eq!(services_prune_hint(PruneHint::Plain), "rocm services prune");
        assert_eq!(
            services_prune_hint(PruneHint::DryRun),
            "rocm services prune --dry-run"
        );
        assert_eq!(
            services_prune_hint(PruneHint::Yes),
            "rocm services prune --yes"
        );
        assert_eq!(
            services_prune_hint(PruneHint::AnyAgeYes),
            "rocm services prune --any-age --yes"
        );
        assert_eq!(
            remote_services_list_hint("rocm-remote"),
            "rocm-remote services list"
        );
    }
}
