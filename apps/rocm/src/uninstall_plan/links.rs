// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Entries spelled through a planned link, which stop resolving once the link is
//! unlinked: where the review recorded one really is (`recorded_location`), and
//! setting one aside from the plan (`leave_entries_behind_planned_links`).
//! `uninstall_plan.rs` calls the second from `finish_actions`, and `uninstall.rs`
//! reads the first to report what became of the entry.

use std::path::PathBuf;

use super::{PlannedAs, UninstallPlan, UninstallPlanEntry};

/// Where `entry` really is, as the review recorded it: the folder's own
/// resolved location, or for a link or file the resolved folder holding it with
/// its name. `None` where the review recorded none. The one place both the
/// review (`leave_entries_behind_planned_links`) and the run
/// (`recorded_place` in `uninstall.rs`) read it from. Unlike the private
/// `real_location` the size measurement uses, which gives a link none because a
/// link is never walked, this one names where a link itself is, since an entry
/// cut off by an earlier link can be a link too.
pub(crate) fn recorded_location(entry: &UninstallPlanEntry) -> Option<PathBuf> {
    match &entry.planned {
        PlannedAs::Dir(real) => Some(real.clone()),
        PlannedAs::Link {
            parent: Some(parent),
        }
        | PlannedAs::File {
            parent: Some(parent),
        } => Some(parent.join(entry.path.file_name()?)),
        _ => None,
    }
}

/// Take every entry that is spelled through another planned entry that is a
/// link out of the plan, and say what becomes of it: in `skipped` where it stays
/// in place, or in `warnings` where a folder the plan removes takes it along.
///
/// Removal unlinks a link and never follows it (`remove_path`), and a path
/// spelled through a link stops naming anything once the link is gone: a cache
/// at `~/.rocm/cache` cannot be reached after `~/.rocm`, a link to another disk,
/// is unlinked. The link goes first because `finish_actions` sorts the actions
/// by the path as spelled, and `execute_plan` takes them in that order (the
/// installed binaries last). Listing
/// it would promise a removal that cannot happen on that path, and
/// `execute_plan` in `uninstall.rs` would have nothing left to remove. What
/// becomes of it then depends on where it really is: inside a folder the plan
/// removes by its real location, such as a data folder set to the link's
/// target, it is removed with that folder, and the review says so under
/// `Please review:`, since it is a removal; otherwise it stays where it really
/// is, and `Left alone:` says where.
///
/// Judged on the spelling, which is what stops resolving, so an entry reached
/// another way is not set aside: a `..` that leaves the link's prefix, as in
/// `x/../.rocm/cache` (not folded, see [`entry_path`](super::entry_path)), a second link that names
/// the planned one, a `./` against another spelling of the same path, and on
/// Windows a difference of case. Whether such an entry survives follows the same
/// order: one that sorts after the link is cut off when the link goes, and
/// `execute_plan` reports it as left in place where it is still on disk; one
/// that sorts before the link is removed through the link, as it would be
/// without this pass.
pub(super) fn leave_entries_behind_planned_links(plan: &mut UninstallPlan) {
    let links: Vec<PathBuf> = plan
        .actions
        .iter()
        .filter(|entry| matches!(entry.planned, PlannedAs::Link { .. }))
        .map(|entry| entry.path.clone())
        .collect();
    if links.is_empty() {
        return;
    }
    // The outermost link the entry is spelled through, which is the one that
    // goes first and is itself left alone by nothing: a link nested in another
    // is cut off by that one.
    let behind_link = |entry: &UninstallPlanEntry| {
        links
            .iter()
            .filter(|link| entry.path != **link && entry.path.starts_with(link))
            .min_by_key(|link| link.components().count())
    };
    // The folders the plan removes at their real location, which take whatever
    // lies inside them: those not themselves cut off by a link.
    let holders: Vec<(&'static str, PathBuf)> = plan
        .actions
        .iter()
        .filter(|entry| behind_link(entry).is_none())
        .filter_map(|entry| match &entry.planned {
            PlannedAs::Dir(real) => Some((entry.kind, real.clone())),
            _ => None,
        })
        .collect();
    for entry in std::mem::take(&mut plan.actions) {
        let Some(link) = behind_link(&entry) else {
            plan.actions.push(entry);
            continue;
        };
        let real = recorded_location(&entry);
        let holder = real
            .as_ref()
            .and_then(|real| holders.iter().find(|(_, held)| real.starts_with(held)));
        let really = real.as_ref().map_or_else(String::new, |real| {
            format!(" (really at {})", real.display())
        });
        match holder {
            Some((kind, held)) => plan.warnings.push(format!(
                "{} {} is behind the link {}, which is removed without being followed, so it is \
                 not removed by that path; it goes with the {kind} folder {}, which holds \
                 it{really}",
                entry.kind,
                entry.path.display(),
                link.display(),
                held.display()
            )),
            None => plan.skipped.push(format!(
                "{} {} is behind the link {}, which is removed without being followed, so it is \
                 left in place{really}; delete it yourself if you no longer need it",
                entry.kind,
                entry.path.display(),
                link.display()
            )),
        }
    }
}
