// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Refuse a new copy of a helper function, and a new function that reuses the
//! name of a public helper in a shared crate.
//!
//! A helper copied into a second file keeps its old behavior when the original
//! is fixed, so the callers of the copy do not get the fix. Prose asks for a
//! search before a helper is added (AGENTS.md section 6); this check is what
//! notices when the copy was made anyway.
//!
//! # What is compared
//!
//! Free functions in the production code under `apps/`, `crates/` and
//! `engines/`, build scripts included: the files
//! [`module_size::visit_production_files`] hands over that are under those trees,
//! which leaves out every file the size check treats as test-only (a module
//! declared under `#[cfg(test)]`, such as `test_support` or a proptest file). A
//! function is skipped when it, or a `mod` around it, is test-gated by the same
//! rules the size check uses. A function whose body spans fewer than
//! [`MIN_BODY_LINES`] lines, the lines of the opening and closing braces
//! included, is skipped, so accessors and one-line wrappers are not reported.
//!
//! Methods and functions nested in another function are not compared: matching
//! a method means telling the types it belongs to apart, which this check does
//! not do. The search before adding a helper (AGENTS.md section 6) and review
//! cover them.
//!
//! Not seen at all: methods, nested functions, functions under
//! [`MIN_BODY_LINES`], copies inside one file, a copy whose parameter names or
//! types or body differ (a near-copy), and every file outside `apps/`,
//! `crates/` and `engines/`. The same search and review cover those.
//!
//! # The two rules
//!
//! * `clone`: free functions in different files whose normalized tokens are
//!   identical. Normalizing leaves out the name in the declaration, the
//!   visibility, the function's own attributes, plain comments, and the layout of
//!   the source outside macro calls (inside one the spacing of tokens is kept). It
//!   keeps the signature, parameter attributes included, and the body, with any
//!   doc comment in it, so a copy with renamed parameters, a changed body or a
//!   recursive call to its own name is not a clone.
//! * `shadow`: a function in a crate other than `rocm-core` and
//!   `rocm-engine-protocol` with the name of a function declared with a bare
//!   `pub` (not `pub(crate)` and the like) in one of those two. A shadow whose
//!   signature and body equal the shared function's are reported as a clone
//!   instead, once.
//!
//! # The baseline
//!
//! Groups that exist today are listed in `duplicate-helpers.toml` at the
//! repository root, each with a reason. The check fails on a group that is not
//! listed, on a listed group that no longer exists, and on an entry without a
//! reason. There is no bless flag: adding an entry is a reviewed edit to that
//! file. Most entries that exist today are debt waiting to be merged, and one
//! that cannot be merged says why in its reason; a new entry should meet the bar
//! of a copy that has to stay, with its comment and a test holding it equal to
//! its original (AGENTS.md section 6).
//!
//! A group is identified by its kind, name and the set of files it spans, and
//! counted: two groups of one identity (same-named functions in two inline
//! modules, or under two `cfg`s, in the same files) need two entries, which are
//! written out in full and may look alike. A group that moves, gains or loses a
//! file or is renamed is a new group and its old entry is stale. The failure pairs
//! the two (same kind and name with a file in common, or same kind and files with
//! one stale entry of them) and says to edit the old entry in place, keeping its
//! reason. Where the group now spans more files than the entry, a copy was added,
//! and a reason covers only the copies it was written for: that entry is printed
//! with an empty reason, which the check refuses, so a reason has to be written.
//! The check cannot tell whether it covers the added copy, because it never sees
//! the old entry once the file is edited; review reads it. A group with no more
//! files than its entry is treated as a move, even if some of its files are new.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;

use anyhow::{Context, Result, bail};
use proc_macro2::TokenTree;
use quote::ToTokens;
use serde::Deserialize;
use syn::spanned::Spanned;
use syn::{Item, ItemFn, Visibility};

use crate::module_size::{attrs_are_test_gated, item_attrs, visit_production_files};

/// The reviewed list of existing groups, relative to the repository root.
const BASELINE_FILE: &str = "duplicate-helpers.toml";

/// The trees whose production code is compared.
const COMPARED_TREES: &[&str] = &["apps/", "crates/", "engines/"];

/// A function whose body spans fewer lines than this is never reported. The
/// span runs from the line of the opening brace to the line of the closing one,
/// both included (`helper_of`).
const MIN_BODY_LINES: usize = 5;

/// The crates whose public helpers the other crates reuse where the layering
/// rules allow the dependency. `rocm-dash-tui` may not depend on `rocm-core`
/// (`xtask/src/crate_edges.rs`), so it cannot reuse a helper moved there.
const SHARED_CRATES: &[&str] = &["crates/rocm-core/", "crates/rocm-engine-protocol/"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Kind {
    Clone,
    Shadow,
}

impl Kind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Clone => "clone",
            Self::Shadow => "shadow",
        }
    }
}

/// One free function found in production code.
#[derive(Debug)]
struct Helper {
    name: String,
    file: String,
    body_lines: usize,
    public: bool,
    /// The function's tokens with its name, visibility and attributes removed.
    shape: String,
}

/// Functions that are the same helper, or one helper and the functions that
/// reuse its name: the files they span, in sorted order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Group {
    kind: Kind,
    name: String,
    locations: Vec<String>,
}

impl Group {
    /// The `duplicate-helpers.toml` entry that would list this group, with
    /// `reason` (empty where the reviewer has to write one).
    fn entry_text(&self, reason: &str) -> String {
        let mut text = format!(
            "[[group]]\nkind = \"{}\"\nname = {}\nlocations = [\n",
            self.kind.as_str(),
            toml_string(&self.name)
        );
        for location in &self.locations {
            let _ = writeln!(text, "  {},", toml_string(location));
        }
        let _ = writeln!(text, "]\nreason = {}", toml_string(reason));
        text
    }

    /// The group for a person: a shadow marks the files that are in a shared
    /// crate, where the `pub` function it shadows lives.
    fn describe(&self) -> String {
        let locations: Vec<String> = self
            .locations
            .iter()
            .map(|location| {
                if self.kind == Kind::Shadow && in_shared_crate(location) {
                    format!("{location} (shared)")
                } else {
                    location.clone()
                }
            })
            .collect();
        format!(
            "{} `{}` in:\n    {}",
            self.kind.as_str(),
            self.name,
            locations.join("\n    ")
        )
    }
}

/// `value` as a TOML basic string: the quote and the backslash are escaped, and
/// so is every control character (Unicode category Cc). That covers each
/// character TOML forbids in a basic string (U+0000 to U+0008, U+000A to U+001F
/// and U+007F) and also the tab and U+0080 to U+009F, which it allows.
fn toml_string(value: &str) -> String {
    let mut out = String::from("\"");
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control.is_control() => {
                let _ = write!(out, "\\u{:04X}", u32::from(control));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// One entry of the baseline file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    kind: Kind,
    name: String,
    locations: Vec<String>,
    reason: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Baseline {
    #[serde(default)]
    group: Vec<Entry>,
}

/// What one run found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Outcome {
    /// Functions whose body spans at least [`MIN_BODY_LINES`] lines, the ones compared.
    compared: usize,
    files: usize,
    listed: usize,
    new_groups: Vec<Group>,
    stale: Vec<Group>,
    /// New groups that are a listed group after a move, a merge of some of its
    /// copies, a rename or the addition of a copy, each with the listed group's
    /// reason.
    successors: Vec<Successor>,
}

/// A listed group that changed: its entry is edited, and its reason stays unless
/// the group gained a file (`added`), when the reason has to be written again.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Successor {
    old: Group,
    new: Group,
    reason: String,
}

impl Successor {
    /// The files the new group has that the entry did not list, where the group
    /// now spans more files than its entry: a function was added to it, which is a
    /// new copy and not a move, a merge or a rename.
    fn added(&self) -> Option<Vec<&String>> {
        (self.new.locations.len() > self.old.locations.len()).then(|| {
            self.new
                .locations
                .iter()
                .filter(|file| !self.old.locations.contains(file))
                .collect()
        })
    }
}

/// What an entry has to say for a group of this kind to stay, as the failure
/// states it. A shadow's body differs from the shared function's, so no test can
/// hold it equal: its reason says how the job differs.
const fn keep_bar(kind: Kind) -> &'static str {
    match kind {
        Kind::Clone => {
            "a copy that cannot be merged, with a comment saying so and a test holding it \
             equal to its original (AGENTS.md section 6)"
        }
        Kind::Shadow => {
            "a function that does a different job from the shared one, which the reason names"
        }
    }
}

/// [`keep_bar`] for the kinds among `kinds`, each named only where both are there.
fn keep_bars(kinds: &[Kind]) -> String {
    match (kinds.contains(&Kind::Clone), kinds.contains(&Kind::Shadow)) {
        (true, true) => format!(
            "for a clone, {}; for a shadow, {}",
            keep_bar(Kind::Clone),
            keep_bar(Kind::Shadow)
        ),
        (false, true) => keep_bar(Kind::Shadow).to_owned(),
        _ => keep_bar(Kind::Clone).to_owned(),
    }
}

/// `cargo xtask check-duplicate-helpers`: fail, naming every location, if a
/// group of duplicated helpers is not in the baseline or the baseline lists one
/// that is gone.
pub fn run() -> Result<()> {
    let mut helpers = Vec::new();
    let mut files = 0;
    let root = visit_production_files(|file, parsed| {
        if is_compared(file) {
            helpers.extend(helpers_of_file(file, parsed)?);
            files += 1;
        }
        Ok(())
    })?;
    let baseline_path = root.join(BASELINE_FILE);
    let baseline = fs::read_to_string(&baseline_path)
        .with_context(|| format!("failed to read {}", baseline_path.display()))?;
    verdict(&evaluate_helpers(helpers, files, &baseline)?)
}

/// Whether a root-relative `/` path is in a tree this check compares.
fn is_compared(file: &str) -> bool {
    COMPARED_TREES.iter().any(|tree| file.starts_with(tree))
}

/// The whole check on `sources` (root-relative path and text) and the baseline
/// file's text, so a test can feed it a tree of its own.
#[cfg(test)]
fn evaluate(sources: &[(String, String)], baseline: &str) -> Result<Outcome> {
    let mut helpers = Vec::new();
    for (file, text) in sources {
        helpers.extend(helpers_in(file, text)?);
    }
    evaluate_helpers(helpers, sources.len(), baseline)
}

/// The check on the helpers found in `files` source files, and the baseline
/// file's text.
fn evaluate_helpers(helpers: Vec<Helper>, files: usize, baseline: &str) -> Result<Outcome> {
    if files == 0 {
        bail!("found no source files to compare; the module walk is broken, not the tree");
    }
    let listed = parse_baseline(baseline)?;
    let found = count_groups(detect(&helpers, MIN_BODY_LINES));
    let listed_counts = count_groups(listed.iter().map(|(group, _)| group.clone()).collect());
    let new_groups = surplus(&found, &listed_counts);
    let stale = surplus(&listed_counts, &found);
    let successors = pair_successors(&new_groups, &stale, &listed);
    Ok(Outcome {
        compared: helpers
            .iter()
            .filter(|helper| helper.body_lines >= MIN_BODY_LINES)
            .count(),
        files,
        listed: listed.len(),
        new_groups,
        stale,
        successors,
    })
}

/// How many groups of each identity there are. Two functions of one name in
/// different inline modules, or under different `cfg`s, make two groups with one
/// kind, name and set of files, so a set would count them once.
fn count_groups(groups: Vec<Group>) -> BTreeMap<Group, usize> {
    let mut counts = BTreeMap::new();
    for group in groups {
        *counts.entry(group).or_insert(0) += 1;
    }
    counts
}

/// The groups `have` holds more of than `other` does, each repeated as often as
/// it exceeds it.
fn surplus(have: &BTreeMap<Group, usize>, other: &BTreeMap<Group, usize>) -> Vec<Group> {
    let mut extra = Vec::new();
    for (group, count) in have {
        let covered = other.get(group).copied().unwrap_or(0);
        extra.extend(std::iter::repeat_n(
            group.clone(),
            count.saturating_sub(covered),
        ));
    }
    extra
}

/// Pair each new group with the stale entry it most likely is: the same kind and
/// either the same name and a file in common (a move, a merge of some of the
/// copies, or a copy added) or, failing that, the same files with exactly one stale
/// entry of them
/// (a rename); among the first, the one with the most files in common, and the
/// earliest on a tie. A stale entry and a listed reason are each used at most
/// once, so two entries of one identity that both changed keep their own reasons.
fn pair_successors(
    new_groups: &[Group],
    stale: &[Group],
    listed: &[(Group, String)],
) -> Vec<Successor> {
    let mut taken = vec![false; stale.len()];
    let mut reason_used = vec![false; listed.len()];
    let mut pairs = Vec::new();
    for new in new_groups {
        let shared = |old: &Group| {
            old.locations
                .iter()
                .filter(|file| new.locations.contains(file))
                .count()
        };
        let open = |index: &usize| !taken[*index] && stale[*index].kind == new.kind;
        let by_name = (0..stale.len())
            .filter(open)
            .filter(|index| stale[*index].name == new.name && shared(&stale[*index]) > 0)
            .max_by_key(|index| (shared(&stale[*index]), std::cmp::Reverse(*index)));
        let same_files: Vec<usize> = (0..stale.len())
            .filter(open)
            .filter(|index| stale[*index].locations == new.locations)
            .collect();
        let rename = (same_files.len() == 1).then(|| same_files[0]);
        let Some(index) = by_name.or(rename) else {
            continue;
        };
        let old = &stale[index];
        let Some(reason_index) = (0..listed.len())
            .find(|position| !reason_used[*position] && listed[*position].0 == *old)
        else {
            continue;
        };
        let reason = &listed[reason_index].1;
        reason_used[reason_index] = true;
        taken[index] = true;
        pairs.push(Successor {
            old: old.clone(),
            new: new.clone(),
            reason: reason.clone(),
        });
    }
    pairs
}

fn verdict(outcome: &Outcome) -> Result<()> {
    if outcome.new_groups.is_empty() && outcome.stale.is_empty() {
        println!(
            "duplicate-helpers: {} functions whose body spans at least {MIN_BODY_LINES} lines compared across {} files; the {} listed group(s) are all current",
            outcome.compared, outcome.files, outcome.listed
        );
        return Ok(());
    }
    bail!("{}", failed_text(outcome))
}

/// The failure: new groups, listed groups that changed, and listed groups that
/// are gone, each with the edit that clears it. The printed entries come last in
/// their section so a contributor can paste them.
fn failed_text(outcome: &Outcome) -> String {
    let fresh = without_each_once(
        &outcome.new_groups,
        outcome.successors.iter().map(|s| &s.new),
    );
    let gone = without_each_once(&outcome.stale, outcome.successors.iter().map(|s| &s.old));
    let mut sections = Vec::new();
    if !fresh.is_empty() {
        sections.push(fresh_text(&fresh));
    }
    let (grown, moved): (Vec<&Successor>, Vec<&Successor>) = outcome
        .successors
        .iter()
        .partition(|successor| successor.added().is_some());
    if !grown.is_empty() {
        sections.push(grown_text(&grown));
    }
    if !moved.is_empty() {
        sections.push(changed_text(&moved));
    }
    if !gone.is_empty() {
        sections.push(gone_text(&gone));
    }
    sections.join("\n\n")
}

/// `groups` less one occurrence of each group in `paired`; groups of one identity
/// are not all removed because one of them was paired.
fn without_each_once<'a>(
    groups: &'a [Group],
    paired: impl Iterator<Item = &'a Group>,
) -> Vec<&'a Group> {
    let mut rest: Vec<&Group> = groups.iter().collect();
    for group in paired {
        if let Some(index) = rest.iter().position(|candidate| *candidate == group) {
            rest.remove(index);
        }
    }
    rest
}

fn fresh_text(groups: &[&Group]) -> String {
    let mut text = format!(
        "{} group(s) of duplicated helpers that {BASELINE_FILE} does not list:",
        groups.len()
    );
    for group in groups {
        let _ = write!(text, "\n  {}", group.describe());
    }
    if groups.iter().any(|group| group.kind == Kind::Clone) {
        text.push_str(
            "\nto fix a clone: move the helper to the lowest crate both callers may depend on, \
             normally crates/rocm-core, and call it from each place; where one copy is already \
             in a shared crate, delete the others and call that one. The group then no longer \
             exists, but a function of that name that stays elsewhere becomes a shadow of the \
             shared one if it is `pub` there.",
        );
    }
    if groups.iter().any(|group| group.kind == Kind::Shadow) {
        text.push_str(
            "\nto fix a shadow: call the shared function (marked shared above) and delete a \
             local wrapper of it, or rename whichever of the two does a different job; the \
             group then no longer exists.",
        );
    }
    let kinds: Vec<Kind> = groups.iter().map(|group| group.kind).collect();
    let _ = write!(
        text,
        "\nA group that has to stay is a reviewed entry in {BASELINE_FILE} that says why: {}. \
         Write the reason into the entry:\n",
        keep_bars(&kinds)
    );
    for group in groups {
        let _ = write!(text, "\n{}", group.entry_text(""));
    }
    text
}

/// Listed groups that gained a file. An entry's reason was written for the
/// functions it listed, so the entry is printed without one: the check refuses an
/// entry with no reason, and a reviewer reads the one written for the added copy.
/// The reason so far is shown for reference.
fn grown_text(successors: &[&Successor]) -> String {
    let mut text = format!(
        "{} listed group(s) of {BASELINE_FILE} gained a file, which is a new copy and not a \
         change to a listed one:",
        successors.len()
    );
    let mut kinds = Vec::new();
    for successor in successors {
        let Some(added) = successor.added() else {
            continue;
        };
        kinds.push(successor.new.kind);
        let added: Vec<String> = added
            .into_iter()
            .map(|file| {
                if successor.new.kind == Kind::Shadow && in_shared_crate(file) {
                    format!("{file} (shared)")
                } else {
                    file.clone()
                }
            })
            .collect();
        let _ = write!(
            text,
            "\n  {} `{}` in {} is now `{}` in {}; added: {}",
            successor.old.kind.as_str(),
            successor.old.name,
            successor.old.locations.join(", "),
            successor.new.name,
            successor.new.locations.join(", "),
            added.join(", ")
        );
    }
    if kinds.contains(&Kind::Clone) {
        text.push_str(
            "\nto fix a clone: do not add the copy; move the helper to the lowest crate both \
             callers may depend on, normally crates/rocm-core, and call it from each place.",
        );
    }
    if kinds.contains(&Kind::Shadow) {
        text.push_str(
            "\nto fix a shadow: call the shared `pub` function (in crates/rocm-core or \
             crates/rocm-engine-protocol) instead of adding a function of its name, or name the \
             added function for the different job it does.",
        );
    }
    let _ = write!(
        text,
        "\nA listed reason covers the functions it was written for, so an entry that gained a \
         file needs a new one: {}. Edit each of those entries in place so that it reads as \
         printed below and write that reason; do not add a second entry. The check refuses an \
         entry with no reason, and the reviewer reads the new one. The reason so far, for \
         reference:",
        keep_bars(&kinds)
    );
    for successor in successors {
        let _ = write!(
            text,
            "\n  `{}`: {}",
            successor.new.name,
            toml_string(&successor.reason)
        );
    }
    text.push('\n');
    for successor in successors {
        let _ = write!(text, "\n{}", successor.new.entry_text(""));
    }
    text
}

fn changed_text(successors: &[&Successor]) -> String {
    let mut text = format!(
        "{} listed group(s) of {BASELINE_FILE} changed (a helper moved, some of its copies were \
         merged, or one was renamed):",
        successors.len()
    );
    for successor in successors {
        let _ = write!(
            text,
            "\n  {} `{}` in {} is now `{}` in {}",
            successor.old.kind.as_str(),
            successor.old.name,
            successor.old.locations.join(", "),
            successor.new.name,
            successor.new.locations.join(", ")
        );
    }
    text.push_str(
        "\nedit each of those entries in place so that it reads as printed below, keep its \
         reason and check that the reason is still true of the new files; do not add a second \
         entry:\n",
    );
    for successor in successors {
        let _ = write!(text, "\n{}", successor.new.entry_text(&successor.reason));
    }
    text
}

fn gone_text(groups: &[&Group]) -> String {
    let mut text = format!(
        "{} entry(ies) in {BASELINE_FILE} match no group in the tree, so their copies are \
         merged, gone, or no longer match (if one copy was edited alone, the others still have \
         the old behavior): delete each entry:",
        groups.len()
    );
    for group in groups {
        let _ = write!(text, "\n  {}", group.describe());
    }
    text
}

/// The baseline's entries as groups, each with its reason. A malformed file and
/// an entry without a reason or with fewer than two locations are errors. The
/// same entry may stand more than once, once for each group of that identity;
/// `evaluate_helpers` reports an entry the tree has fewer groups for as stale.
fn parse_baseline(text: &str) -> Result<Vec<(Group, String)>> {
    let baseline: Baseline =
        toml::from_str(text).with_context(|| format!("{BASELINE_FILE} is malformed"))?;
    let mut entries = Vec::new();
    for entry in baseline.group {
        let what = format!("{BASELINE_FILE}: {} `{}`", entry.kind.as_str(), entry.name);
        if entry.name.trim().is_empty() {
            bail!("{BASELINE_FILE}: an entry has an empty name");
        }
        if entry.reason.trim().is_empty() {
            bail!("{what} has no reason; say why the group is listed");
        }
        let mut locations = entry.locations;
        locations.sort();
        locations.dedup();
        if locations.len() < 2 {
            bail!("{what} lists fewer than two files");
        }
        let group = Group {
            kind: entry.kind,
            name: entry.name,
            locations,
        };
        entries.push((group, entry.reason));
    }
    Ok(entries)
}

/// Every free function in one file's production code. A file `syn` cannot parse
/// is an error, never skipped.
#[cfg(test)]
fn helpers_in(file: &str, source: &str) -> Result<Vec<Helper>> {
    let parsed = syn::parse_file(source)
        .map_err(|e| anyhow::anyhow!("{e} (line {})", e.span().start().line))
        .with_context(|| format!("failed to parse {file}"))?;
    helpers_of_file(file, &parsed)
}

/// Every free function in the production code of one parsed file.
fn helpers_of_file(file: &str, parsed: &syn::File) -> Result<Vec<Helper>> {
    let mut found = Vec::new();
    if !attrs_are_test_gated(&parsed.attrs)? {
        collect_functions(file, &parsed.items, &mut found)?;
    }
    Ok(found)
}

fn collect_functions(file: &str, items: &[Item], found: &mut Vec<Helper>) -> Result<()> {
    for item in items {
        if attrs_are_test_gated(item_attrs(item))? {
            continue;
        }
        match item {
            Item::Fn(function) => found.push(helper_of(file, function)),
            Item::Mod(module) => {
                if let Some((_, inner)) = &module.content {
                    collect_functions(file, inner, found)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn helper_of(file: &str, function: &ItemFn) -> Helper {
    let body = function.block.span();
    Helper {
        name: function.sig.ident.to_string(),
        file: file.to_owned(),
        body_lines: body.end().line - body.start().line + 1,
        public: matches!(function.vis, Visibility::Public(_)),
        shape: shape_of(function),
    }
}

/// The signature's tokens with the function's name left out, then the body's:
/// what two copies of a helper have in common, whatever they are called, whether
/// they are `pub`, and however the source was laid out outside macro calls.
fn shape_of(function: &ItemFn) -> String {
    let mut shape = String::new();
    let mut declaration_seen = false;
    let mut skip_name = false;
    for token in function.sig.to_token_stream() {
        if skip_name {
            skip_name = false;
            continue;
        }
        if !declaration_seen && matches!(&token, TokenTree::Ident(ident) if ident == "fn") {
            declaration_seen = true;
            skip_name = true;
        }
        shape.push_str(&token.to_string());
        shape.push(' ');
    }
    shape.push_str(&function.block.to_token_stream().to_string());
    shape
}

fn in_shared_crate(file: &str) -> bool {
    SHARED_CRATES.iter().any(|krate| file.starts_with(krate))
}

/// The groups among `helpers` whose bodies span at least `min_body_lines` lines.
fn detect(helpers: &[Helper], min_body_lines: usize) -> Vec<Group> {
    let sized: Vec<&Helper> = helpers
        .iter()
        .filter(|helper| helper.body_lines >= min_body_lines)
        .collect();
    let mut groups = clones(&sized);
    groups.extend(shadows(&sized));
    groups
}

fn clones(sized: &[&Helper]) -> Vec<Group> {
    let mut by_shape: BTreeMap<&str, Vec<&Helper>> = BTreeMap::new();
    for helper in sized {
        by_shape.entry(&helper.shape).or_default().push(helper);
    }
    by_shape
        .values()
        .filter_map(|members| {
            let locations = files_of(members);
            (locations.len() >= 2).then(|| Group {
                kind: Kind::Clone,
                name: names_of(members),
                locations,
            })
        })
        .collect()
}

/// One group for each name of a `pub` function in a shared crate that a function
/// outside the shared crates reuses without matching any of that name's shared
/// definitions. The group lists every shared definition of the name, including one
/// that a different file copies, which `clones` reports as a group of its own.
fn shadows(sized: &[&Helper]) -> Vec<Group> {
    let mut shared: BTreeMap<&str, Vec<&Helper>> = BTreeMap::new();
    for helper in sized {
        if helper.public && in_shared_crate(&helper.file) {
            shared.entry(&helper.name).or_default().push(helper);
        }
    }
    let mut groups = Vec::new();
    for (name, homes) in shared {
        let shadowing: Vec<&Helper> = sized
            .iter()
            .copied()
            .filter(|helper| {
                helper.name == name
                    && !in_shared_crate(&helper.file)
                    && !homes.iter().any(|home| home.shape == helper.shape)
            })
            .collect();
        if shadowing.is_empty() {
            continue;
        }
        let members: Vec<&Helper> = homes.into_iter().chain(shadowing).collect();
        groups.push(Group {
            kind: Kind::Shadow,
            name: name.to_owned(),
            locations: files_of(&members),
        });
    }
    groups
}

fn files_of(members: &[&Helper]) -> Vec<String> {
    let files: BTreeSet<&str> = members.iter().map(|helper| helper.file.as_str()).collect();
    files.into_iter().map(str::to_owned).collect()
}

fn names_of(members: &[&Helper]) -> String {
    let names: BTreeSet<&str> = members.iter().map(|helper| helper.name.as_str()).collect();
    names.into_iter().collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORE: &str = "crates/rocm-core/src/lib.rs";
    const CLI_A: &str = "apps/rocm/src/a.rs";
    const CLI_B: &str = "apps/rocm/src/b.rs";

    /// A free function with `statements` lines in its body, plus the lines that
    /// open and close it. `variant` changes the body, so two functions with
    /// different variants are not clones.
    fn function(visibility: &str, name: &str, statements: usize, variant: u32) -> String {
        let mut body = String::new();
        for i in 0..statements {
            let _ = writeln!(body, "    let v{i} = value + {};", i as u32 + variant);
        }
        format!("{visibility}fn {name}(value: u32) -> u32 {{\n{body}    value\n}}\n")
    }

    /// A function long enough to be compared.
    fn long(name: &str) -> String {
        function("", name, MIN_BODY_LINES, 0)
    }

    fn files(sources: &[(&str, String)]) -> Vec<(String, String)> {
        sources
            .iter()
            .map(|(file, text)| ((*file).to_owned(), text.clone()))
            .collect()
    }

    fn found(sources: &[(&str, String)], baseline: &str) -> Outcome {
        evaluate(&files(sources), baseline).expect("the check runs")
    }

    fn group(kind: Kind, name: &str, locations: &[&str]) -> Group {
        Group {
            kind,
            name: name.to_owned(),
            locations: locations.iter().map(|l| (*l).to_owned()).collect(),
        }
    }

    fn listing(kind: &str, name: &str, locations: &[&str], reason: &str) -> String {
        let quoted: Vec<String> = locations.iter().map(|l| format!("{l:?}")).collect();
        format!(
            "[[group]]\nkind = \"{kind}\"\nname = \"{name}\"\nlocations = [{}]\nreason = {reason:?}\n",
            quoted.join(", ")
        )
    }

    // --- what is refused ----------------------------------------------------

    #[test]
    fn a_helper_copied_into_a_second_file_is_refused() {
        let outcome = found(&[(CLI_A, long("helper")), (CLI_B, long("helper"))], "");
        assert_eq!(
            outcome.new_groups,
            [group(Kind::Clone, "helper", &[CLI_A, CLI_B])]
        );
        let error = verdict(&outcome).expect_err("a new clone fails the check");
        let text = error.to_string();
        assert!(
            text.contains(&format!("in:\n    {CLI_A}\n    {CLI_B}")),
            "the failure lists every location: {text}"
        );
    }

    #[test]
    fn a_copy_is_found_whatever_its_name_visibility_comments_or_layout() {
        let first = "fn helper(value: u32) -> u32 {\n    let a = value + 1;\n    a * 2\n}\n";
        let second = "// a comment\n#[inline]\npub(crate) fn other_name( value : u32 ) -> u32 { let a = value+1; a*2 }\n";
        let mut helpers = helpers_in(CLI_A, first).expect("parses");
        helpers.extend(helpers_in(CLI_B, second).expect("parses"));
        assert_eq!(
            detect(&helpers, 1),
            [group(Kind::Clone, "helper, other_name", &[CLI_A, CLI_B])]
        );
    }

    #[test]
    fn a_copy_with_a_changed_body_is_not_a_clone() {
        let outcome = found(
            &[
                (CLI_A, function("", "helper", MIN_BODY_LINES, 0)),
                (CLI_B, function("", "helper", MIN_BODY_LINES, 1)),
            ],
            "",
        );
        assert!(outcome.new_groups.is_empty());
    }

    #[test]
    fn a_function_with_the_name_of_a_public_shared_one_is_refused() {
        let shared = function("pub ", "helper", MIN_BODY_LINES, 0);
        let other = function("", "helper", MIN_BODY_LINES, 7);
        let outcome = found(&[(CORE, shared), (CLI_A, other)], "");
        assert_eq!(
            outcome.new_groups,
            [group(Kind::Shadow, "helper", &[CLI_A, CORE])]
        );
    }

    #[test]
    fn a_private_shared_function_or_one_from_a_shared_crate_is_not_shadowed() {
        let private = function("pub(crate) ", "helper", MIN_BODY_LINES, 0);
        let other = function("", "helper", MIN_BODY_LINES, 7);
        let outcome = found(&[(CORE, private), (CLI_A, other.clone())], "");
        assert!(outcome.new_groups.is_empty(), "pub(crate) is not shared");

        let protocol = "crates/rocm-engine-protocol/src/lib.rs";
        let public = function("pub ", "helper", MIN_BODY_LINES, 0);
        let outcome = found(&[(CORE, public), (protocol, other)], "");
        assert!(
            outcome.new_groups.is_empty(),
            "a function in a shared crate does not shadow another shared one"
        );
    }

    #[test]
    fn a_shadow_with_the_shared_body_is_reported_once_as_a_clone() {
        let shared = function("pub ", "helper", MIN_BODY_LINES, 0);
        let outcome = found(&[(CORE, shared), (CLI_A, long("helper"))], "");
        assert_eq!(
            outcome.new_groups,
            [group(Kind::Clone, "helper", &[CLI_A, CORE])]
        );
    }

    #[test]
    fn a_shadow_group_lists_every_shared_definition_even_one_that_another_file_copies() {
        let protocol = "crates/rocm-engine-protocol/src/lib.rs";
        let outcome = found(
            &[
                (CORE, function("pub ", "helper", MIN_BODY_LINES, 0)),
                (protocol, function("pub ", "helper", MIN_BODY_LINES, 3)),
                (CLI_A, function("", "helper", MIN_BODY_LINES, 0)),
                (CLI_B, function("", "helper", MIN_BODY_LINES, 7)),
            ],
            "",
        );
        assert_eq!(
            outcome.new_groups,
            [
                group(Kind::Clone, "helper", &[CLI_A, CORE]),
                group(Kind::Shadow, "helper", &[CLI_B, CORE, protocol]),
            ],
            "the copy of the first definition is its own clone group, and the shadow still \
             names both definitions"
        );
    }

    // --- what is not counted ------------------------------------------------

    #[test]
    fn the_line_floor_is_five_lines_with_the_braces_counted() {
        assert_eq!(MIN_BODY_LINES, 5, "the docs and the help say five");
        let four = function("", "helper", 1, 0);
        let five = function("", "helper", 2, 0);
        assert_eq!(helpers_in(CLI_A, &four).expect("parses")[0].body_lines, 4);
        assert_eq!(helpers_in(CLI_A, &five).expect("parses")[0].body_lines, 5);
        let outcome = found(&[(CLI_A, four.clone()), (CLI_B, four)], "");
        assert!(outcome.new_groups.is_empty(), "four lines are not compared");
        let outcome = found(&[(CLI_A, five.clone()), (CLI_B, five)], "");
        assert_eq!(outcome.new_groups.len(), 1, "five lines are compared");
    }

    #[test]
    fn a_public_function_of_the_protocol_crate_is_shadowed_too() {
        let protocol = "crates/rocm-engine-protocol/src/lib.rs";
        let shared = function("pub ", "helper", MIN_BODY_LINES, 0);
        let other = function("", "helper", MIN_BODY_LINES, 7);
        let outcome = found(&[(protocol, shared), (CLI_A, other)], "");
        assert_eq!(
            outcome.new_groups,
            [group(Kind::Shadow, "helper", &[CLI_A, protocol])]
        );
    }

    #[test]
    fn short_helpers_methods_and_nested_functions_are_not_compared() {
        let short = function("", "helper", 0, 0);
        assert!(helpers_in(CLI_A, &short).expect("parses")[0].body_lines < MIN_BODY_LINES);
        let outcome = found(&[(CLI_A, short.clone()), (CLI_B, short)], "");
        assert!(outcome.new_groups.is_empty(), "below the line floor");

        let method = format!(
            "struct S;\nimpl S {{\n{}}}\n",
            function("    pub ", "helper", MIN_BODY_LINES, 0)
        );
        let outcome = found(&[(CLI_A, method.clone()), (CLI_B, method)], "");
        assert!(outcome.new_groups.is_empty(), "methods are not compared");

        // The two enclosing functions differ (`marker`), so only the nested
        // copy could make a group.
        let nested = |marker: u32| {
            format!(
                "fn outer() -> u32 {{\n    let marker = {marker};\n{}    marker\n}}\n",
                function("    ", "helper", MIN_BODY_LINES, 0)
            )
        };
        let outcome = found(&[(CLI_A, nested(1)), (CLI_B, nested(2))], "");
        assert!(
            outcome.new_groups.is_empty(),
            "nested functions are not compared"
        );
    }

    #[test]
    fn test_gated_functions_are_not_compared() {
        let gated = [
            format!("#[cfg(test)]\nmod tests {{\n{}}}\n", long("helper")),
            format!(
                "#[cfg(all(test, unix))]\nmod tests {{\n{}}}\n",
                long("helper")
            ),
            format!("#[test]\n{}", long("helper")),
            format!("#[cfg(test)]\n{}", long("helper")),
            format!("#![cfg(test)]\n{}", long("helper")),
        ];
        for text in gated {
            let outcome = found(&[(CLI_A, text.clone()), (CLI_B, text.clone())], "");
            assert!(outcome.new_groups.is_empty(), "{text}");
        }
    }

    #[test]
    fn a_helper_inside_an_inline_module_is_compared() {
        let inner = format!("mod inner {{\n{}}}\n", long("helper"));
        let outcome = found(&[(CLI_A, inner), (CLI_B, long("helper"))], "");
        assert_eq!(
            outcome.new_groups,
            [group(Kind::Clone, "helper", &[CLI_A, CLI_B])]
        );
    }

    #[test]
    fn copies_inside_one_file_are_not_a_group() {
        let twice = format!("{}{}", long("one"), long("two"));
        let outcome = found(&[(CLI_A, twice)], "");
        assert!(outcome.new_groups.is_empty());
    }

    #[test]
    fn only_the_product_trees_are_compared() {
        let walked = [
            "apps/rocm/src/main.rs",
            "xtask/src/main.rs",
            "crates/rocm-core/src/lib.rs",
            "tests/e2e-cucumber/src/world.rs",
            "engines/vllm/src/state.rs",
        ]
        .map(str::to_owned)
        .to_vec();
        assert_eq!(
            walked
                .into_iter()
                .filter(|file| is_compared(file))
                .collect::<Vec<_>>(),
            [
                "apps/rocm/src/main.rs",
                "crates/rocm-core/src/lib.rs",
                "engines/vllm/src/state.rs"
            ]
        );
    }

    #[test]
    fn a_copy_whose_parameter_types_differ_is_not_a_clone() {
        let body = "    let a = value + 1;\n    let b = a + 1;\n    let c = b + 1;\n    let d = c + 1;\n    d\n";
        let first = format!("fn helper(value: u32) -> u32 {{\n{body}}}\n");
        let wider = format!("fn helper(value: u64) -> u32 {{\n{body}}}\n");
        let returning = format!("fn helper(value: u32) -> u64 {{\n{body}}}\n");
        for other in [wider, returning] {
            let outcome = found(&[(CLI_A, first.clone()), (CLI_B, other.clone())], "");
            assert!(outcome.new_groups.is_empty(), "{other}");
        }
        let outcome = found(&[(CLI_A, first.clone()), (CLI_B, first)], "");
        assert_eq!(outcome.new_groups.len(), 1, "the same signature is a clone");
    }

    #[test]
    fn a_copy_returning_a_function_pointer_with_other_parameters_is_not_a_clone() {
        let body = "    let a = value + 1;\n    let b = a + 1;\n    let c = b + 1;\n    let d = c + 1;\n    d\n";
        let narrow = format!("fn helper(value: u32) -> fn(u32) {{\n{body}}}\n");
        let wide = format!("fn helper(value: u32) -> fn(u64) {{\n{body}}}\n");
        let outcome = found(&[(CLI_A, narrow.clone()), (CLI_B, wide)], "");
        assert!(
            outcome.new_groups.is_empty(),
            "the pointer's parameters are part of the signature: {outcome:?}"
        );
        let outcome = found(&[(CLI_A, narrow.clone()), (CLI_B, narrow)], "");
        assert_eq!(outcome.new_groups.len(), 1, "the same signature is a clone");
    }

    #[test]
    fn a_copy_with_a_renamed_parameter_is_not_a_clone() {
        // The body leaves the parameter unused, so only the signature differs.
        let body =
            "    let a = 1;\n    let b = a + 1;\n    let c = b + 1;\n    let d = c + 1;\n    d\n";
        let first = format!("fn helper(value: u32) -> u32 {{\n{body}}}\n");
        let renamed = format!("fn helper(input: u32) -> u32 {{\n{body}}}\n");
        let outcome = found(&[(CLI_A, first.clone()), (CLI_B, renamed)], "");
        assert!(
            outcome.new_groups.is_empty(),
            "parameter names are part of the signature: {outcome:?}"
        );
        let outcome = found(&[(CLI_A, first.clone()), (CLI_B, first)], "");
        assert_eq!(outcome.new_groups.len(), 1, "the same signature is a clone");
    }

    #[test]
    fn a_copy_with_a_different_generic_bound_is_not_a_clone() {
        let body = "    let a = value.clone();\n    let b = a.clone();\n    let c = b.clone();\n    let d = c.clone();\n    d\n";
        let inline = |bound: &str| format!("fn helper<T: {bound}>(value: T) -> T {{\n{body}}}\n");
        let clause = |bound: &str| {
            format!("fn helper<T>(value: T) -> T\nwhere\n    T: {bound},\n{{\n{body}}}\n")
        };
        for (label, make) in [
            (
                "a bound in the generics",
                &inline as &dyn Fn(&str) -> String,
            ),
            ("a bound in a where clause", &clause),
        ] {
            let outcome = found(&[(CLI_A, make("Clone")), (CLI_B, make("Clone"))], "");
            assert_eq!(
                outcome.new_groups.len(),
                1,
                "the same {label} is a clone: {outcome:?}"
            );
            let outcome = found(&[(CLI_A, make("Clone")), (CLI_B, make("Copy"))], "");
            assert!(
                outcome.new_groups.is_empty(),
                "a different {label} is not a clone: {outcome:?}"
            );
        }
    }

    #[test]
    fn a_declaration_with_qualifiers_loses_only_its_name() {
        let body = "    let a = value + 1;\n    let b = a + 1;\n    let c = b + 1;\n    let d = c + 1;\n    d\n";
        let first =
            format!("pub const unsafe extern \"C\" fn one(value: u32) -> u32 {{\n{body}}}\n");
        let second =
            format!("pub const unsafe extern \"C\" fn two(value: u32) -> u32 {{\n{body}}}\n");
        let safe = format!("pub const fn two(value: u32) -> u32 {{\n{body}}}\n");
        let outcome = found(&[(CLI_A, first.clone()), (CLI_B, second)], "");
        assert_eq!(outcome.new_groups.len(), 1, "only the name differs");
        let outcome = found(&[(CLI_A, first), (CLI_B, safe)], "");
        assert!(outcome.new_groups.is_empty(), "the qualifiers are compared");
    }

    // --- the baseline -------------------------------------------------------

    fn clone_pair() -> Vec<(&'static str, String)> {
        vec![(CLI_A, long("helper")), (CLI_B, long("helper"))]
    }

    #[test]
    fn a_listed_group_passes_and_a_group_that_is_gone_is_stale() {
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], "kept on purpose");
        let outcome = found(&clone_pair(), &baseline);
        assert!(outcome.new_groups.is_empty() && outcome.stale.is_empty());
        verdict(&outcome).expect("a listed group passes");

        let outcome = found(
            &[
                (CLI_A, long("helper")),
                (CLI_B, function("", "different", MIN_BODY_LINES, 1)),
            ],
            &baseline,
        );
        assert_eq!(
            outcome.stale,
            [group(Kind::Clone, "helper", &[CLI_A, CLI_B])]
        );
        let text = verdict(&outcome)
            .expect_err("a stale entry fails")
            .to_string();
        assert!(
            text.contains("match no group in the tree") && text.contains(CLI_B),
            "{text}"
        );
    }

    #[test]
    fn deleting_the_entry_of_a_merged_group_clears_the_stale_failure() {
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], "kept on purpose");
        let merged = [
            (CLI_A, long("helper")),
            (CLI_B, "use shared::helper;\n".to_owned()),
        ];
        let outcome = found(&merged, &baseline);
        assert!(outcome.successors.is_empty(), "nothing took its place");
        let text = verdict(&outcome)
            .expect_err("the entry is stale once merged")
            .to_string();
        assert!(text.contains("delete each entry"), "{text}");
        verdict(&found(&merged, "")).expect("with the entry deleted nothing is left to report");
    }

    // --- a listed group that changed: the advice is to edit its entry -------

    const THIRD: &str = "apps/rocm/src/c.rs";
    const REASON: &str = "kept until the shared home exists";

    /// The `[[group]]` entries the failure prints, from the first one to the end of
    /// the text: right for a failure with one section that prints entries.
    fn printed_entries(text: &str) -> &str {
        &text[text.find("[[group]]").expect("the failure prints an entry")..]
    }

    /// Apply the advice for a changed group: the baseline becomes the printed
    /// entries, and the tree passes with them. Returns the failure text.
    fn follow_the_advice_for_a_changed_group(
        tree: &[(&str, String)],
        baseline: &str,
        old_name: &str,
    ) -> String {
        let outcome = found(tree, baseline);
        assert_eq!(outcome.successors.len(), 1, "{outcome:?}");
        assert_eq!(outcome.successors[0].old.name, old_name);
        assert!(outcome.stale.len() == 1 && outcome.new_groups.len() == 1);
        let text = verdict(&outcome).expect_err("fails").to_string();
        assert!(
            text.contains("edit each of those entries in place"),
            "the failure says to edit the entry: {text}"
        );
        assert!(
            !text.contains("delete each entry") && !text.contains("does not list"),
            "a changed group is not reported as new and gone: {text}"
        );
        let printed = printed_entries(&text);
        assert!(
            printed.contains(&format!("reason = {REASON:?}")),
            "the old reason is printed with the entry: {text}"
        );
        verdict(&found(tree, printed)).expect("the edited entry clears the failure");
        text
    }

    #[test]
    fn a_group_that_gained_a_file_is_a_new_copy_that_needs_a_new_reason() {
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], REASON);
        let mut tree = clone_pair();
        tree.push((THIRD, long("helper")));
        let outcome = found(&tree, &baseline);
        assert_eq!(outcome.successors.len(), 1, "{outcome:?}");
        let text = verdict(&outcome).expect_err("fails").to_string();
        assert!(
            text.contains("gained a file, which is a new copy")
                && text.contains(&format!("; added: {THIRD}")),
            "the failure says a copy was added, and which: {text}"
        );
        assert!(
            !text.contains("keep its reason") && !text.contains("does not list"),
            "a grown group is not told it merely changed: {text}"
        );
        assert!(
            text.contains(&format!("`helper`: {REASON:?}")),
            "the reason so far is shown for reference: {text}"
        );
        let printed = printed_entries(&text);
        assert!(
            printed.contains("reason = \"\""),
            "the entry is printed without a reason: {printed}"
        );

        let error = evaluate(&files(&tree), printed).expect_err("the entry as printed is refused");
        assert!(error.to_string().contains("no reason"), "{error}");

        let filled = printed.replace("reason = \"\"", "reason = \"the third copy cannot merge\"");
        verdict(&found(&tree, &filled)).expect("the entry with a new reason clears the failure");

        // The check sees only the baseline file, so it cannot tell that this reason
        // is the old one; review reads the entry, and the module doc says so.
        let pasted = printed.replace("reason = \"\"", &format!("reason = {REASON:?}"));
        verdict(&found(&tree, &pasted)).expect("any reason clears the check");
    }

    #[test]
    fn a_shadow_group_that_gained_a_file_is_not_asked_for_an_equality_test() {
        let baseline = listing("shadow", "helper", &[CLI_A, CORE], REASON);
        let tree = [
            (CORE, function("pub ", "helper", MIN_BODY_LINES, 0)),
            (CLI_A, function("", "helper", MIN_BODY_LINES, 7)),
            (CLI_B, function("", "helper", MIN_BODY_LINES, 9)),
        ];
        let outcome = found(&tree, &baseline);
        assert_eq!(outcome.successors.len(), 1, "{outcome:?}");
        let text = verdict(&outcome).expect_err("fails").to_string();
        assert!(
            text.contains("to fix a shadow: call the shared `pub` function")
                && !text.contains("to fix a clone")
                && text.contains("a different job from the shared one"),
            "{text}"
        );
        assert!(
            !text.contains("equal to its original"),
            "a shadow's body differs from the shared one, so no test can hold it equal: {text}"
        );
        let printed = printed_entries(&text);
        let filled = printed.replace("reason = \"\"", "reason = \"does another job\"");
        verdict(&found(&tree, &filled)).expect("the entry with a new reason clears the failure");
    }

    #[test]
    fn a_new_shadow_is_not_asked_for_an_equality_test() {
        let shared = function("pub ", "helper", MIN_BODY_LINES, 0);
        let other = function("", "helper", MIN_BODY_LINES, 7);
        let text = verdict(&found(&[(CORE, shared), (CLI_A, other)], ""))
            .expect_err("a new shadow fails")
            .to_string();
        assert!(
            text.contains("a different job from the shared one")
                && !text.contains("equal to its original"),
            "{text}"
        );
    }

    #[test]
    fn a_group_that_moved_and_gained_a_file_names_every_added_file() {
        let fourth = "apps/rocm/src/d.rs";
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], REASON);
        let tree = [
            (CLI_A, long("helper")),
            (THIRD, long("helper")),
            (fourth, long("helper")),
        ];
        let text = verdict(&found(&tree, &baseline))
            .expect_err("a copy was added")
            .to_string();
        assert!(
            text.contains(&format!("; added: {THIRD}, {fourth}")),
            "{text}"
        );
        let error = evaluate(&files(&tree), printed_entries(&text))
            .expect_err("the entry without a reason is refused");
        assert!(error.to_string().contains("no reason"), "{error}");
    }

    #[test]
    fn a_helper_moved_to_another_file_is_cleared_by_editing_its_entry() {
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], REASON);
        let tree = [(CLI_A, long("helper")), (THIRD, long("helper"))];
        let text = follow_the_advice_for_a_changed_group(&tree, &baseline, "helper");
        assert!(
            text.contains(&format!(
                "in {CLI_A}, {CLI_B} is now `helper` in {CLI_A}, {THIRD}"
            )),
            "{text}"
        );
    }

    #[test]
    fn a_group_that_lost_a_copy_to_a_merge_is_cleared_by_editing_its_entry() {
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B, THIRD], REASON);
        let tree = [
            (CLI_A, long("helper")),
            (CLI_B, long("helper")),
            (THIRD, "use shared::helper;\n".to_owned()),
        ];
        follow_the_advice_for_a_changed_group(&tree, &baseline, "helper");
    }

    #[test]
    fn a_reason_with_control_characters_survives_the_printed_entry() {
        let reason = "one\r\ntwo\tthree\u{1}four\u{7f}five\u{85}six say \"why\" in C:\\x";
        let baseline = format!(
            "[[group]]\nkind = \"clone\"\nname = \"helper\"\nlocations = [{CLI_A:?}, {CLI_B:?}]\nreason = \"one\\r\\ntwo\\tthree\\u0001four\\u007Ffive\\u0085six say \\\"why\\\" in C:\\\\x\"\n"
        );
        let tree = [(CLI_A, long("helper")), (THIRD, long("helper"))];
        let text = verdict(&found(&tree, &baseline))
            .expect_err("the group moved")
            .to_string();
        let printed = printed_entries(&text);
        assert!(
            !printed.chars().any(|c| c.is_control() && c != '\n'),
            "no control character but the newlines between lines is written literally: {printed:?}"
        );
        for escape in [
            "\\r\\n",
            "\\t",
            "\\u0001",
            "\\u007F",
            "\\u0085",
            r#"say \"why\" in C:\\x"#,
        ] {
            assert!(printed.contains(escape), "{escape} is written: {printed:?}");
        }
        let entries = parse_baseline(printed).expect("the printed entry is valid TOML");
        assert_eq!(entries[0].1, reason);
        verdict(&found(&tree, printed)).expect("the printed entry clears the failure");
    }

    #[test]
    fn a_name_and_locations_with_unusual_characters_survive_the_printed_entry() {
        let moved = group(
            Kind::Clone,
            "he\u{301}l\u{1}per \"q\" \\",
            &[
                "apps/rocm/src/a\u{301}\"q\".rs",
                "apps/rocm/src/b\u{7f}\\.rs",
            ],
        );
        let printed = moved.entry_text("why");
        assert!(
            !printed.chars().any(|c| c.is_control() && c != '\n'),
            "{printed:?}"
        );
        let entries = parse_baseline(&printed).expect("the printed entry is valid TOML");
        assert_eq!(entries[0].0, moved);
        assert_eq!(entries[0].1, "why");
    }

    #[test]
    fn a_new_clone_is_told_how_to_fix_it_and_what_a_kept_copy_needs() {
        let text = verdict(&found(&clone_pair(), ""))
            .expect_err("a new clone fails")
            .to_string();
        assert!(
            text.contains("to fix a clone: move the helper") && !text.contains("to fix a shadow"),
            "{text}"
        );
        assert!(
            text.contains("a test holding it equal to its original"),
            "the bar for an entry is stated: {text}"
        );
    }

    #[test]
    fn baseline_locations_need_not_be_sorted() {
        let baseline = listing("clone", "helper", &[CLI_B, CLI_A], REASON);
        verdict(&found(&clone_pair(), &baseline)).expect("the entry matches the group");
    }

    #[test]
    fn two_changed_entries_of_one_identity_keep_their_own_reasons() {
        let one = listing("clone", "helper", &[CLI_A, CLI_B], "FIRST reason");
        let two = listing("clone", "helper", &[CLI_A, CLI_B], "SECOND reason");
        let text = two_bodies_per_file("#[cfg(unix)]\n", "#[cfg(not(unix))]\n");
        let tree = [(CLI_A, text.clone()), (THIRD, text)];
        let outcome = found(&tree, &format!("{one}{two}"));
        assert_eq!(outcome.successors.len(), 2, "{outcome:?}");
        let printed = verdict(&outcome).expect_err("both changed").to_string();
        assert!(
            printed.contains("\"FIRST reason\"") && printed.contains("\"SECOND reason\""),
            "each reason is printed once: {printed}"
        );
    }

    #[test]
    fn a_group_in_other_files_is_not_taken_for_a_changed_entry() {
        let fourth = "apps/rocm/src/d.rs";
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], REASON);
        let tree = [(THIRD, long("helper")), (fourth, long("helper"))];
        let outcome = found(&tree, &baseline);
        assert!(outcome.successors.is_empty(), "{outcome:?}");
        let text = verdict(&outcome)
            .expect_err("one new, one gone")
            .to_string();
        assert!(
            text.contains("does not list") && text.contains("delete each entry"),
            "{text}"
        );
    }

    #[test]
    fn an_entry_of_another_kind_is_not_taken_for_a_changed_entry() {
        let baseline = listing("shadow", "helper", &[CORE, CLI_A], REASON);
        let outcome = found(&clone_pair(), &baseline);
        assert!(outcome.successors.is_empty(), "{outcome:?}");
        assert_eq!(outcome.new_groups.len(), 1);
        assert_eq!(outcome.stale.len(), 1);
    }

    #[test]
    fn two_renames_of_the_same_files_are_not_guessed() {
        let two_names = |first: &str, second: &str| {
            format!(
                "{}{}",
                function("", first, MIN_BODY_LINES, 0),
                function("", second, MIN_BODY_LINES, 1)
            )
        };
        let baseline = format!(
            "{}{}",
            listing("clone", "one", &[CLI_A, CLI_B], "reason one"),
            listing("clone", "two", &[CLI_A, CLI_B], "reason two")
        );
        let text = two_names("x", "y");
        let outcome = found(&[(CLI_A, text.clone()), (CLI_B, text)], &baseline);
        assert_eq!(outcome.new_groups.len(), 2, "{outcome:?}");
        assert!(
            outcome.successors.is_empty(),
            "which entry became which cannot be told: {outcome:?}"
        );
    }

    #[test]
    fn a_renamed_copy_is_cleared_by_editing_its_entry() {
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], REASON);
        let tree = [(CLI_A, long("helper")), (CLI_B, long("renamed"))];
        let text = follow_the_advice_for_a_changed_group(&tree, &baseline, "helper");
        assert!(text.contains("name = \"helper, renamed\""), "{text}");
    }

    #[test]
    fn a_shadow_is_cleared_by_calling_the_shared_function_or_renaming_the_local_one() {
        let shared = function("pub ", "helper", MIN_BODY_LINES, 0);
        let shadowing = function("", "helper", MIN_BODY_LINES, 7);
        let outcome = found(&[(CORE, shared.clone()), (CLI_A, shadowing)], "");
        let text = verdict(&outcome)
            .expect_err("a new shadow fails")
            .to_string();
        assert!(
            text.contains("to fix a shadow: call the shared function")
                && !text.contains("to fix a clone"),
            "{text}"
        );
        assert!(
            text.contains(&format!("{CORE} (shared)"))
                && !text.contains(&format!("{CLI_A} (shared)")),
            "the file with the shared function is marked: {text}"
        );

        let renamed = function("", "local_helper", MIN_BODY_LINES, 7);
        verdict(&found(&[(CORE, shared.clone()), (CLI_A, renamed)], ""))
            .expect("renaming the local function leaves nothing to report");
        let calling = "use rocm_core::helper;\n".to_owned();
        verdict(&found(&[(CORE, shared), (CLI_A, calling)], ""))
            .expect("calling the shared function leaves nothing to report");
    }

    #[test]
    fn renaming_a_listed_shadow_leaves_its_entry_to_be_deleted() {
        let baseline = listing("shadow", "helper", &[CORE, CLI_A], "different jobs");
        let shared = function("pub ", "helper", MIN_BODY_LINES, 0);
        let renamed = function("", "local_helper", MIN_BODY_LINES, 7);
        let tree = [(CORE, shared), (CLI_A, renamed)];
        let outcome = found(&tree, &baseline);
        assert!(outcome.successors.is_empty());
        let text = verdict(&outcome).expect_err("stale").to_string();
        assert!(text.contains("delete each entry"), "{text}");
        verdict(&found(&tree, "")).expect("with the entry deleted nothing is left to report");
    }

    #[test]
    fn an_entry_without_a_reason_is_refused() {
        for reason in ["", "   "] {
            let baseline = listing("clone", "helper", &[CLI_A, CLI_B], reason);
            let error = evaluate(&files(&clone_pair()), &baseline).expect_err("refused");
            assert!(error.to_string().contains("no reason"), "{error}");
        }
    }

    #[test]
    fn a_malformed_or_inconsistent_baseline_is_refused() {
        let cases = [
            ("not toml [", "malformed"),
            (
                "[[group]]\nkind = \"clone\"\nname = \"h\"\nlocations = [\"a\", \"b\"]\nreason = \"r\"\nextra = 1\n",
                "malformed",
            ),
            (&listing("copy", "h", &[CLI_A, CLI_B], "r"), "malformed"),
            (
                &listing("clone", "h", &[CLI_A], "r"),
                "fewer than two files",
            ),
            (
                &listing("clone", "h", &[CLI_A, CLI_A], "r"),
                "fewer than two files",
            ),
            ("version = 1\n", "malformed"),
            (&listing("clone", " ", &[CLI_A, CLI_B], "r"), "empty name"),
        ];
        for (baseline, expected) in cases {
            let error = evaluate(&files(&clone_pair()), baseline).expect_err(baseline);
            let text = format!("{error:#}");
            assert!(text.contains(expected), "{baseline}: {text}");
        }
    }

    /// Two same-named functions with different bodies in each file, as two inline
    /// modules or two `cfg` variants give: two groups with one name and one set
    /// of files.
    fn two_bodies_per_file(first: &str, second: &str) -> String {
        format!(
            "{first}{}{second}{}",
            function("", "helper", MIN_BODY_LINES, 0),
            function("", "helper", MIN_BODY_LINES, 1)
        )
    }

    fn same_identity_trees() -> Vec<[(&'static str, String); 2]> {
        let modules = two_bodies_per_file("mod one {\n", "}\nmod two {\n") + "}\n";
        let variants = two_bodies_per_file("#[cfg(unix)]\n", "#[cfg(not(unix))]\n");
        [modules, variants]
            .into_iter()
            .map(|text| [(CLI_A, text.clone()), (CLI_B, text)])
            .collect()
    }

    #[test]
    fn groups_with_one_name_and_one_set_of_files_are_counted_not_merged() {
        for tree in same_identity_trees() {
            let outcome = found(&tree, "");
            assert_eq!(outcome.new_groups.len(), 2, "{tree:?}");
            let one = listing("clone", "helper", &[CLI_A, CLI_B], "first");
            let outcome = found(&tree, &one);
            assert_eq!(
                outcome.new_groups.len(),
                1,
                "one entry does not cover the second group: {tree:?}"
            );
            assert!(outcome.stale.is_empty());
            let both = format!(
                "{one}{}",
                listing("clone", "helper", &[CLI_A, CLI_B], "second")
            );
            verdict(&found(&tree, &both)).expect("an entry per group passes");
            let three = format!(
                "{both}{}",
                listing("clone", "helper", &[CLI_A, CLI_B], "third")
            );
            let outcome = found(&tree, &three);
            assert_eq!(outcome.stale.len(), 1, "the extra entry is stale: {tree:?}");
            assert!(outcome.new_groups.is_empty());
        }
    }

    #[test]
    fn a_moved_group_does_not_hide_a_second_group_of_its_identity() {
        let text = two_bodies_per_file("#[cfg(unix)]\n", "#[cfg(not(unix))]\n");
        let tree = [(CLI_A, text.clone()), (THIRD, text)];
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], REASON);
        let outcome = found(&tree, &baseline);
        assert_eq!(outcome.new_groups.len(), 2, "{outcome:?}");
        assert_eq!(outcome.successors.len(), 1, "{outcome:?}");
        let text = verdict(&outcome).expect_err("fails").to_string();
        assert!(
            text.contains("does not list"),
            "the second group is new: {text}"
        );
        let mut entries = String::new();
        for block in text.split("[[group]]").skip(1) {
            let end = block
                .find("reason = ")
                .expect("an entry ends in its reason");
            let line_end = block[end..].find('\n').map_or(block.len(), |n| end + n + 1);
            entries.push_str("[[group]]");
            entries.push_str(&block[..line_end]);
        }
        assert_eq!(entries.matches("[[group]]").count(), 2, "{text}");
        let filled = entries.replace("reason = \"\"", "reason = \"kept on purpose\"");
        verdict(&found(&tree, &filled)).expect("both printed entries clear the failure");
    }

    #[test]
    fn writing_every_printed_entry_clears_groups_with_one_identity() {
        for tree in same_identity_trees() {
            let text = verdict(&found(&tree, "")).expect_err("fails").to_string();
            let printed = printed_entries(&text);
            assert_eq!(printed.matches("[[group]]").count(), 2, "{text}");
            let filled = printed.replace("reason = \"\"", "reason = \"kept on purpose\"");
            verdict(&found(&tree, &filled)).expect("both entries clear the failure");
        }
    }

    #[test]
    fn a_file_that_does_not_parse_is_an_error() {
        let error = evaluate(&files(&[(CLI_A, "fn broken( {".to_owned())]), "")
            .expect_err("unparseable source");
        assert!(format!("{error:#}").contains(CLI_A), "{error:#}");
    }

    #[test]
    fn no_source_files_is_an_error_not_a_pass() {
        assert!(evaluate(&[], "").is_err());
    }

    // --- the advice in the failure text actually clears the failure ---------

    #[test]
    fn writing_the_printed_entry_with_a_reason_clears_the_failure() {
        let outcome = found(&clone_pair(), "");
        let text = verdict(&outcome).expect_err("fails").to_string();
        let entry = outcome.new_groups[0].entry_text("");
        assert!(
            text.contains(&entry),
            "the failure prints the entry it asks for"
        );

        let error = evaluate(&files(&clone_pair()), &entry)
            .expect_err("the entry as printed has no reason yet");
        assert!(error.to_string().contains("no reason"), "{error}");

        let filled = entry.replace("reason = \"\"", "reason = \"kept on purpose\"");
        let outcome = found(&clone_pair(), &filled);
        verdict(&outcome).expect("the entry with a reason clears the failure");
    }

    #[test]
    fn moving_the_helper_to_a_shared_crate_clears_the_failure() {
        let outcome = found(&clone_pair(), "");
        assert!(verdict(&outcome).is_err());
        let moved = found(
            &[
                (CORE, function("pub ", "helper", MIN_BODY_LINES, 0)),
                (CLI_A, "use rocm_core::helper;\n".to_owned()),
                (CLI_B, "use rocm_core::helper;\n".to_owned()),
            ],
            "",
        );
        verdict(&moved).expect("one definition in the shared crate leaves nothing to report");
    }

    // --- the real tree ------------------------------------------------------

    #[test]
    fn the_committed_baseline_lists_exactly_the_groups_in_the_tree() {
        run().expect("duplicate-helpers.toml matches the tree");
    }
}
