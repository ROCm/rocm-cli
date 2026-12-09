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
//! Free functions in the production code of `apps/*/src`, `crates/*/src` and
//! `engines/*/src`: the files [`module_size::production_source_files`] returns,
//! which leaves out every file the size check treats as test-only (a module
//! declared under `#[cfg(test)]`, such as `test_support` or a proptest file). A
//! function is skipped when it, or a `mod` around it, is test-gated by the same
//! rules the size check uses. Functions with fewer than [`MIN_BODY_LINES`] lines
//! in their body are skipped, so accessors and one-line wrappers are not
//! reported.
//!
//! Methods and functions nested in another function are not compared. A method
//! belongs to a type, so a copy of one means a copied type, which this check
//! does not look for; the helpers the shared-component rule is about are free
//! functions.
//!
//! # The two rules
//!
//! * `clone`: free functions in different files whose normalized tokens are
//!   identical. Normalizing drops the function's name, visibility, attributes
//!   and the source's whitespace and comments; it keeps the signature and the
//!   body, so a copy with renamed parameters or a changed body is not a clone.
//! * `shadow`: a function in a crate other than `rocm-core` and
//!   `rocm-engine-protocol` with the name of a `pub` function in one of those
//!   two. A shadow whose body equals the shared function's is reported as a
//!   clone instead, once.
//!
//! # The baseline
//!
//! Groups that exist today are listed in `duplicate-helpers.toml` at the
//! repository root, each with a reason. The check fails on a group that is not
//! listed, on a listed group that no longer exists (so the baseline only
//! shrinks), and on an entry without a reason. There is no bless flag: an entry
//! is a reviewed edit to that file. A group is identified by its kind, name and
//! the set of files it spans, so a group that gains a file is a new group.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;

use anyhow::{Context, Result, anyhow, bail};
use proc_macro2::TokenTree;
use quote::ToTokens;
use serde::Deserialize;
use syn::spanned::Spanned;
use syn::{Item, ItemFn, Visibility};

use crate::module_size::{attrs_are_test_gated, item_attrs, production_source_files};

/// The reviewed list of existing groups, relative to the repository root.
const BASELINE_FILE: &str = "duplicate-helpers.toml";

/// The trees whose production code is compared.
const COMPARED_TREES: &[&str] = &["apps/", "crates/", "engines/"];

/// A function with a body shorter than this many lines is never reported.
const MIN_BODY_LINES: usize = 5;

/// The crates a helper is moved to so that every other crate may use it.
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
    /// The `duplicate-helpers.toml` entry that would list this group, with the
    /// reason left for the reviewer to write.
    fn entry_text(&self) -> String {
        let mut text = format!(
            "[[group]]\nkind = \"{}\"\nname = {:?}\nlocations = [\n",
            self.kind.as_str(),
            self.name
        );
        for location in &self.locations {
            let _ = writeln!(text, "  {location:?},");
        }
        text.push_str("]\nreason = \"\"\n");
        text
    }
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
    functions: usize,
    files: usize,
    listed: usize,
    new_groups: Vec<Group>,
    stale: Vec<Group>,
}

/// `cargo xtask check-duplicate-helpers`: fail, naming every location, if a
/// group of duplicated helpers is not in the baseline or the baseline lists one
/// that is gone.
pub fn run() -> Result<()> {
    let (root, files) = production_source_files()?;
    let mut sources = Vec::new();
    for file in files.into_iter().filter(|file| is_compared(file)) {
        let text = fs::read_to_string(root.join(&file))
            .with_context(|| format!("failed to read {file}"))?;
        sources.push((file, text));
    }
    let baseline_path = root.join(BASELINE_FILE);
    let baseline = fs::read_to_string(&baseline_path)
        .with_context(|| format!("failed to read {}", baseline_path.display()))?;
    verdict(&evaluate(&sources, &baseline)?)
}

/// Whether a root-relative `/` path is in a tree this check compares.
fn is_compared(file: &str) -> bool {
    COMPARED_TREES.iter().any(|tree| file.starts_with(tree))
}

/// The whole check on `sources` (root-relative path and text) and the baseline
/// file's text, so a test can feed it a tree of its own.
fn evaluate(sources: &[(String, String)], baseline: &str) -> Result<Outcome> {
    if sources.is_empty() {
        bail!("found no source files to compare; the module walk is broken, not the tree");
    }
    let listed = parse_baseline(baseline)?;
    let mut helpers = Vec::new();
    for (file, text) in sources {
        helpers.extend(helpers_in(file, text)?);
    }
    let found: BTreeSet<Group> = detect(&helpers, MIN_BODY_LINES).into_iter().collect();
    let listed_groups: BTreeSet<Group> = listed.iter().map(|(group, _)| group.clone()).collect();
    Ok(Outcome {
        functions: helpers.len(),
        files: sources.len(),
        listed: listed_groups.len(),
        new_groups: found.difference(&listed_groups).cloned().collect(),
        stale: listed_groups.difference(&found).cloned().collect(),
    })
}

fn verdict(outcome: &Outcome) -> Result<()> {
    if outcome.new_groups.is_empty() && outcome.stale.is_empty() {
        println!(
            "duplicate-helpers: {} functions in {} files compared; the {} listed group(s) are all current",
            outcome.functions, outcome.files, outcome.listed
        );
        return Ok(());
    }
    bail!("{}", failed_text(outcome))
}

fn failed_text(outcome: &Outcome) -> String {
    let mut text = String::new();
    if !outcome.new_groups.is_empty() {
        let _ = write!(
            text,
            "{} group(s) of duplicated helpers that {BASELINE_FILE} does not list:",
            outcome.new_groups.len()
        );
        for group in &outcome.new_groups {
            let _ = write!(
                text,
                "\n  {} `{}` in:\n    {}",
                group.kind.as_str(),
                group.name,
                group.locations.join("\n    ")
            );
        }
        let _ = write!(
            text,
            "\nto fix: move the helper to the lowest crate both callers may depend on, normally \
             crates/rocm-core, and call it from each place; the group then no longer exists. \
             A copy that has to stay is a reviewed entry in {BASELINE_FILE} that says why; \
             write the reason into the entry:\n"
        );
        for group in &outcome.new_groups {
            let _ = write!(text, "\n{}", group.entry_text());
        }
    }
    if !outcome.stale.is_empty() {
        if !text.is_empty() {
            text.push('\n');
        }
        let _ = write!(
            text,
            "{} entry(ies) in {BASELINE_FILE} match no group in the tree. If the copies were \
             merged, delete the entry (the baseline only shrinks). If a copy was added or moved, \
             the changed group is listed above as a new one and its old entry stays here until \
             that is resolved:",
            outcome.stale.len()
        );
        for group in &outcome.stale {
            let _ = write!(
                text,
                "\n  {} `{}` in:\n    {}",
                group.kind.as_str(),
                group.name,
                group.locations.join("\n    ")
            );
        }
    }
    text
}

/// The baseline's entries as groups, each with its reason. A malformed file, an
/// entry without a reason or with fewer than two locations, and an entry listed
/// twice are errors.
fn parse_baseline(text: &str) -> Result<Vec<(Group, String)>> {
    let baseline: Baseline =
        toml::from_str(text).with_context(|| format!("{BASELINE_FILE} is malformed"))?;
    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();
    for entry in baseline.group {
        let what = format!("{BASELINE_FILE}: {} `{}`", entry.kind.as_str(), entry.name);
        if entry.name.trim().is_empty() {
            bail!("{BASELINE_FILE}: an entry has an empty name");
        }
        if entry.reason.trim().is_empty() {
            bail!("{what} has no reason; say why the copy has to stay");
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
        if !seen.insert(group.clone()) {
            bail!("{what} is listed twice");
        }
        entries.push((group, entry.reason));
    }
    Ok(entries)
}

/// Every free function in one file's production code. A file `syn` cannot parse
/// is an error, never skipped.
fn helpers_in(file: &str, source: &str) -> Result<Vec<Helper>> {
    let parsed = syn::parse_file(source)
        .map_err(|e| anyhow!("{e} (line {})", e.span().start().line))
        .with_context(|| format!("failed to parse {file}"))?;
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
/// they are `pub`, and however the source was formatted.
fn shape_of(function: &ItemFn) -> String {
    let mut shape = String::new();
    let mut after_fn = false;
    for token in function.sig.to_token_stream() {
        if after_fn {
            after_fn = false;
            continue;
        }
        after_fn = matches!(&token, TokenTree::Ident(ident) if ident == "fn");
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
    /// open and close it. `salt` changes the body, so two functions with
    /// different salts are not clones.
    fn function(visibility: &str, name: &str, statements: usize, salt: u32) -> String {
        let mut body = String::new();
        for i in 0..statements {
            let _ = writeln!(body, "    let v{i} = value + {};", i as u32 + salt);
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
        assert!(text.contains(CLI_A) && text.contains(CLI_B), "{text}");
    }

    #[test]
    fn a_copy_is_found_whatever_its_name_visibility_comments_or_layout() {
        let first = "fn helper(value: u32) -> u32 {\n    let a = value + 1;\n    a * 2\n}\n";
        let second = "// a comment\npub(crate) fn other_name( value : u32 ) -> u32 { let a = value+1; a*2 }\n";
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

    // --- what is not counted ------------------------------------------------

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
        assert!(is_compared("apps/rocm/src/main.rs"));
        assert!(is_compared("crates/rocm-core/src/lib.rs"));
        assert!(is_compared("engines/vllm/src/state.rs"));
        for skipped in ["xtask/src/main.rs", "tests/e2e-cucumber/src/world.rs"] {
            assert!(!is_compared(skipped), "{skipped}");
        }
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
            &[(CLI_A, long("helper")), (CLI_B, long("different"))],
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
        verdict(&found(&merged, &baseline)).expect_err("the entry is stale once merged");
        verdict(&found(&merged, "")).expect("with the entry deleted nothing is left to report");
    }

    #[test]
    fn a_listed_group_that_gained_a_file_is_a_new_group() {
        let baseline = listing("clone", "helper", &[CLI_A, CLI_B], "kept on purpose");
        let third = "apps/rocm/src/c.rs";
        let mut sources = clone_pair();
        sources.push((third, long("helper")));
        let outcome = found(&sources, &baseline);
        assert_eq!(outcome.new_groups.len(), 1);
        assert_eq!(outcome.stale.len(), 1);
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
            (&listing("clone", " ", &[CLI_A, CLI_B], "r"), "empty name"),
        ];
        for (baseline, expected) in cases {
            let error = evaluate(&files(&clone_pair()), baseline).expect_err(baseline);
            let text = format!("{error:#}");
            assert!(text.contains(expected), "{baseline}: {text}");
        }
        let twice = format!(
            "{}{}",
            listing("clone", "h", &[CLI_A, CLI_B], "r"),
            listing("clone", "h", &[CLI_B, CLI_A], "r")
        );
        let error = evaluate(&files(&clone_pair()), &twice).expect_err("a duplicate entry");
        assert!(error.to_string().contains("listed twice"), "{error}");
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
        let entry = outcome.new_groups[0].entry_text();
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
