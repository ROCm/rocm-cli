// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Guard the size of every source file: no file may exceed
//! [`MAX_PRODUCTION_LINES`] production lines.
//!
//! There is one limit, for every file. There are no per-file ceilings, baseline,
//! bless flag or allowlist, and no comment or attribute that opts a file out, and
//! none should be added: a PR that would push a file past the limit splits it in
//! the same change, and changing the limit is a reviewed edit to the constant
//! below.
//!
//! # What counts as a source file
//!
//! Every `.rs` file reachable through `mod` declarations from the root of a
//! library, binary, proc-macro or build-script target of a workspace package
//! (the roots come from `cargo metadata`), except:
//!
//! * a file with a `tests`, `benches` or `examples` directory in its path above
//!   the package's `src/` (this includes the end-to-end harness crate under
//!   `tests/`); a module directory of that name inside `src/` is not excluded;
//! * a file reached only through a `mod` declaration gated on a test-only cfg
//!   (`#[cfg(test)] mod x;`, `#[cfg(all(test, unix))] mod x;`, `#[cfg(test)]`
//!   stacked over `#[cfg(unix)]`, with or without a `#[path]`), or whose own
//!   first line is `#![cfg(test)]`. Proptest and property-test files are
//!   excluded this way, not by name.
//!
//! An external `#[cfg(test)] mod tests;` therefore never charges its lines to the
//! parent: the child is not a source file, and the parent loses only the lines of
//! the declaration. A `.rs` file under a package's `src/` that no `mod`
//! declaration reaches is an error rather than a file that escapes the count.
//!
//! # What counts as a production line
//!
//! A physical line of a source file (blank lines and comments included) that is
//! not covered by a test-gated item. An item is test-gated when it carries
//! `#[test]` (or any attribute path ending in `test`, such as `#[tokio::test]`)
//! or a `#[cfg(..)]` that holds only in test builds: `test`, `all(..)` with a
//! test-only term (`all(test, unix)`), or `any(..)` whose every term is
//! test-only. `not(..)`, `any(test, unix)` and `cfg_attr` are not test-gated.
//! Gated items are modules, functions, impls, uses and the rest, and the gated
//! members of an impl or trait. An item's lines run from its first outer
//! attribute (doc comments included) to its closing token.
//!
//! Counting is exact because it parses each file with `syn` instead of scanning
//! for braces, so braces in string literals, raw strings, comments, and
//! `cfg(all(test, ..))` spellings cannot confuse it. It does not see inside macro
//! bodies or function bodies, so a `#[cfg(test)]` item nested in either counts as
//! production. A file `syn` cannot parse fails the check; it is never skipped.
//!
//! The same limit means the walk follows only `mod` declarations it can see. A
//! file under a package's `src/` that is loaded by `include!`, or by a `mod`
//! declared inside a macro body, is not reached, so it is reported as a stray file
//! (an error that names it) rather than counted. That is deliberately loud: the
//! fix is to declare the module in plain source, not to teach the walk about
//! macros.
//!
//! Only a bare `#[path = ".."]` is honoured. A conditional `#[cfg_attr(cond,
//! path = "..")] mod x;` is not read as a path, so the walk looks for `x.rs` and
//! `x/mod.rs` and, when neither exists, fails with "has no file". That is loud
//! too, and the fix is the same: write the `#[path]` unconditionally.
//!
//! The literals `#[cfg(true)]` and `#[cfg(false)]` (alone or as a term of
//! `all(..)`/`any(..)`) are read, and never make an item test-only, so an item
//! behind either is counted.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{Attribute, Expr, ExprLit, ImplItem, Item, Lit, LitBool, Meta, Token, TraitItem};

use crate::paths;

/// The production-line limit that applies to every source file. A file of exactly
/// this many lines passes. 1,500 keeps a file readable in one sitting and leaves
/// room to add the tests every fix requires, which the count excludes.
pub const MAX_PRODUCTION_LINES: usize = 1_500;

/// Directory names that mark a file as test-only, whatever else is in its path.
const EXCLUDED_DIRS: &[&str] = &["tests", "benches", "examples"];

/// Cargo target kinds whose root file starts a module tree that ships.
const ROOT_KINDS: &[&str] = &[
    "lib",
    "rlib",
    "dylib",
    "cdylib",
    "staticlib",
    "proc-macro",
    "bin",
    "custom-build",
];

/// A file over the limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Offender {
    path: String,
    lines: usize,
}

/// What a run measured.
#[derive(Debug)]
pub(crate) struct Outcome {
    checked: usize,
    offenders: Vec<Offender>,
}

/// `cargo xtask check-module-size`: fail, naming each file and its count, if any
/// source file is over [`MAX_PRODUCTION_LINES`].
pub fn run() -> Result<()> {
    verdict(evaluate()?)
}

/// The error is what fails the CI step and the pre-commit hook, so the pass and
/// fail branches are split out to be tested without walking the workspace.
fn verdict(outcome: Outcome) -> Result<()> {
    if outcome.offenders.is_empty() {
        println!("{}", passed_text(&outcome));
        return Ok(());
    }
    bail!("{}", failed_text(&outcome))
}

fn passed_text(outcome: &Outcome) -> String {
    format!(
        "module-size: {} source files checked, none over {MAX_PRODUCTION_LINES} production lines",
        outcome.checked
    )
}

/// The document that states the rule for a file over the limit, which the failure
/// text points at.
const SPLIT_RULE_DOC: &str = "docs/architecture.md";

fn failed_text(outcome: &Outcome) -> String {
    let mut text = format!(
        "{} source file(s) over the limit of {MAX_PRODUCTION_LINES} production lines (of {} checked):",
        outcome.offenders.len(),
        outcome.checked
    );
    for offender in &outcome.offenders {
        let _ = write!(
            text,
            "\n  {}: {} production lines ({} over)",
            offender.path,
            offender.lines,
            offender.lines - MAX_PRODUCTION_LINES
        );
    }
    let _ = write!(
        text,
        "\nto fix: split the file in the same PR, as a pure move with its tests moving along with the code; the rule is in {SPLIT_RULE_DOC}"
    );
    text
}

fn evaluate() -> Result<Outcome> {
    let stdout = paths::run_cargo_metadata(&["--no-deps"])?;
    evaluate_metadata(&stdout)
}

/// The whole check on one `cargo metadata --no-deps` document, so a test can feed
/// it the output for a workspace of its own.
fn evaluate_metadata(stdout: &[u8]) -> Result<Outcome> {
    let (_, files) = counted_files(stdout, None)?;
    outcome_of(&files, MAX_PRODUCTION_LINES)
}

/// What the walk calls for each source file it counts: the path relative to the
/// workspace root with `/` separators, and the file's syntax tree.
pub(crate) type FileSink<'a> = &'a mut dyn FnMut(&str, &syn::File) -> Result<()>;

/// The workspace root and the production line count of every source file the
/// size check counts, keyed by path relative to the root with `/` separators.
/// `sink`, when given, is called once with each of those files as the walk
/// parses it.
fn counted_files(
    stdout: &[u8],
    sink: Option<FileSink<'_>>,
) -> Result<(PathBuf, Vec<(String, usize)>)> {
    let metadata: Metadata =
        serde_json::from_slice(stdout).context("failed to parse `cargo metadata` output")?;
    let packages: Vec<Package> = metadata.packages.iter().map(Package::from).collect();
    let files = collect(&metadata.workspace_root, &packages, sink)?;
    Ok((metadata.workspace_root, files))
}

/// Calls `visit` once with each source file the size check counts (not
/// test-gated, not under a `tests`, `benches` or `examples` directory): its
/// path relative to the workspace root with `/` separators, and its syntax tree.
/// Returns the workspace root. The duplicate-helper check reads its files here,
/// so it scans the same set the size check measures and takes the tree the walk
/// has already parsed instead of parsing every file a second time.
pub(crate) fn visit_production_files(
    mut visit: impl FnMut(&str, &syn::File) -> Result<()>,
) -> Result<PathBuf> {
    let (root, _) = counted_files(
        &paths::run_cargo_metadata(&["--no-deps"])?,
        Some(&mut visit),
    )?;
    Ok(root)
}

/// Checking no files at all means the walk is broken, not that the tree is
/// clean, so it must not read as a pass.
fn outcome_of(files: &[(String, usize)], limit: usize) -> Result<Outcome> {
    if files.is_empty() {
        bail!("found no source files to measure; the module walk is broken, not the tree");
    }
    Ok(Outcome {
        checked: files.len(),
        offenders: offenders(files, limit),
    })
}

/// Files strictly over `limit`, largest first.
fn offenders(files: &[(String, usize)], limit: usize) -> Vec<Offender> {
    let mut over: Vec<Offender> = files
        .iter()
        .filter(|(_, lines)| *lines > limit)
        .map(|(path, lines)| Offender {
            path: path.clone(),
            lines: *lines,
        })
        .collect();
    over.sort_by(|a, b| b.lines.cmp(&a.lines).then_with(|| a.path.cmp(&b.path)));
    over
}

#[derive(Deserialize)]
struct Metadata {
    workspace_root: PathBuf,
    packages: Vec<MetaPackage>,
}

#[derive(Deserialize)]
struct MetaPackage {
    manifest_path: PathBuf,
    targets: Vec<MetaTarget>,
}

#[derive(Deserialize)]
struct MetaTarget {
    kind: Vec<String>,
    src_path: PathBuf,
}

/// A workspace package: where its sources live and the files its module trees
/// start from.
struct Package {
    src_dir: PathBuf,
    roots: Vec<PathBuf>,
}

impl From<&MetaPackage> for Package {
    fn from(package: &MetaPackage) -> Self {
        let dir = package
            .manifest_path
            .parent()
            .unwrap_or_else(|| Path::new(""));
        Self {
            src_dir: dir.join("src"),
            roots: package
                .targets
                .iter()
                .filter(|target| target.kind.iter().any(|k| ROOT_KINDS.contains(&k.as_str())))
                .map(|target| target.src_path.clone())
                .collect(),
        }
    }
}

/// A package name, and each source file its module tree reaches with whether it
/// is reached through at least one test gate.
#[cfg(test)]
pub(crate) type ReachedPackage = (String, Vec<(PathBuf, bool)>);

/// Every `.rs` file each workspace package's targets reach (test-gated files,
/// and the files of a package under a `tests/` directory such as
/// `tests/e2e-cucumber`, included — unlike the size count), by package name,
/// with whether the file is reached through a test-gated `mod` declaration
/// (`#[cfg(test)] mod x;`, or any file below one), or through a file whose own
/// `#![cfg(test)]` gates it: the walk passes that gate on to the file's
/// children. A file reached both through a gate and without one is listed as
/// gated. The flag does not reflect a file's own `#![cfg(test)]` on that file
/// itself: a caller that needs it reads the file's inner attributes. It exists
/// for the `e2e-test-hooks` contract in `workflow_contract.rs`, which must
/// follow the module tree this check walks — including `#[path]` modules and
/// files one package loads from another's directory — rather than guess a
/// file's package and gating from where it sits.
///
/// The walk starts only from library, binary, proc-macro and build-script
/// targets, so integration tests under a package's `tests/` directory are not
/// listed.
#[cfg(test)]
pub(crate) fn reached_source_files() -> Result<Vec<ReachedPackage>> {
    reached_source_files_in(&paths::run_cargo_metadata(&["--no-deps"])?)
}

/// [`reached_source_files`] on one `cargo metadata --no-deps` document, so a
/// test can feed it a workspace of its own.
#[cfg(test)]
fn reached_source_files_in(stdout: &[u8]) -> Result<Vec<ReachedPackage>> {
    #[derive(Deserialize)]
    struct NamedPackage {
        name: String,
        #[serde(flatten)]
        package: MetaPackage,
    }
    #[derive(Deserialize)]
    struct NamedMetadata {
        workspace_root: PathBuf,
        packages: Vec<NamedPackage>,
    }
    let metadata: NamedMetadata =
        serde_json::from_slice(stdout).context("failed to parse `cargo metadata` output")?;
    let mut reached = Vec::new();
    for named in &metadata.packages {
        let mut walk = Walk {
            root: normalize(&metadata.workspace_root),
            counted: Vec::new(),
            counted_files: BTreeSet::new(),
            reached_files: BTreeSet::new(),
            seen: BTreeSet::new(),
            sink: None,
        };
        for target_root in &Package::from(&named.package).roots {
            walk.visit(target_root, true, false)?;
        }
        let mut files: std::collections::BTreeMap<PathBuf, bool> =
            std::collections::BTreeMap::new();
        for (file, _, gated) in walk.seen {
            *files.entry(file).or_default() |= gated;
        }
        reached.push((named.name.clone(), files.into_iter().collect()));
    }
    Ok(reached)
}

/// Production line count of every source file in `packages`, keyed by its path
/// relative to `root` with `/` separators.
fn collect(
    root: &Path,
    packages: &[Package],
    sink: Option<FileSink<'_>>,
) -> Result<Vec<(String, usize)>> {
    let mut walk = Walk {
        root: normalize(root),
        counted: Vec::new(),
        counted_files: BTreeSet::new(),
        reached_files: BTreeSet::new(),
        seen: BTreeSet::new(),
        sink,
    };
    for package in packages {
        for target_root in &package.roots {
            walk.visit(target_root, true, false)?;
        }
    }

    let mut stray = Vec::new();
    for package in packages {
        for file in rust_files_under(&package.src_dir)? {
            let file = normalize(&file);
            let shown = walk.relative(&file)?;
            if !walk.reached(&file) && !is_excluded(&shown) {
                stray.push(shown);
            }
        }
    }
    if !stray.is_empty() {
        stray.sort();
        bail!(
            "source file(s) that no `mod` declaration reaches, so they would escape the size count \
             (declare them with a plain `mod`, or delete them; a file loaded only by `include!` or \
             by a `mod` inside a macro body is not reached either):\n  {}",
            stray.join("\n  ")
        );
    }

    walk.counted.sort();
    Ok(walk.counted)
}

struct Walk<'a> {
    root: PathBuf,
    counted: Vec<(String, usize)>,
    /// Files already counted, so a file loaded twice is charged once.
    counted_files: BTreeSet<PathBuf>,
    /// Files some declaration reaches, gated or not.
    reached_files: BTreeSet<PathBuf>,
    /// Visits already made, keyed by file, `mod_rs_like` and gating. The same file
    /// can be declared twice, for example by `#[path]` alias, and then its child
    /// modules resolve differently each way; it can also be declared once behind a
    /// test gate and once not, and must still be counted.
    seen: BTreeSet<(PathBuf, bool, bool)>,
    /// Called once with each file when it is counted, while its tree is at hand.
    sink: Option<FileSink<'a>>,
}

impl Walk<'_> {
    /// `file` relative to the workspace root, with `/` separators. A file outside
    /// the root is an error, never a path that is tested as it stands, because
    /// the test-only directory rule reads these components.
    fn relative(&self, file: &Path) -> Result<String> {
        let relative = file.strip_prefix(&self.root).with_context(|| {
            format!(
                "{} is outside the workspace root {}",
                file.display(),
                self.root.display()
            )
        })?;
        Ok(relative.to_string_lossy().replace('\\', "/"))
    }

    fn reached(&self, file: &Path) -> bool {
        self.reached_files.contains(file)
    }

    /// Visit `file`: count it unless it is test-only, then follow its external
    /// `mod` declarations. `mod_rs_like` is true for a target root, a `mod.rs`, and
    /// a file loaded by `#[path]`, whose child modules sit beside it rather than in
    /// a directory named after it. Everything below a gated file is gated.
    fn visit(&mut self, file: &Path, mod_rs_like: bool, gated: bool) -> Result<()> {
        let file = normalize(file);
        if !self.seen.insert((file.clone(), mod_rs_like, gated)) {
            return Ok(());
        }
        self.reached_files.insert(file.clone());
        let shown = self.relative(&file)?;
        let source =
            fs::read_to_string(&file).with_context(|| format!("failed to read {shown}"))?;
        let (parsed, analysis) =
            analyze_file(&source).with_context(|| format!("failed to parse {shown}"))?;

        let gated = gated || analysis.gated_file;
        if !gated && !is_excluded(&shown) && self.counted_files.insert(file.clone()) {
            let total = source.lines().count();
            self.counted
                .push((shown.clone(), production_lines(total, &analysis)));
            if let Some(sink) = self.sink.as_mut() {
                sink(&shown, &parsed)?;
            }
        }

        for child in &analysis.children {
            let path =
                resolve_child(&file, mod_rs_like, child).with_context(|| format!("in {shown}"))?;
            let child_mod_rs_like =
                child.path_attr.is_some() || path.file_name().is_some_and(|n| n == "mod.rs");
            self.visit(&path, child_mod_rs_like, gated || child.gated)?;
        }
        Ok(())
    }
}

/// Whether a root-relative `/` path is under a test-only directory. Only the
/// directories above a package's `src/` count: a module directory inside `src/`
/// that happens to be called `examples` is production code unless it is gated.
fn is_excluded(relative: &str) -> bool {
    relative
        .split('/')
        .take_while(|component| *component != "src")
        .any(|component| EXCLUDED_DIRS.contains(&component))
}

/// The file a `mod name;` declaration refers to.
fn resolve_child(parent: &Path, parent_mod_rs_like: bool, child: &Child) -> Result<PathBuf> {
    let dir = parent.parent().unwrap_or_else(|| Path::new(""));
    // The directory the children are looked up in, built the way rustc builds it:
    // a non-`mod.rs` file owes a directory named after it, but it is only added
    // when an ordinary inline block (or the declaration itself) goes below it. A
    // `#[path]` on an inline block starts again from the file's own directory.
    let mut base = dir.to_path_buf();
    let mut owed_stem = if parent_mod_rs_like {
        None
    } else {
        Some(parent.file_stem().unwrap_or_default().to_owned())
    };
    for block in &child.inline {
        match block {
            InlineDir::Named(name) => {
                if let Some(stem) = owed_stem.take() {
                    base.push(stem);
                }
                base.push(name);
            }
            InlineDir::Path(path) => {
                base.push(path);
                owed_stem = None;
            }
        }
    }

    if let Some(attr) = &child.path_attr {
        return Ok(normalize(&base.join(attr)));
    }
    if let Some(stem) = owed_stem {
        base.push(stem);
    }

    let flat = base.join(format!("{}.rs", child.name));
    let nested = base.join(&child.name).join("mod.rs");
    match (flat.is_file(), nested.is_file()) {
        (true, false) => Ok(flat),
        (false, true) => Ok(nested),
        (true, true) => bail!(
            "`mod {}` is ambiguous: both {} and {} exist",
            child.name,
            flat.display(),
            nested.display()
        ),
        (false, false) => bail!(
            "`mod {};` has no file: looked for {} and {}",
            child.name,
            flat.display(),
            nested.display()
        ),
    }
}

/// Resolve `.` and `..` lexically, so `a/b/../c` and `a/c` name one file.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Every `.rs` file under `dir`, at any depth, in no particular order. A
/// directory or entry that cannot be read is an error; a `dir` that does not
/// exist yields no files.
pub(crate) fn rust_files_under(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    if !dir.is_dir() {
        return Ok(found);
    }
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in
            fs::read_dir(&next).with_context(|| format!("failed to read {}", next.display()))?
        {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                found.push(path);
            }
        }
    }
    Ok(found)
}

/// What parsing one file yields.
#[derive(Default)]
struct Analysis {
    /// The file opens with `#![cfg(test)]` (or another test-only inner cfg).
    gated_file: bool,
    /// 1-based inclusive line ranges covered by test-gated items.
    test_ranges: Vec<(usize, usize)>,
    /// External `mod x;` declarations, in source order.
    children: Vec<Child>,
}

struct Child {
    name: String,
    path_attr: Option<String>,
    /// The inline `mod a { .. }` blocks the declaration sits in, outermost first.
    inline: Vec<InlineDir>,
    gated: bool,
}

/// How an inline module block contributes to the directory its children live in.
#[derive(Clone)]
enum InlineDir {
    /// An ordinary block: the directory is named after the module.
    Named(String),
    /// A block with `#[path = ".."]`: the attribute value names the directory, and
    /// it starts from the directory of the source file, not from a directory named
    /// after a non-`mod.rs` file.
    Path(String),
}

#[cfg(test)]
fn analyze(source: &str) -> Result<Analysis> {
    analyze_file(source).map(|(_, analysis)| analysis)
}

/// What parsing `source` yields, and the syntax tree it parsed.
fn analyze_file(source: &str) -> Result<(syn::File, Analysis)> {
    let file =
        syn::parse_file(source).map_err(|e| anyhow!("{e} (line {})", e.span().start().line))?;
    let mut analysis = Analysis {
        gated_file: attrs_are_test_gated(&file.attrs)?,
        ..Analysis::default()
    };
    walk_items(&file.items, &mut Vec::new(), false, &mut analysis)?;
    Ok((file, analysis))
}

/// Collect the gated line ranges and the external module declarations under
/// `items`. `gated` is true inside a gated item: it is already covered by that
/// item's range, but a `mod x;` inside it still has to be recorded as gated so
/// that its file is known to be reached.
fn walk_items(
    items: &[Item],
    inline: &mut Vec<InlineDir>,
    gated: bool,
    analysis: &mut Analysis,
) -> Result<()> {
    for item in items {
        let item_gated = gated || attrs_are_test_gated(item_attrs(item))?;
        if item_gated && !gated {
            analysis.test_ranges.push(lines_of(item));
        }
        match item {
            Item::Mod(module) => match &module.content {
                Some((_, inner)) => {
                    inline.push(match path_attribute(&module.attrs)? {
                        Some(path) => InlineDir::Path(path),
                        None => InlineDir::Named(module.ident.unraw().to_string()),
                    });
                    walk_items(inner, inline, item_gated, analysis)?;
                    inline.pop();
                }
                None => analysis.children.push(Child {
                    name: module.ident.unraw().to_string(),
                    path_attr: path_attribute(&module.attrs)?,
                    inline: inline.clone(),
                    gated: item_gated,
                }),
            },
            Item::Impl(imp) if !item_gated => {
                for member in &imp.items {
                    if attrs_are_test_gated(impl_item_attrs(member))? {
                        analysis.test_ranges.push(lines_of(member));
                    }
                }
            }
            Item::Trait(tr) if !item_gated => {
                for member in &tr.items {
                    if attrs_are_test_gated(trait_item_attrs(member))? {
                        analysis.test_ranges.push(lines_of(member));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn lines_of(node: &impl Spanned) -> (usize, usize) {
    let span = node.span();
    (span.start().line, span.end().line)
}

/// Lines of the file not covered by a gated range. Two gated items can share a
/// line, so ranges are merged before they are subtracted.
fn production_lines(total: usize, analysis: &Analysis) -> usize {
    if analysis.gated_file {
        return 0;
    }
    let mut ranges = analysis.test_ranges.clone();
    ranges.sort_unstable();
    let mut covered = 0;
    let mut end_so_far = 0;
    for (start, end) in ranges {
        let end = end.min(total);
        let start = start.max(end_so_far + 1);
        if start <= end {
            covered += end - start + 1;
            end_so_far = end;
        }
    }
    total - covered
}

/// Production lines of one file's source text.
#[cfg(test)]
fn production_lines_of(source: &str) -> Result<usize> {
    Ok(production_lines(source.lines().count(), &analyze(source)?))
}

fn path_attribute(attrs: &[Attribute]) -> Result<Option<String>> {
    for attr in attrs {
        if !attr.path().is_ident("path") {
            continue;
        }
        if let Meta::NameValue(name_value) = &attr.meta
            && let Expr::Lit(ExprLit {
                lit: Lit::Str(path),
                ..
            }) = &name_value.value
        {
            return Ok(Some(path.value()));
        }
        bail!("cannot read a `#[path]` attribute that is not `path = \"..\"`");
    }
    Ok(None)
}

/// Whether any attribute makes an item exist only in test builds.
pub(crate) fn attrs_are_test_gated(attrs: &[Attribute]) -> Result<bool> {
    for attr in attrs {
        let path = attr.path();
        if path.is_ident("cfg") {
            let predicate: CfgTerm = attr
                .parse_args()
                .map_err(|e| anyhow!("cannot parse a `#[cfg(..)]` predicate: {e}"))?;
            if cfg_is_test_only(&predicate)? {
                return Ok(true);
            }
        } else if path
            .segments
            .last()
            .is_some_and(|segment| segment.ident == "test")
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// One cfg predicate, or one term of `all(..)`/`any(..)`. The literals `true` and
/// `false` are keywords, so `syn` does not read them as a [`Meta`]; they are
/// accepted here and never make an item test-only.
struct CfgTerm(Option<Meta>);

impl Parse for CfgTerm {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        if input.peek(LitBool) {
            input.parse::<LitBool>()?;
            Ok(Self(None))
        } else {
            input.parse().map(|meta| Self(Some(meta)))
        }
    }
}

/// Whether a cfg predicate can only hold in a test build.
fn cfg_is_test_only(predicate: &CfgTerm) -> Result<bool> {
    let CfgTerm(Some(predicate)) = predicate else {
        return Ok(false);
    };
    let Meta::List(list) = predicate else {
        return Ok(matches!(predicate, Meta::Path(path) if path.is_ident("test")));
    };
    let combinator = if list.path.is_ident("all") {
        true
    } else if list.path.is_ident("any") {
        false
    } else {
        return Ok(false);
    };
    let terms = list
        .parse_args_with(Punctuated::<CfgTerm, Token![,]>::parse_terminated)
        .map_err(|e| anyhow!("cannot parse a cfg combinator's terms: {e}"))?;
    if combinator {
        for term in &terms {
            if cfg_is_test_only(term)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    for term in &terms {
        if !cfg_is_test_only(term)? {
            return Ok(false);
        }
    }
    Ok(!terms.is_empty())
}

pub(crate) fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(i) => &i.attrs,
        Item::Enum(i) => &i.attrs,
        Item::ExternCrate(i) => &i.attrs,
        Item::Fn(i) => &i.attrs,
        Item::ForeignMod(i) => &i.attrs,
        Item::Impl(i) => &i.attrs,
        Item::Macro(i) => &i.attrs,
        Item::Mod(i) => &i.attrs,
        Item::Static(i) => &i.attrs,
        Item::Struct(i) => &i.attrs,
        Item::Trait(i) => &i.attrs,
        Item::TraitAlias(i) => &i.attrs,
        Item::Type(i) => &i.attrs,
        Item::Union(i) => &i.attrs,
        Item::Use(i) => &i.attrs,
        _ => &[],
    }
}

pub(crate) fn impl_item_attrs(item: &ImplItem) -> &[Attribute] {
    match item {
        ImplItem::Const(i) => &i.attrs,
        ImplItem::Fn(i) => &i.attrs,
        ImplItem::Type(i) => &i.attrs,
        ImplItem::Macro(i) => &i.attrs,
        _ => &[],
    }
}

pub(crate) fn trait_item_attrs(item: &TraitItem) -> &[Attribute] {
    match item {
        TraitItem::Const(i) => &i.attrs,
        TraitItem::Fn(i) => &i.attrs,
        TraitItem::Type(i) => &i.attrs,
        TraitItem::Macro(i) => &i.attrs,
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` one-line production items.
    fn filler(n: usize) -> String {
        (0..n).fold(String::new(), |mut text, i| {
            let _ = writeln!(text, "fn f{i}() {{}}");
            text
        })
    }

    fn write(root: &Path, relative: &str, text: &str) {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().expect("a file has a parent")).expect("create dirs");
        fs::write(path, text).expect("write fixture");
    }

    /// One package whose only target root is `src/lib.rs`.
    fn lib_package(root: &Path) -> Vec<Package> {
        vec![Package {
            src_dir: root.join("src"),
            roots: vec![root.join("src/lib.rs")],
        }]
    }

    fn counted(root: &Path) -> Result<Vec<(String, usize)>> {
        collect(root, &lib_package(root), None)
    }

    // --- counting rules -----------------------------------------------------

    #[test]
    fn an_inline_test_module_is_not_counted() {
        let source = format!(
            "{}#[cfg(test)]\nmod tests {{\n{}}}\n",
            filler(1200),
            filler(900)
        );
        assert_eq!(production_lines_of(&source).unwrap(), 1200);
    }

    #[test]
    fn a_test_module_gated_on_all_test_and_unix_is_not_counted() {
        let source = format!(
            "{}#[cfg(all(test, unix))]\nmod tests {{\n{}}}\n",
            filler(1200),
            filler(900)
        );
        assert_eq!(production_lines_of(&source).unwrap(), 1200);
    }

    /// The spelling the workspace's `unwrap_used`/`expect_used` policy asks for
    /// (see `clippy.toml`): clippy only exempts a literal `#[cfg(test)]`, so a
    /// platform-gated test module stacks it over a separate `#[cfg(unix)]`.
    #[test]
    fn a_test_module_gated_on_stacked_test_and_unix_attributes_is_not_counted() {
        let source = format!(
            "{}#[cfg(test)]\n#[cfg(unix)]\nmod tests {{\n{}}}\n",
            filler(1200),
            filler(900)
        );
        assert_eq!(production_lines_of(&source).unwrap(), 1200);
    }

    #[test]
    fn a_cfg_that_can_hold_outside_test_builds_is_counted() {
        for gate in [
            "any(test, unix)",
            "not(test)",
            "unix",
            "all(unix, not(test))",
        ] {
            let source = format!("#[cfg({gate})]\nmod m {{\n{}}}\n", filler(10));
            assert_eq!(production_lines_of(&source).unwrap(), 13, "cfg({gate})");
        }
    }

    #[test]
    fn braces_and_cfg_text_inside_literals_and_comments_do_not_change_the_count() {
        let source = "\
fn a() -> &'static str { \"}}}} #[cfg(test)] mod t {\" }
const RAW: &str = r#\"
} }
#[cfg(test)]
mod tests {
\"#;
// #[cfg(test)] mod nope {
/* #[cfg(test)]
mod nope2 { */
fn b() {}
";
        assert_eq!(production_lines_of(source).unwrap(), source.lines().count());
    }

    #[test]
    fn a_doc_comment_on_a_gated_item_goes_with_it() {
        let source = format!(
            "{}/// Helpers.\n#[cfg(test)]\nmod tests {{\n}}\n",
            filler(5)
        );
        assert_eq!(production_lines_of(&source).unwrap(), 5);
    }

    #[test]
    fn gated_functions_uses_and_members_are_not_counted() {
        let source = "\
fn real() {}
#[cfg(test)]
use std::fmt;
#[cfg(test)]
fn helper() {
    let _ = 1;
}
#[test]
fn a_test() {}
#[tokio::test]
async fn an_async_test() {}
struct S;
impl S {
    fn keep(&self) {}
    #[cfg(test)]
    fn only_in_tests(&self) {
        let _ = 2;
    }
}
trait T {
    fn kept();
    #[cfg(test)]
    fn gated();
}
";
        // real, struct S, the impl without its gated fn (3 lines), the trait
        // without its gated fn (3 lines).
        assert_eq!(production_lines_of(source).unwrap(), 1 + 1 + 3 + 3);
    }

    #[test]
    fn a_gated_item_inside_a_gated_item_is_subtracted_once() {
        let source = format!(
            "{}#[cfg(test)]\nmod outer {{\n#[cfg(test)]\nmod inner {{\n{}}}\n}}\n",
            filler(7),
            filler(20)
        );
        assert_eq!(production_lines_of(&source).unwrap(), 7);
    }

    #[test]
    fn gated_items_sharing_a_line_cover_it_once() {
        let source = "#[cfg(test)] fn a() {} #[cfg(test)] fn b() {}\nfn real() {}\n";
        assert_eq!(production_lines_of(source).unwrap(), 1);
    }

    #[test]
    fn an_inner_cfg_test_attribute_makes_the_whole_file_test_only() {
        let source = format!("#![cfg(test)]\n{}", filler(50));
        assert_eq!(production_lines_of(&source).unwrap(), 0);
    }

    #[test]
    fn a_file_that_does_not_parse_is_an_error_not_a_skip() {
        let error = production_lines_of("fn broken( {\n").unwrap_err();
        assert!(format!("{error:#}").contains("line 1"), "{error:#}");
    }

    #[test]
    fn the_cfg_evaluator_only_accepts_what_holds_solely_in_test_builds() {
        let table = [
            ("test", true),
            ("all(test, unix)", true),
            ("all(unix, test)", true),
            ("all(test, feature = \"x\")", true),
            ("all(unix, windows)", false),
            ("any(test)", true),
            ("any(test, test)", true),
            ("any(test, unix)", false),
            ("any()", false),
            ("not(test)", false),
            ("all(unix, not(test))", false),
            ("feature = \"test\"", false),
            ("unix", false),
            ("true", false),
            ("false", false),
            ("all(true, test)", true),
            ("all(test, false)", true),
            ("all(true, unix)", false),
            ("any(false, test)", false),
            ("any(true, test)", false),
            ("not(true)", false),
        ];
        for (text, expected) in table {
            let term: CfgTerm = syn::parse_str(text).unwrap();
            assert_eq!(cfg_is_test_only(&term).unwrap(), expected, "cfg({text})");
        }
    }

    #[test]
    fn items_behind_cfg_true_and_cfg_false_are_counted_not_errors() {
        for gate in ["true", "false", "all(true, unix)", "any(false, test)"] {
            let source = format!("#[cfg({gate})]\nmod m {{\n{}}}\n", filler(10));
            assert_eq!(production_lines_of(&source).unwrap(), 13, "cfg({gate})");
        }
        let source = format!("#[cfg(all(true, test))]\nmod m {{\n{}}}\n", filler(10));
        assert_eq!(production_lines_of(&source).unwrap(), 0);
    }

    #[test]
    fn a_conditional_path_attribute_is_not_read_and_fails_loudly() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "#[cfg_attr(unix, path = \"other.rs\")]\nmod x;\n",
        );
        write(dir.path(), "src/other.rs", "fn a() {}\n");
        let error = format!("{:#}", counted(dir.path()).unwrap_err());
        assert!(error.contains("`mod x;` has no file"), "{error}");
    }

    // --- the limit ----------------------------------------------------------

    #[test]
    fn a_file_of_exactly_the_limit_passes_and_one_line_more_fails() {
        let files = [
            ("at_limit.rs".to_string(), MAX_PRODUCTION_LINES),
            ("over.rs".to_string(), MAX_PRODUCTION_LINES + 1),
        ];
        assert_eq!(
            offenders(&files, MAX_PRODUCTION_LINES),
            vec![Offender {
                path: "over.rs".to_string(),
                lines: MAX_PRODUCTION_LINES + 1,
            }]
        );
    }

    #[test]
    fn a_real_file_just_over_the_limit_is_reported_by_name_with_its_count() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", &filler(MAX_PRODUCTION_LINES + 1));
        let files = counted(dir.path()).unwrap();
        let over = offenders(&files, MAX_PRODUCTION_LINES);
        assert_eq!(over.len(), 1);
        let text = failed_text(&Outcome {
            checked: files.len(),
            offenders: over,
        });
        assert!(
            text.contains("src/lib.rs: 1501 production lines (1 over)"),
            "{text}"
        );

        write(dir.path(), "src/lib.rs", &filler(MAX_PRODUCTION_LINES));
        let files = counted(dir.path()).unwrap();
        assert!(offenders(&files, MAX_PRODUCTION_LINES).is_empty());
    }

    // The CI step and the pre-commit hook both block on this exit status, so it is
    // asserted here with the offender the error names.
    #[test]
    fn an_offender_fails_the_check_and_a_clean_tree_passes() {
        let clean = Outcome {
            checked: 3,
            offenders: Vec::new(),
        };
        assert!(verdict(clean).is_ok());

        let over = Outcome {
            checked: 3,
            offenders: vec![Offender {
                path: "src/big.rs".to_string(),
                lines: MAX_PRODUCTION_LINES + 1,
            }],
        };
        let error = format!("{:#}", verdict(over).unwrap_err());
        assert!(
            error.contains("src/big.rs: 1501 production lines (1 over)"),
            "{error}"
        );
    }

    fn repo_file(relative: &str) -> String {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        fs::read_to_string(root.join(relative)).unwrap()
    }

    // The failure text gives remediation advice, so this asserts the advice
    // together with the rule it points at: the document exists and states it.
    #[test]
    fn the_failure_text_points_at_a_split_rule_the_document_states() {
        let text = failed_text(&Outcome {
            checked: 1,
            offenders: vec![Offender {
                path: "src/big.rs".to_string(),
                lines: MAX_PRODUCTION_LINES + 1,
            }],
        });
        assert!(text.contains(SPLIT_RULE_DOC), "{text}");
        assert!(text.contains("same PR"), "{text}");
        assert!(text.contains("pure move"), "{text}");
        assert!(text.contains("tests moving along with the code"), "{text}");

        let doc = repo_file(SPLIT_RULE_DOC);
        assert!(
            doc.contains("splits it in the same change"),
            "{SPLIT_RULE_DOC}"
        );
        assert!(doc.contains("a pure move"), "{SPLIT_RULE_DOC}");
        assert!(
            doc.contains("the tests moving with the code"),
            "{SPLIT_RULE_DOC}"
        );
    }

    // The docs say the check blocks merges, and the hook comment calls itself the
    // local mirror of this step. Both rest on this step being the bare strict command.
    #[test]
    fn the_ci_step_runs_the_strict_check_with_no_non_blocking_wrapper() {
        let workflow = repo_file(".github/workflows/ci.yml");
        let start = workflow
            .find("- name: Source files are within the module-size limit")
            .expect("the module-size step is in ci.yml");
        let step = &workflow[start..];
        let step = &step[..step[1..]
            .find("\n      - name:")
            .map_or(step.len(), |n| n + 1)];
        assert!(
            step.lines()
                .any(|line| line.trim() == "run: cargo xtask check-module-size"),
            "{step}"
        );
        assert!(!step.contains("continue-on-error"), "{step}");
    }

    #[test]
    fn offenders_are_listed_largest_first() {
        let files = [
            ("b.rs".to_string(), 1600),
            ("a.rs".to_string(), 1600),
            ("c.rs".to_string(), 1900),
        ];
        let paths: Vec<String> = offenders(&files, 1500)
            .into_iter()
            .map(|o| o.path)
            .collect();
        assert_eq!(paths, ["c.rs", "a.rs", "b.rs"]);
    }

    // --- which files count --------------------------------------------------

    #[test]
    fn an_external_test_module_is_neither_counted_nor_charged_to_its_parent() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "fn real() {}\n#[cfg(test)]\nmod tests;\n",
        );
        write(dir.path(), "src/tests.rs", &filler(3000));
        let files = counted(dir.path()).unwrap();
        assert_eq!(files, [("src/lib.rs".to_string(), 1)]);
    }

    #[test]
    fn an_external_module_gated_on_all_test_and_unix_with_a_path_is_not_counted() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "fn real() {}\n#[cfg(all(test, unix))]\n#[path = \"../shared/props.rs\"]\nmod props;\n",
        );
        write(dir.path(), "shared/props.rs", &filler(3000));
        let files = counted(dir.path()).unwrap();
        assert_eq!(files, [("src/lib.rs".to_string(), 1)]);
    }

    #[test]
    fn an_external_module_gated_on_stacked_test_and_unix_attributes_is_not_counted() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "fn real() {}\n#[cfg(test)]\n#[cfg(unix)]\nmod props;\n",
        );
        write(dir.path(), "src/props.rs", &filler(3000));
        let files = counted(dir.path()).unwrap();
        assert_eq!(files, [("src/lib.rs".to_string(), 1)]);
    }

    #[test]
    fn modules_below_a_gated_file_are_reached_and_not_counted() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "#[cfg(test)]\nmod t;\n");
        write(dir.path(), "src/t.rs", "mod u;\n");
        write(dir.path(), "src/t/u.rs", &filler(2000));
        let files = counted(dir.path()).unwrap();
        assert_eq!(files, [("src/lib.rs".to_string(), 0)]);
    }

    #[test]
    fn an_external_module_inside_a_gated_inline_module_is_not_counted() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "fn real() {}\n#[cfg(test)]\nmod harness {\n    mod cases;\n}\n",
        );
        write(dir.path(), "src/harness/cases.rs", &filler(3000));
        let files = counted(dir.path()).unwrap();
        assert_eq!(files, [("src/lib.rs".to_string(), 1)]);
    }

    #[test]
    fn child_modules_resolve_the_way_rustc_resolves_them() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "mod flat;\nmod nested;\nmod a {\n    mod inline_child;\n}\n",
        );
        write(dir.path(), "src/flat.rs", "mod below_flat;\n");
        write(dir.path(), "src/flat/below_flat.rs", "fn x() {}\n");
        write(dir.path(), "src/nested/mod.rs", "mod beside_mod_rs;\n");
        write(dir.path(), "src/nested/beside_mod_rs.rs", "fn y() {}\n");
        write(dir.path(), "src/a/inline_child.rs", "fn z() {}\n");
        let names: Vec<String> = counted(dir.path())
            .unwrap()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(
            names,
            [
                "src/a/inline_child.rs",
                "src/flat.rs",
                "src/flat/below_flat.rs",
                "src/lib.rs",
                "src/nested/beside_mod_rs.rs",
                "src/nested/mod.rs",
            ]
        );
    }

    #[test]
    fn a_file_under_a_tests_directory_is_not_a_source_file() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "tests/harness/src/lib.rs", &filler(4000));
        let packages = vec![Package {
            src_dir: dir.path().join("tests/harness/src"),
            roots: vec![dir.path().join("tests/harness/src/lib.rs")],
        }];
        assert!(collect(dir.path(), &packages, None).unwrap().is_empty());
    }

    #[test]
    fn a_path_attribute_inside_an_inline_module_resolves_against_the_module_directory() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "mod a {\n    #[path = \"x.rs\"]\n    mod y;\n}\n",
        );
        write(dir.path(), "src/a/x.rs", "fn x() {}\n");
        let names: Vec<String> = counted(dir.path())
            .unwrap()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(names, ["src/a/x.rs", "src/lib.rs"]);
    }

    #[test]
    fn children_of_a_file_loaded_by_path_sit_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "#[path = \"other/imp.rs\"]\nmod imp;\n",
        );
        write(dir.path(), "src/other/imp.rs", "mod below;\n");
        write(dir.path(), "src/other/below.rs", "fn b() {}\n");
        let names: Vec<String> = counted(dir.path())
            .unwrap()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(
            names,
            ["src/lib.rs", "src/other/below.rs", "src/other/imp.rs"]
        );
    }

    #[test]
    fn a_path_attribute_on_an_inline_module_names_the_directory_of_its_children() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "#[path = \"custom\"]\nmod api {\n    mod child;\n}\n",
        );
        write(dir.path(), "src/custom/child.rs", "fn c() {}\n");
        let names: Vec<String> = counted(dir.path())
            .unwrap()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(names, ["src/custom/child.rs", "src/lib.rs"]);
    }

    #[test]
    fn inline_blocks_below_a_non_mod_rs_file_resolve_the_way_rustc_does() {
        // Each layout was checked against rustc: the child is found at exactly the
        // file listed, and nowhere else.
        let layouts: [(&str, &str); 4] = [
            // `#[path]` on the block starts from the file's own directory, not
            // from a directory named after the file.
            (
                "#[path = \"custom\"]\nmod api {\n    mod child;\n}\n",
                "src/custom/child.rs",
            ),
            // An ordinary block first owes the file's directory, then the path.
            (
                "mod a {\n    #[path = \"custom\"]\n    mod api {\n        mod child;\n    }\n}\n",
                "src/outer/a/custom/child.rs",
            ),
            // A `#[path]` block, then an ordinary one below it.
            (
                "#[path = \"custom\"]\nmod api {\n    mod inner {\n        mod child;\n    }\n}\n",
                "src/custom/inner/child.rs",
            ),
            // A `#[path]` child inside a `#[path]` block starts from that block.
            (
                "#[path = \"custom\"]\nmod api {\n    #[path = \"x.rs\"]\n    mod child;\n}\n",
                "src/custom/x.rs",
            ),
        ];
        for (outer, child_file) in layouts {
            let dir = tempfile::tempdir().unwrap();
            write(dir.path(), "src/lib.rs", "mod outer;\n");
            write(dir.path(), "src/outer.rs", outer);
            write(dir.path(), child_file, "fn c() {}\n");
            let names: Vec<String> = counted(dir.path())
                .unwrap_or_else(|e| panic!("{outer:?}: {e:#}"))
                .into_iter()
                .map(|(path, _)| path)
                .collect();
            assert!(
                names.contains(&child_file.to_string()),
                "{outer:?}: {names:?}"
            );
        }
    }

    #[test]
    fn a_file_loaded_two_ways_resolves_its_children_both_ways_in_either_order() {
        for lib in [
            "#[path = \"foo.rs\"]\nmod alias;\nmod foo;\n",
            "mod foo;\n#[path = \"foo.rs\"]\nmod alias;\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            write(dir.path(), "src/lib.rs", lib);
            write(dir.path(), "src/foo.rs", "mod child;\n");
            write(dir.path(), "src/child.rs", &filler(1600));
            write(dir.path(), "src/foo/child.rs", &filler(1700));
            let files = counted(dir.path()).unwrap();
            assert!(
                files.contains(&("src/child.rs".to_string(), 1600)),
                "{lib:?}: {files:?}"
            );
            assert!(
                files.contains(&("src/foo/child.rs".to_string(), 1700)),
                "{lib:?}: {files:?}"
            );
            assert_eq!(
                files
                    .iter()
                    .filter(|(path, _)| path == "src/foo.rs")
                    .count(),
                1,
                "a file loaded twice is counted once: {files:?}"
            );
        }
    }

    #[test]
    fn a_test_gated_alias_of_a_file_does_not_change_which_children_count() {
        for lib in [
            "#[cfg(test)]\n#[path = \"foo.rs\"]\nmod alias;\nmod foo;\n",
            "mod foo;\n#[cfg(test)]\n#[path = \"foo.rs\"]\nmod alias;\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            write(dir.path(), "src/lib.rs", lib);
            write(dir.path(), "src/foo.rs", "mod child;\n");
            write(dir.path(), "src/child.rs", &filler(3000));
            write(dir.path(), "src/foo/child.rs", &filler(1700));
            let files = counted(dir.path()).unwrap();
            assert!(
                files.contains(&("src/foo/child.rs".to_string(), 1700)),
                "{lib:?}: {files:?}"
            );
            assert!(
                !files.iter().any(|(path, _)| path == "src/child.rs"),
                "the gated alias's child is test-only: {lib:?}: {files:?}"
            );
        }
    }

    #[test]
    fn a_file_declared_both_behind_a_test_gate_and_not_is_counted_in_either_order() {
        for lib in [
            "#[cfg(test)]\n#[path = \"foo.rs\"]\nmod foo_t;\nmod foo;\n",
            "mod foo;\n#[cfg(test)]\n#[path = \"foo.rs\"]\nmod foo_t;\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            write(dir.path(), "src/lib.rs", lib);
            write(dir.path(), "src/foo.rs", &filler(2000));
            let files = counted(dir.path()).unwrap();
            assert!(
                files.contains(&("src/foo.rs".to_string(), 2000)),
                "{lib:?}: {files:?}"
            );
        }
    }

    #[test]
    fn a_module_directory_named_like_a_test_directory_inside_src_is_still_counted() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "mod examples;\n");
        write(dir.path(), "src/examples/mod.rs", &filler(1600));
        let files = counted(dir.path()).unwrap();
        assert!(
            files.contains(&("src/examples/mod.rs".to_string(), 1600)),
            "{files:?}"
        );
    }

    #[test]
    fn a_file_outside_the_workspace_root_is_an_error_not_a_path_to_test_as_it_stands() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "fn a() {}\n");
        let elsewhere = dir.path().join("elsewhere");
        let error = collect(&elsewhere, &lib_package(dir.path()), None).unwrap_err();
        assert!(
            format!("{error:#}").contains("outside the workspace root"),
            "{error:#}"
        );
    }

    #[test]
    fn the_sink_gets_each_counted_file_once_with_its_own_tree() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "mod a;\nmod b;\n#[path = \"b.rs\"]\nmod b_again;\n#[cfg(test)]\nmod tests;\n",
        );
        write(dir.path(), "src/a.rs", "fn one() {}\nfn two() {}\n");
        write(dir.path(), "src/b.rs", "fn only() {}\n");
        write(
            dir.path(),
            "src/tests.rs",
            "fn t() {}\nfn u() {}\nfn v() {}\n",
        );

        let mut seen = Vec::new();
        let mut sink = |path: &str, file: &syn::File| -> Result<()> {
            seen.push((path.to_string(), file.items.len()));
            Ok(())
        };
        let counted_paths: Vec<String> =
            collect(dir.path(), &lib_package(dir.path()), Some(&mut sink))
                .unwrap()
                .into_iter()
                .map(|(path, _)| path)
                .collect();
        seen.sort();

        assert_eq!(
            seen,
            [
                ("src/a.rs".to_string(), 2),
                ("src/b.rs".to_string(), 1),
                ("src/lib.rs".to_string(), 4),
            ],
            "the test-gated file is not handed over and the aliased file is handed over once"
        );
        assert_eq!(
            seen.iter()
                .map(|(path, _)| path.clone())
                .collect::<Vec<_>>(),
            counted_paths,
            "the sink sees exactly the files the size check counts"
        );
    }

    #[test]
    fn a_file_that_does_not_parse_is_an_error_naming_it_even_with_a_sink() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "mod broken;\n");
        write(dir.path(), "src/broken.rs", "fn broken( {\n");
        let mut sink = |_: &str, _: &syn::File| -> Result<()> { Ok(()) };
        let error = collect(dir.path(), &lib_package(dir.path()), Some(&mut sink)).unwrap_err();
        assert!(
            format!("{error:#}").contains("failed to parse src/broken.rs"),
            "{error:#}"
        );
    }

    #[test]
    fn an_error_from_the_sink_fails_the_walk() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "fn a() {}\n");
        let mut sink = |_: &str, _: &syn::File| -> Result<()> { bail!("sink refused the file") };
        let error = collect(dir.path(), &lib_package(dir.path()), Some(&mut sink)).unwrap_err();
        assert!(
            format!("{error:#}").contains("sink refused the file"),
            "{error:#}"
        );
    }

    #[test]
    fn measuring_no_files_is_an_error_not_a_pass() {
        assert!(outcome_of(&[], MAX_PRODUCTION_LINES).is_err());
        assert!(outcome_of(&[("a.rs".to_string(), 1)], MAX_PRODUCTION_LINES).is_ok());
    }

    #[test]
    fn only_library_binary_proc_macro_and_build_script_targets_start_a_module_tree() {
        let target = |kind: &str, path: &str| MetaTarget {
            kind: vec![kind.to_string()],
            src_path: PathBuf::from(path),
        };
        let package = MetaPackage {
            manifest_path: PathBuf::from("/ws/pkg/Cargo.toml"),
            targets: vec![
                target("lib", "/ws/pkg/src/lib.rs"),
                target("bin", "/ws/pkg/src/main.rs"),
                target("proc-macro", "/ws/pkg/src/derive.rs"),
                target("custom-build", "/ws/pkg/build.rs"),
                target("test", "/ws/pkg/tests/it.rs"),
                target("bench", "/ws/pkg/benches/b.rs"),
                target("example", "/ws/pkg/examples/e.rs"),
            ],
        };
        let package = Package::from(&package);
        assert_eq!(package.src_dir, PathBuf::from("/ws/pkg/src"));
        assert_eq!(
            package.roots,
            [
                PathBuf::from("/ws/pkg/src/lib.rs"),
                PathBuf::from("/ws/pkg/src/main.rs"),
                PathBuf::from("/ws/pkg/src/derive.rs"),
                PathBuf::from("/ws/pkg/build.rs"),
            ]
        );
    }

    #[test]
    fn a_source_file_nothing_declares_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "fn a() {}\n");
        write(dir.path(), "src/stray.rs", &filler(4000));
        let error = counted(dir.path()).unwrap_err();
        assert!(format!("{error:#}").contains("src/stray.rs"), "{error:#}");
    }

    #[test]
    fn a_declared_module_with_no_file_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "src/lib.rs", "mod missing;\n");
        let error = counted(dir.path()).unwrap_err();
        assert!(format!("{error:#}").contains("missing"), "{error:#}");
    }

    // --- the whole check, on a real cargo workspace -------------------------

    /// `cargo metadata --no-deps` output for the workspace at `root`, from the same
    /// cargo the tests run under.
    fn real_metadata(root: &Path) -> Vec<u8> {
        let output =
            std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
                .args(["metadata", "--format-version", "1", "--no-deps"])
                .arg("--manifest-path")
                .arg(root.join("Cargo.toml"))
                .output()
                .expect("run cargo metadata");
        assert!(
            output.status.success(),
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    }

    fn manifest(name: &str) -> String {
        format!("[package]\nname = \"{name}\"\nversion = \"0.0.0\"\nedition = \"2021\"\n")
    }

    #[test]
    fn evaluate_reads_target_roots_and_counts_from_real_cargo_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[workspace]\nmembers = [\"big\", \"small\"]\nresolver = \"2\"\n",
        );
        write(root, "big/Cargo.toml", &manifest("big"));
        write(
            root,
            "big/src/lib.rs",
            &format!("mod inner;\n#[cfg(test)]\nmod tests;\n{}", filler(1500)),
        );
        write(root, "big/src/inner.rs", &filler(10));
        write(root, "big/src/tests.rs", &filler(3000));
        write(root, "big/build.rs", "fn main() {}\n");
        write(root, "big/tests/it.rs", &filler(3000));
        write(root, "small/Cargo.toml", &manifest("small"));
        write(root, "small/src/main.rs", "fn main() {}\n");

        let outcome = evaluate_metadata(&real_metadata(root)).unwrap();

        // lib.rs, inner.rs and build.rs of `big`, and main.rs of `small`; the
        // gated `tests.rs` and the integration test are not source files.
        assert_eq!(outcome.checked, 4);
        assert_eq!(
            outcome.offenders,
            [Offender {
                path: "big/src/lib.rs".to_string(),
                lines: 1501,
            }]
        );
    }

    /// The gated flag the `e2e-test-hooks` contract reads: true for a file
    /// reached through a test-gated `mod` declaration and for the files below
    /// it, false for an ordinary module, false for a file whose only gate is
    /// its own `#![cfg(test)]`, which the flag does not reflect, true for a
    /// file below that one, which inherits the gate, and true for a file
    /// reached both through a gate and without one. `both_a.rs` and
    /// `both_b.rs` differ in which declaration carries the gate: the plain
    /// `mod` for one, the `#[path]` alias for the other. So a fold that keeps
    /// either the first or the last set entry for a file gives `false` on one
    /// of them. A second package, `user`, loads `demo/src/plain.rs` behind a
    /// test gate through `#[path]`: each package gets its own list, under its
    /// own name, so that file is gated for `user` and not for `demo`.
    #[test]
    fn reached_source_files_flag_files_reached_through_a_test_gated_mod() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[workspace]\nmembers = [\"demo\", \"user\"]\nresolver = \"2\"\n",
        );
        write(root, "demo/Cargo.toml", &manifest("demo"));
        write(
            root,
            "demo/src/lib.rs",
            "mod plain;\nmod own;\n#[cfg(test)]\nmod gated;\n\
             #[cfg(test)]\nmod both_a;\n#[path = \"both_a.rs\"]\nmod both_a_alias;\n\
             mod both_b;\n#[cfg(test)]\n#[path = \"both_b.rs\"]\nmod both_b_alias;\n",
        );
        write(root, "demo/src/both_a.rs", "fn a() {}\n");
        write(root, "demo/src/both_b.rs", "fn b() {}\n");
        write(root, "demo/src/plain.rs", "fn p() {}\n");
        write(root, "demo/src/own.rs", "#![cfg(test)]\nmod child;\n");
        write(root, "demo/src/own/child.rs", "fn c() {}\n");
        write(root, "demo/src/gated.rs", "mod below;\n");
        write(root, "demo/src/gated/below.rs", "fn b() {}\n");
        write(root, "user/Cargo.toml", &manifest("user"));
        write(
            root,
            "user/src/lib.rs",
            "#[cfg(test)]\n#[path = \"../../demo/src/plain.rs\"]\nmod borrowed;\n",
        );

        let mut reached = reached_source_files_in(&real_metadata(root)).unwrap();
        reached.sort_by(|a, b| a.0.cmp(&b.0));
        let root = normalize(root);
        let flags: Vec<(&str, Vec<(String, bool)>)> = reached
            .iter()
            .map(|(name, files)| {
                let files = files
                    .iter()
                    .map(|(file, gated)| {
                        let relative = file.strip_prefix(&root).unwrap_or(file);
                        (relative.to_string_lossy().replace('\\', "/"), *gated)
                    })
                    .collect();
                (name.as_str(), files)
            })
            .collect();
        let row = |file: &str, gated: bool| (file.to_string(), gated);
        assert_eq!(
            flags,
            [
                (
                    "demo",
                    vec![
                        row("demo/src/both_a.rs", true),
                        row("demo/src/both_b.rs", true),
                        row("demo/src/gated/below.rs", true),
                        row("demo/src/gated.rs", true),
                        row("demo/src/lib.rs", false),
                        row("demo/src/own/child.rs", true),
                        row("demo/src/own.rs", false),
                        row("demo/src/plain.rs", false),
                    ]
                ),
                (
                    "user",
                    vec![
                        row("demo/src/plain.rs", true),
                        row("user/src/lib.rs", false),
                    ]
                ),
            ]
        );
    }

    #[test]
    fn evaluate_rejects_a_document_that_is_not_cargo_metadata() {
        let error = evaluate_metadata(b"not json").unwrap_err();
        assert!(format!("{error:#}").contains("cargo metadata"), "{error:#}");
    }

    // --- unreadable attributes are errors, not skips -------------------------

    #[test]
    fn a_path_attribute_that_is_not_a_string_assignment_is_an_error() {
        for attribute in ["#[path]", "#[path(\"x.rs\")]", "#[path = 5]"] {
            let source = format!("{attribute}\nmod x;\n");
            let error = analyze(&source).err().unwrap_or_else(|| {
                panic!("{attribute} should not parse as a module path");
            });
            assert!(
                format!("{error:#}").contains("`#[path]`"),
                "{attribute}: {error:#}"
            );
        }
    }

    #[test]
    fn a_cfg_predicate_that_cannot_be_read_is_an_error_not_a_guess() {
        for (source, expected) in [
            (
                "#[cfg]\nfn f() {}\n",
                "cannot parse a `#[cfg(..)]` predicate",
            ),
            (
                "#[cfg(\"test\")]\nfn f() {}\n",
                "cannot parse a `#[cfg(..)]` predicate",
            ),
            (
                "#[cfg(all(1))]\nfn f() {}\n",
                "cannot parse a cfg combinator's terms",
            ),
            (
                "#[cfg(any(test, 1))]\nfn f() {}\n",
                "cannot parse a cfg combinator's terms",
            ),
        ] {
            let error = analyze(source).err().unwrap_or_else(|| {
                panic!("{source:?} should not be accepted");
            });
            assert!(
                format!("{error:#}").contains(expected),
                "{source:?}: {error:#}"
            );
        }
    }

    #[test]
    fn a_file_loaded_only_by_include_is_reported_as_a_stray_file() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "src/lib.rs",
            "include!(\"generated.rs\");\nmacro_rules! m { () => { mod hidden; } }\n",
        );
        write(dir.path(), "src/generated.rs", &filler(4000));
        write(dir.path(), "src/hidden.rs", &filler(4000));
        let error = format!("{:#}", counted(dir.path()).unwrap_err());
        assert!(error.contains("src/generated.rs"), "{error}");
        assert!(error.contains("src/hidden.rs"), "{error}");
    }
}
