// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Pick which runtime a scenario should activate out of a shared pre-warm tree, and where
//! a scenario sharing it keeps `uv`'s interpreters.
//!
//! Scenarios that only need *a* runtime present point their `data/runtimes` at a
//! shared, install-once tree (see `E2eWorld::use_shared_runtimes`). The CLI
//! auto-selects a runtime only when exactly one is ready (`single_ready_runtime_key`
//! in `apps/rocm/src/engine_runtime_select.rs`), but the pre-warm can
//! adopt a newer runtime side by side with the old one, so the tree may hold more
//! than one. The CLI's auto-selection is deliberately all-or-nothing — with several
//! ready it refuses to guess and serve fails with "no active ROCm runtime is
//! configured" — so relying on the count would make `rocm serve` fail.
//! The count is not something the suite controls: it follows whatever the upstream
//! channel index has published.
//!
//! So the scenario names its runtime explicitly instead of relying on the count.
//! The pre-warm activates the runtime it installed and the CLI records that in
//! `<runtimes>/active.json`, which lives *inside* the shared tree and is therefore
//! visible through the symlink even though each scenario keeps its own config dir.
//! Reading it back is what makes selection deterministic for any tree contents.
//!
//! Naming a runtime is not the same as naming a *usable* one, which is the second
//! half of this. A registry entry can outlive the folder it points at, and a name
//! the CLI rejects fails the scenario just as surely as no name at all — so what
//! gets named is filtered down to the entries `activate` can accept.
//!
//! When the CLI refuses an activation anyway, [`activation_failure_report`] says
//! what the runtimes folder held right after, since the next scenario and the next
//! run reuse the tree and the state is gone by the time the log is read.
//!
//! Sharing the tree also means sharing what its environments link to. On a Unix host a
//! wheel runtime's `bin/python` is a link to the interpreter `uv` provisioned, and
//! `validate_wheel_runtime_manifest` in `apps/rocm/src/runtime_registry.rs` refuses to
//! activate a runtime whose `bin/python` is not a file. The CLI keeps `uv`'s interpreters
//! in `<data dir>/python` (`managed_python_dir` in `crates/rocm-core/src/uv.rs`), and a
//! scenario's data dir is deleted with the scenario, so a runtime a scenario installs into
//! the shared tree would outlive the interpreter it links to. [`python_install_dir_env`]
//! names the interpreter folder that lives as long as the tree does.

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// The runtime key a scenario should activate for a shared tree at `runtimes_dir`.
///
/// `Some(key)` means "run `rocm runtimes activate <key>`"; `None` means there is
/// nothing to name and the caller should leave selection to the CLI — either the
/// tree is empty (the scenario installs its own) or it holds exactly one runtime,
/// which the CLI already auto-selects.
///
/// Chooses only among [`activatable_runtime_keys`] — entries the CLI would
/// actually accept — so neither branch below can name a runtime that fails to
/// activate.
///
/// Prefers `active.json` because that records the runtime the pre-warm actually
/// installed and verified — but only when the registry still holds it, so a
/// marker left behind by a pruned runtime doesn't strand the scenario. Falls back
/// to the sole registry manifest so a tree written before the pre-warm learned to
/// activate still resolves. When neither names one runtime, returns `None` rather
/// than picking arbitrarily: choosing the wrong one of several would serve against
/// an unintended ROCm version, and a clear "no active runtime" failure beats a
/// silently mismatched pass.
#[must_use]
pub fn runtime_key_to_activate(runtimes_dir: &Path) -> Option<String> {
    let installed = activatable_runtime_keys(runtimes_dir);
    active_runtime_key(runtimes_dir)
        .filter(|key| installed.iter().any(|installed| installed == key))
        .or_else(|| match installed.as_slice() {
            [only] => Some(only.clone()),
            _ => None,
        })
}

/// The runtime to activate for a scenario whose config has no active runtime.
///
/// The tree's own pin comes first: [`runtime_key_to_activate`] reads what the
/// pre-warm activated, which is the runtime the matrix leg names (for the
/// release `n-1`/`n-2` legs, an older SDK than the newest one installed). Only
/// when the tree names none does the newest canonical wheel runtime in
/// `inventory` (`rocm runtimes list` output, newest first) stand in. Taking the
/// newest first would rewrite the shared `active.json` and move the whole leg
/// onto whichever runtime was installed most recently.
#[must_use]
pub fn runtime_key_when_unset(runtimes_dir: Option<&Path>, inventory: &str) -> Option<String> {
    runtimes_dir
        .and_then(runtime_key_to_activate)
        .or_else(|| crate::capability::canonical_wheel_runtime_key(inventory).map(str::to_owned))
}

/// The `runtime_key` recorded in `<runtimes_dir>/active.json`, if it names one.
fn active_runtime_key(runtimes_dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(runtimes_dir.join("active.json")).ok()?;
    let key = serde_json::from_str::<serde_json::Value>(&text)
        .ok()?
        .get("runtime_key")?
        .as_str()?
        .trim()
        .to_owned();
    (!key.is_empty()).then_some(key)
}

/// The registry keys `rocm runtimes activate` would actually accept.
///
/// A registry entry is not enough: the CLI refuses to activate a runtime whose
/// recorded `install_root` is gone ("install root is missing"). That is not
/// hypothetical here — a scenario that installs through its own `data/runtimes`
/// symlink records its per-scenario temp dir as the install root, and the folder
/// dies with the scenario, leaving a registry entry pointing at nothing (see
/// rocm-cli#315/#316). The pre-warm normally evicts those, but its repair is
/// deliberately non-fatal and skips the whole tree when `runtimes list` itself
/// fails — which a poisoned entry makes it do. So the suite must expect to meet
/// one and step over it rather than name it and fail.
///
/// Judged by the same rule the pre-warm's own repair uses: an install root must
/// both exist and live inside this tree. Existence alone would be insufficient —
/// a foreign path may exist — while containment alone accepts a stale manifest
/// whose in-tree runtime directory has already disappeared.
fn activatable_runtime_keys(runtimes_dir: &Path) -> Vec<String> {
    let roots = comparable_roots(runtimes_dir);
    registry_runtime_keys(runtimes_dir)
        .into_iter()
        .filter(|key| {
            let Ok(text) =
                std::fs::read_to_string(runtimes_dir.join("registry").join(format!("{key}.json")))
            else {
                return false;
            };
            let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
                return false;
            };
            // No recorded root: nothing to disqualify it on, so keep it and let
            // the CLI have the final say.
            let Some(root) = json.get("install_root").and_then(|v| v.as_str()) else {
                return true;
            };
            let root = Path::new(root);
            root.is_dir() && roots.iter().any(|base| root.starts_with(base))
        })
        .collect()
}

/// Every spelling of `runtimes_dir` a recorded `install_root` might match.
///
/// The two sides are resolved-vs-as-given by construction, so one comparison is
/// not enough. The CLI canonicalizes an install root before recording it, while
/// `E2E_SHARED_RUNTIMES_DIR` reaches us verbatim — `validated_shared_dir` checks
/// that it is absolute and free of `..`, and deliberately does not resolve it.
/// Reach the tree through a symlinked component of the workspace and the two
/// spellings differ, so *every healthy* entry looks out-of-tree: selection comes
/// back empty and the serve fails with the very error this module exists to
/// prevent — silently, since declining to activate is best-effort by design.
///
/// This mirrors `xtask::e2e_prewarm::assess`, which compares against both
/// spellings for the same reason. Windows needs the third: `canonicalize` yields
/// a `\\?\` verbatim path there and the CLI records a plain one, so the prefix
/// has to come off or the comparison fails on it rather than on the folder. That
/// is the same trap `runtime_steps::linked_runtimes_target` documents, and 8.3
/// short paths (which `canonicalize` expands) are why resolving matters even
/// when no symlink is involved.
fn comparable_roots(runtimes_dir: &Path) -> Vec<std::path::PathBuf> {
    let mut roots = vec![runtimes_dir.to_path_buf()];
    let Ok(resolved) = runtimes_dir.canonicalize() else {
        return roots;
    };
    for candidate in [strip_verbatim_prefix(&resolved), resolved] {
        if !roots.contains(&candidate) {
            roots.push(candidate);
        }
    }
    roots
}

/// Drop Windows' `\\?\` verbatim prefix, which never `starts_with`-matches the
/// plain path the CLI records. A no-op on every other platform.
fn strip_verbatim_prefix(path: &Path) -> std::path::PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return std::path::PathBuf::from(format!(r"\\{rest}"));
    }
    match text.strip_prefix(r"\\?\") {
        Some(rest) => std::path::PathBuf::from(rest),
        None => path.to_path_buf(),
    }
}

/// Every runtime key present in the registry, empty when it is absent.
///
/// Public so a caller that declines to activate can name what it found: "no
/// runtime to activate" is only actionable alongside the list it chose from.
/// Deliberately unfiltered — a diagnostic should report the tree as it is, so a
/// key skipped by [`activatable_runtime_keys`] still shows up in the message.
#[must_use]
pub fn registry_runtime_keys(runtimes_dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(runtimes_dir.join("registry")) else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.extension().is_some_and(|ext| ext == "json") {
                // Runtime key = the manifest file stem, the same convention
                // `capability::active_runtime_install_root` relies on.
                path.file_stem()?.to_str().map(str::to_owned)
            } else {
                None
            }
        })
        .collect()
}

/// Characters of `active.json` the failure report quotes.
const MARKER_LIMIT: usize = 2000;

/// The report of a `rocm runtimes activate <key>` that failed: the CLI's own
/// failure, the `rocm runtimes list` text the caller took, and what the runtimes
/// folder the command read holds on disk.
///
/// `runtimes_dir` is that folder as the *command* sees it, the scenario's
/// `data/runtimes`, not the shared tree the harness meant it to be: the report
/// names whether it is a link and where it points, so a link that could not be
/// made shows up as an empty directory rather than as a healthy tree the CLI
/// never read.
///
/// The CLI says only that an interpreter is "missing", and that cannot tell a
/// runtime whose `bin/python` link points at a deleted folder from one whose
/// `bin/` was emptied or whose folder was replaced while another job used the
/// tree. By the time anyone reads the log the tree has been reused, so the facts
/// are taken as soon after the failure as the caller can (the caller's
/// `rocm runtimes list` runs first, and can itself touch the registry): the
/// manifest's recorded paths, the state of each (a symlink and whether its target
/// resolves, or absent), what the interpreter's folder holds, every registered
/// runtime's interpreter beside it, and the `active.json` marker. That covers a
/// missing interpreter or install root. The CLI refuses an activation for other
/// reasons too (a missing local manifest, a failing SDK probe) and those are
/// visible only through the `unusable (...)` reason in the `runtimes list` text.
/// Paths are shown as the manifest stores them; the CLI normalizes the host
/// spelling of a stored path before it checks it, so a path stored in another
/// spelling can read as absent here and not there.
/// Read-only, and best-effort: a file it cannot read is reported as unreadable,
/// never a panic that hides the CLI's failure.
#[must_use]
pub fn activation_failure_report(
    runtimes_dir: Option<&Path>,
    key: &str,
    rc: i32,
    stdout: &str,
    stderr: &str,
    inventory: &str,
) -> String {
    let mut report = crate::cli_failure_report(&["runtimes", "activate", key], rc, stdout, stderr);
    let inventory = match inventory.trim_end() {
        "" => "(empty)",
        text => text,
    };
    let _ = writeln!(report, "\n--- runtimes list ---\n{inventory}");
    let Some(dir) = runtimes_dir else {
        report.push_str("--- runtimes folder ---\nthis scenario has no runtimes folder\n");
        return report;
    };
    let _ = writeln!(
        report,
        "--- runtimes folder {}: {} ---",
        dir.display(),
        describe_entry(dir)
    );
    report.push_str(&manifest_evidence(dir, key));
    report.push_str("registered runtimes' interpreters:\n");
    let mut keys = registry_runtime_keys(dir);
    keys.sort();
    for other in &keys {
        let line = match recorded_interpreter(dir, other) {
            Ok(Some(python)) => describe_entry(&python),
            Ok(None) => "manifest records no python_executable".to_owned(),
            Err(why) => why,
        };
        let _ = writeln!(report, "  {other}: {line}");
    }
    if keys.is_empty() {
        report.push_str("  (none registered)\n");
    }
    let marker = std::fs::read_to_string(dir.join("active.json")).map_or_else(
        |why| format!("not readable ({why})"),
        |text| {
            let text = text.trim();
            let mut shown: String = text.chars().take(MARKER_LIMIT).collect();
            if text.chars().count() > MARKER_LIMIT {
                let _ = write!(shown, " ... (cut at {MARKER_LIMIT} characters)");
            }
            shown
        },
    );
    let _ = writeln!(report, "active.json: {marker}");
    report
}

/// The manifest facts for one runtime: where the registry says it lives, what it
/// says its interpreter is, that interpreter's state, and what its folder holds.
fn manifest_evidence(dir: &Path, key: &str) -> String {
    let manifest = dir.join("registry").join(format!("{key}.json"));
    let mut out = format!("runtime {key}:\n");
    let python = match recorded_interpreter(dir, key) {
        Err(why) if !manifest.exists() => {
            let _ = writeln!(
                out,
                "  no registry manifest at {} ({why})",
                manifest.display()
            );
            return out;
        }
        Err(why) => {
            let _ = writeln!(out, "  manifest {}: {why}", manifest.display());
            return out;
        }
        Ok(python) => python,
    };
    if let Some(root) = manifest_string(&manifest, "install_root") {
        let _ = writeln!(
            out,
            "  install_root {root}: {}",
            describe_entry(Path::new(&root))
        );
    }
    let Some(python) = python else {
        out.push_str("  manifest records no python_executable\n");
        return out;
    };
    let _ = writeln!(
        out,
        "  python_executable {}: {}",
        python.display(),
        describe_entry(&python)
    );
    // The folder the interpreter should be in, or the nearest one that exists
    // when the folder itself is gone: what is there says whether the install was
    // half-written, emptied, or removed whole.
    // Bounded to the tree: past it the nearest folder that exists is a parent
    // such as the temp dir, whose entries belong to other jobs and say nothing
    // about this runtime.
    let roots = comparable_roots(dir);
    match python
        .ancestors()
        .skip(1)
        .take_while(|candidate| roots.iter().any(|root| candidate.starts_with(root)))
        .find(|candidate| candidate.is_dir())
    {
        Some(folder) => {
            let _ = writeln!(
                out,
                "  nearest existing folder inside the tree {} holds: {}",
                folder.display(),
                list_folder(folder)
            );
        }
        None => out.push_str("  no folder of the interpreter's path exists inside the tree\n"),
    }
    out
}

/// `python_executable` as the manifest of `key` records it.
///
/// `dir` is the runtimes folder that holds `registry/`. `Ok(None)` is a manifest
/// that records none; `Err` says why the manifest could not be read. The steps
/// that probe an installed runtime's interpreter read it through here, so how a
/// manifest is parsed and how a failure is worded stay in one place.
pub fn recorded_interpreter(dir: &Path, key: &str) -> Result<Option<std::path::PathBuf>, String> {
    let path = dir.join("registry").join(format!("{key}.json"));
    let text = std::fs::read_to_string(&path).map_err(|why| format!("not readable ({why})"))?;
    let json = serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|why| format!("not valid JSON ({why})"))?;
    Ok(json
        .get("python_executable")
        .and_then(|value| value.as_str())
        .map(std::path::PathBuf::from))
}

/// One string field of the manifest at `manifest`, if it reads.
fn manifest_string(manifest: &Path, field: &str) -> Option<String> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let json = serde_json::from_str::<serde_json::Value>(&text).ok()?;
    json.get(field)?.as_str().map(str::to_owned)
}

/// What `path` is, without following a link to find out: a symlink is reported
/// with its target and whether the target resolves, because "the entry is there
/// but points at nothing" and "there is no entry" are different faults that the
/// CLI words the same.
fn describe_entry(path: &Path) -> String {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
            return format!("absent ({why})");
        }
        Err(why) => return format!("unreadable ({why})"),
    };
    let age = meta
        .modified()
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .map_or_else(String::new, |elapsed| {
            format!(", modified {}s ago", elapsed.as_secs())
        });
    if meta.file_type().is_symlink() {
        let target = std::fs::read_link(path).map_or_else(
            |why| format!("<unreadable: {why}>"),
            |t| t.display().to_string(),
        );
        let resolves = match std::fs::metadata(path) {
            Ok(resolved) if resolved.is_file() => "target is a file".to_owned(),
            Ok(resolved) if resolved.is_dir() => "target is a directory".to_owned(),
            Ok(_) => "target exists but is neither a file nor a directory".to_owned(),
            Err(why) => format!("target does not resolve: {why}"),
        };
        return format!("symlink -> {target} ({resolves}){age}");
    }
    if meta.is_dir() {
        return format!("directory{age}");
    }
    if !meta.is_file() {
        return format!("neither a file nor a directory{age}");
    }
    format!("regular file, {} bytes{age}", meta.len())
}

/// Entries `list_folder` names before it says how many more there are.
const LIST_LIMIT: usize = 40;
/// Directory entries `list_folder` examines at all, so a folder of thousands of
/// entries is not read whole to print a few names.
const LIST_READ_LIMIT: usize = 1000;

/// Up to [`LIST_LIMIT`] entries of `folder` with their kinds, in name order.
///
/// Bounded twice, and says so when either bound cut something: the first
/// [`LIST_READ_LIMIT`] entries the directory yields are examined (an entry that
/// errors counts, and is reported as unreadable rather than dropped), and of
/// those the first [`LIST_LIMIT`] by name are shown. Past the read limit the
/// names shown are the first by name among the entries examined, not among all of
/// them, and the text says that.
fn list_folder(folder: &Path) -> String {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return "(unreadable)".to_owned();
    };
    let mut rows = Vec::new();
    let mut unreadable = 0_usize;
    let mut cut_off = false;
    for (examined, entry) in entries.enumerate() {
        if examined == LIST_READ_LIMIT {
            cut_off = true;
            break;
        }
        let Ok(entry) = entry else {
            unreadable += 1;
            continue;
        };
        let kind = match entry.file_type() {
            Ok(kind) if kind.is_symlink() => "symlink",
            Ok(kind) if kind.is_dir() => "dir",
            Ok(_) => "file",
            Err(_) => "unknown",
        };
        rows.push(format!("{} ({kind})", entry.file_name().to_string_lossy()));
    }
    rows.sort();
    let total = rows.len();
    rows.truncate(LIST_LIMIT);
    if rows.is_empty() && unreadable == 0 && !cut_off {
        return "nothing".to_owned();
    }
    let mut text = rows.join(", ");
    if total > LIST_LIMIT {
        let _ = write!(text, ", ... and {} more", total - LIST_LIMIT);
    }
    if unreadable > 0 {
        let _ = write!(
            text,
            "{}({unreadable} {} could not be read)",
            if text.is_empty() { "" } else { " " },
            if unreadable == 1 { "entry" } else { "entries" }
        );
    }
    if cut_off {
        let _ = write!(
            text,
            " (read stopped after {LIST_READ_LIMIT} entries; the names shown are the first by name among those)"
        );
    }
    text
}

/// The `uv` interpreter-folder variable to set for a scenario whose `data/runtimes` is
/// the shared tree at `shared_runtimes`, or `None` when the scenario should keep the
/// CLI's own choice.
///
/// `Some((name, dir))` is `UV_PYTHON_INSTALL_DIR` and `<shared tree's data dir>/python`,
/// the folder the pre-warm's own `uv` installed into: `xtask e2e-prewarm` runs the CLI
/// with its `--prewarm-dir`'s `data` as `ROCM_CLI_DATA_DIR`, and `E2E_SHARED_RUNTIMES_DIR`
/// is that dir's `runtimes`. An interpreter there lives as long as the tree, and one the
/// pre-warm already fetched is found rather than downloaded again.
///
/// The CLI's default does not serve a scenario that shares the tree. `uv_command_env` in
/// `crates/rocm-core/src/uv.rs` points `UV_PYTHON_INSTALL_DIR` at `<data dir>/python`,
/// which for a scenario is deleted with the scenario. A scenario that installs a runtime
/// new to the tree (a release runtime in a tree the pre-warm installed from the nightly
/// channel, which is what `rocm install sdk --yes` without `--channel` adds there)
/// creates its `bin/python` as a link into that folder. Once the scenario ends,
/// activating that runtime fails in `validate_wheel_runtime_manifest` in
/// `apps/rocm/src/runtime_registry.rs` with "runtime Python executable is missing". A
/// reinstall of a runtime the tree already holds does not create a link, because
/// `ensure_uv_venv` in `apps/rocm/src/therock/python.rs` keeps an environment whose
/// Python still runs.
///
/// The pre-warm does not repair a runtime that lost its interpreter this way: `assess`
/// in `xtask/src/e2e_prewarm.rs` evicts only a runtime whose install root left the tree,
/// and `ensure_uv_venv` hands an environment whose `bin/python` no longer resolves to
/// `uv venv`, which refuses the existing folder. A persistent pre-warm tree that already
/// holds such a runtime keeps failing until its `<prewarm>` folder is removed and the
/// next run installs afresh.
///
/// `None` when:
/// - `ambient` names a non-blank interpreter folder: the CLI honours that as it is
///   (`resolve_uv_python_install_dir` in `uv.rs`), and the pre-warm used it too.
/// - there is no shared tree, or it is not named `runtimes`: the folder is derived from
///   the pre-warm's `<prewarm>/data/runtimes` layout, which every lane exports (the
///   `E2E_SHARED_RUNTIMES_DIR` lines in `.github/workflows/nightly.yml`,
///   `.github/workflows/e2e-selfhosted.yml` and `scripts/run-e2e-lane.sh`), and a tree laid
///   out otherwise would put the folder beside an unrelated parent.
/// - the scenario's `data/runtimes` is not the shared tree (the scenario has not opted in,
///   see `E2eWorld::use_shared_runtimes`, or its link failed), or either path cannot be
///   resolved: its interpreters can live and die with its own data dir.
///
/// Both sides are resolved before they are compared, because the scenario reaches the
/// tree through a link and `E2E_SHARED_RUNTIMES_DIR` reaches us verbatim. The returned
/// folder is built from `shared_runtimes` as given, not the resolved spelling, so it is
/// the spelling the lanes export and carries no Windows `\\?\` prefix. The CLI's
/// `managed_python_dir` also normalises its path for the host (`normalize_runtime_path_for_host`
/// in `crates/rocm-core/src/runtime.rs`); the folder here is not normalised, so on Windows
/// the two can differ in spelling, never in the directory they name.
///
/// The folder is the parent of the shared tree with `python` appended, which is how
/// `managed_python_dir` in `uv.rs` names it for the pre-warm's data dir; the unit tests
/// tie the name and the folder to what the CLI's `uv_command_env` yields.
#[must_use]
pub fn python_install_dir_env(
    scenario_data_dir: &Path,
    shared_runtimes: Option<&Path>,
    ambient: Option<&OsStr>,
) -> Option<(&'static str, PathBuf)> {
    if ambient.is_some_and(|dir| !dir.to_string_lossy().trim().is_empty()) {
        return None;
    }
    let shared_runtimes = shared_runtimes?;
    if shared_runtimes.file_name() != Some(OsStr::new("runtimes")) {
        return None;
    }
    let linked = scenario_data_dir.join("runtimes").canonicalize().ok()?;
    if linked != shared_runtimes.canonicalize().ok()? {
        return None;
    }
    Some((
        crate::fake_uv_python::INSTALL_DIR_ENV,
        shared_runtimes.parent()?.join("python"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, body: &str) {
        std::fs::create_dir_all(path.parent().expect("path has a parent")).expect("create dir");
        std::fs::write(path, body).expect("write file");
    }

    /// A runtime installed in place: its recorded root lives inside the tree.
    ///
    /// This is the shape the CLI really writes, so it is what the tests use.
    /// A manifest with no `install_root` at all takes the "nothing to judge on"
    /// branch and would pass whether or not the root is checked; since
    /// `InstalledRuntimeManifest::install_root` is non-optional and
    /// `load_runtime_manifests` drops anything that fails to deserialize, such a
    /// manifest cannot arise in CI either. Testing against it proved nothing.
    fn installed(dir: &Path, key: &str) {
        let root = dir.join("wheel").join(key);
        std::fs::create_dir_all(&root).expect("create install root");
        // Record the CANONICAL root, because that is what the CLI writes. It
        // matters on Windows, where a temp dir is handed to us in 8.3 short form
        // (`RUNNER~1`) and canonicalizing expands it: writing the short spelling
        // here would test a manifest the CLI never produces, and the two spellings
        // do not `starts_with`-match.
        let root = root.canonicalize().expect("canonicalize install root");
        write(
            &dir.join("registry").join(format!("{key}.json")),
            &serde_json::json!({ "runtime_key": key, "install_root": root }).to_string(),
        );
    }

    /// A runtime whose recorded root is a dead per-scenario temp dir — the
    /// rocm-cli#315 poisoning the pre-warm failed to evict.
    fn poisoned(dir: &Path, key: &str) {
        write(
            &dir.join("registry").join(format!("{key}.json")),
            &serde_json::json!({
                "runtime_key": key,
                "install_root": format!("/tmp/rocm-e2e-gone/data/runtimes/wheel/{key}"),
            })
            .to_string(),
        );
    }

    fn missing_in_tree(dir: &Path, key: &str) {
        write(
            &dir.join("registry").join(format!("{key}.json")),
            &serde_json::json!({
                "runtime_key": key,
                "install_root": dir.join("wheel").join(key),
            })
            .to_string(),
        );
    }

    fn active(dir: &Path, key: &str) {
        write(
            &dir.join("active.json"),
            &format!(r#"{{"runtime_key": "{key}"}}"#),
        );
    }

    /// The regression this module exists for: a tree the pre-warm grew a second
    /// runtime in must still name one, or every GPU serve scenario fails with
    /// "no active ROCm runtime is configured".
    #[test]
    fn names_the_active_runtime_when_several_are_installed() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        installed(dir, "release-wheel-multi-arch-7-14-0");
        active(dir, "release-wheel-multi-arch-7-14-0");

        assert_eq!(
            runtime_key_to_activate(dir).as_deref(),
            Some("release-wheel-multi-arch-7-14-0")
        );
    }

    /// A tree from before the pre-warm activated: one runtime, no marker. The
    /// CLI auto-selects here, so naming it is optional — but resolving it keeps
    /// the step's behaviour identical whether or not a marker was written.
    #[test]
    fn falls_back_to_the_sole_manifest_without_a_marker() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-gfx94x-dcgpu-7-13-0");

        assert_eq!(
            runtime_key_to_activate(dir).as_deref(),
            Some("release-wheel-gfx94x-dcgpu-7-13-0")
        );
    }

    /// Several runtimes and no marker: refuse to guess. Activating an arbitrary
    /// one would serve against an unintended ROCm version and pass, which is
    /// worse than the CLI's own explicit failure.
    #[test]
    fn refuses_to_guess_between_several_without_a_marker() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        installed(dir, "release-wheel-multi-arch-7-14-0");

        assert_eq!(runtime_key_to_activate(dir), None);
    }

    /// An empty tree is the first scenario on a cold runner; it installs its own
    /// runtime, so there is nothing to activate beforehand.
    #[test]
    fn names_nothing_for_an_empty_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        assert_eq!(runtime_key_to_activate(tmp.path()), None);
    }

    /// A marker that survives the runtime it names (a prune, a hand-cleaned tree)
    /// must not strand the scenario: fall through to the registry.
    #[test]
    fn ignores_a_marker_naming_no_installed_runtime() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        active(dir, "release-wheel-multi-arch-7-14-0");

        assert_eq!(
            runtime_key_to_activate(dir).as_deref(),
            Some("release-wheel-gfx94x-dcgpu-7-13-0")
        );
    }

    /// Corrupt or half-written markers are treated as absent, not fatal: the
    /// registry still answers the question.
    #[test]
    fn treats_an_unreadable_marker_as_absent() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        write(&dir.join("active.json"), "{ not json");

        assert_eq!(
            runtime_key_to_activate(dir).as_deref(),
            Some("release-wheel-gfx94x-dcgpu-7-13-0")
        );
    }

    /// The regression from the first attempt at this fix: the sole *registry*
    /// entry was a corpse pointing at a dead per-scenario temp dir, so naming it
    /// made every activate fail with "install root is missing" — the suite
    /// traded one silent breakage for a louder one. Skip it and name the runtime
    /// that is really there.
    #[test]
    fn skips_a_runtime_whose_install_root_left_the_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        poisoned(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        installed(dir, "release-wheel-multi-arch-7-14-0");

        assert_eq!(
            runtime_key_to_activate(dir).as_deref(),
            Some("release-wheel-multi-arch-7-14-0")
        );
    }

    /// Whether `err` is Windows refusing a symlink because the account lacks
    /// `SeCreateSymbolicLinkPrivilege` (error 1314), which is the default for a
    /// non-elevated account without Developer Mode. Never true elsewhere.
    fn is_missing_symlink_privilege(err: &std::io::Error) -> bool {
        cfg!(windows) && err.raw_os_error() == Some(1314)
    }

    /// Create a directory symlink `link` -> `target`.
    ///
    /// Returns `false`, after saying why on stderr, when this host will not let
    /// the account create one, so the caller can skip instead of failing on a
    /// condition of the machine and not of the code. Every other error still
    /// panics.
    ///
    /// Deliberately does not fall back to a junction the way
    /// `rocm_core::directory_link::plant_directory_symlink_or_junction` does
    /// for `apps/rocm`'s and the `e2e` binary's own fixtures: this helper
    /// backs this file's own `#[cfg(test)] mod tests` unit tests — e.g.
    /// `resolves_a_tree_reached_through_a_symlinked_parent` below — added
    /// under ROCMAI-942 (#1012) specifically so an unprivileged developer's
    /// local `cargo test --workspace --all-targets` does not go red — a
    /// different concern from the self-hosted-CI coverage the junction
    /// fallback exists for. Falling back here would also change what these
    /// tests exercise (a real symlink vs. a junction), not only whether
    /// they run.
    fn try_dir_symlink(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        let result = std::os::unix::fs::symlink(target, link);
        #[cfg(windows)]
        let result = std::os::windows::fs::symlink_dir(target, link);
        match result {
            Ok(()) => true,
            Err(e) if is_missing_symlink_privilege(&e) => {
                eprintln!(
                    "SKIPPED: this account cannot create symlinks ({e}); enable Windows                      Developer Mode or run elevated to exercise this test"
                );
                false
            }
            Err(e) => panic!("symlink: {e}"),
        }
    }

    #[test]
    fn only_windows_privilege_error_1314_counts_as_a_skippable_symlink_refusal() {
        let refused = std::io::Error::from_raw_os_error(1314);
        assert_eq!(is_missing_symlink_privilege(&refused), cfg!(windows));
        // An unrelated failure must never be swallowed into a skip.
        let other = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert!(!is_missing_symlink_privilege(&other));
    }

    /// Reaching the tree through a symlinked parent must not disqualify every
    /// healthy runtime in it.
    ///
    /// The CLI records a canonicalized `install_root`; `E2E_SHARED_RUNTIMES_DIR`
    /// arrives unresolved. Compare only the spelling we were handed and the two
    /// never match, so selection comes back empty and the serve fails with the
    /// error this module exists to prevent — the original bug through a different
    /// door, and silent. Approximates a symlinked component of the runner's
    /// workspace, which is the shape that would trigger it in CI.
    #[test]
    fn resolves_a_tree_reached_through_a_symlinked_parent() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let real = tmp.path().join("real");
        std::fs::create_dir_all(&real).expect("create real tree");
        // The manifest records the resolved root, as the CLI writes it.
        installed(&real, "release-wheel-multi-arch-7-14-0");

        let link = tmp.path().join("link");
        if !try_dir_symlink(&real, &link) {
            return;
        }

        // Selection is handed the unresolved spelling, exactly as CI would.
        assert_eq!(
            runtime_key_to_activate(&link).as_deref(),
            Some("release-wheel-multi-arch-7-14-0"),
            "a tree reached through a symlink must still resolve its runtimes"
        );
    }

    /// The symlink tolerance must not become "any path anywhere": a corpse
    /// pointing outside the tree stays disqualified when the tree is reached
    /// through a link, or the fix above would have re-admitted every poisoned
    /// entry it was meant to skip.
    #[test]
    fn still_skips_a_corpse_when_the_tree_is_reached_through_a_symlink() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let real = tmp.path().join("real");
        std::fs::create_dir_all(&real).expect("create real tree");
        poisoned(&real, "release-wheel-gfx94x-dcgpu-7-13-0");

        let link = tmp.path().join("link");
        if !try_dir_symlink(&real, &link) {
            return;
        }

        assert_eq!(runtime_key_to_activate(&link), None);
    }

    /// A marker naming a poisoned runtime must not override a sound one either:
    /// the pre-warm activates before a scenario poisons the tree, so the stale
    /// marker outlives the runtime it names.
    #[test]
    fn ignores_a_marker_naming_a_runtime_that_left_the_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        poisoned(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        installed(dir, "release-wheel-multi-arch-7-14-0");
        active(dir, "release-wheel-gfx94x-dcgpu-7-13-0");

        assert_eq!(
            runtime_key_to_activate(dir).as_deref(),
            Some("release-wheel-multi-arch-7-14-0")
        );
    }

    /// Every runtime is a corpse: name none. Letting the CLI report "no active
    /// ROCm runtime is configured" beats an activate that cannot succeed.
    #[test]
    fn names_nothing_when_every_runtime_left_the_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        poisoned(dir, "release-wheel-gfx94x-dcgpu-7-13-0");

        assert_eq!(runtime_key_to_activate(dir), None);
    }

    #[test]
    fn ignores_a_manifest_whose_in_tree_install_root_is_missing() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        missing_in_tree(dir, "release-wheel-multi-arch-7-14-0");

        assert_eq!(runtime_key_to_activate(dir), None);
    }

    /// The diagnostic reports the tree as it is: a skipped runtime still has to
    /// appear, or "no runtime to activate" names an empty tree that isn't empty.
    #[test]
    fn reports_a_skipped_runtime_in_the_registry_listing() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        poisoned(dir, "release-wheel-gfx94x-dcgpu-7-13-0");

        assert_eq!(
            registry_runtime_keys(dir),
            vec!["release-wheel-gfx94x-dcgpu-7-13-0"]
        );
    }

    /// A marker with a blank key names nothing.
    #[test]
    fn treats_a_blank_marker_key_as_absent() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        installed(dir, "release-wheel-multi-arch-7-14-0");
        active(dir, "   ");

        assert_eq!(runtime_key_to_activate(dir), None);
    }

    /// A leg pinned to an older SDK than the newest installed one: the pin the
    /// pre-warm activated wins over the newest-first inventory order.
    #[test]
    fn unset_activation_keeps_the_pinned_runtime_over_the_newest() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-multi-arch-7-14-1");
        installed(dir, "release-wheel-multi-arch-10-1-0");
        active(dir, "release-wheel-multi-arch-7-14-1");
        let inventory = "release-wheel-multi-arch-10-1-0 x\nrelease-wheel-multi-arch-7-14-1 y\n";

        assert_eq!(
            runtime_key_when_unset(Some(dir), inventory).as_deref(),
            Some("release-wheel-multi-arch-7-14-1")
        );
    }

    /// A tree holding two runtimes and no marker names none of its own, so the
    /// newest canonical runtime in the inventory stands in. This is the fallback
    /// as the harness reaches it with a shared tree: `runtime_key_to_activate`
    /// declines to pick one of several runtimes, so `or_else` runs.
    #[test]
    fn unset_activation_falls_back_to_the_newest_canonical_runtime() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-multi-arch-7-14-1");
        installed(dir, "release-wheel-multi-arch-10-1-0");
        let inventory = "release-wheel-multi-arch-10-1-0 x\nrelease-wheel-multi-arch-7-14-1 y\n";

        assert_eq!(
            runtime_key_when_unset(Some(dir), inventory).as_deref(),
            Some("release-wheel-multi-arch-10-1-0")
        );
    }

    /// A marker naming a runtime that left the tree is no pin: the fallback
    /// takes over rather than the stale key being named, which only holds if the
    /// marker is read through `runtime_key_to_activate`'s registry check.
    #[test]
    fn unset_activation_ignores_a_marker_naming_a_runtime_that_left_the_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-multi-arch-7-14-1");
        installed(dir, "release-wheel-multi-arch-10-1-0");
        active(dir, "release-wheel-multi-arch-7-13-0");
        let inventory = "release-wheel-multi-arch-10-1-0 x\nrelease-wheel-multi-arch-7-14-1 y\n";

        assert_eq!(
            runtime_key_when_unset(Some(dir), inventory).as_deref(),
            Some("release-wheel-multi-arch-10-1-0")
        );
    }

    /// No shared tree configured (a local run, `E2E_SHARED_RUNTIMES_DIR` unset):
    /// the inventory alone decides.
    #[test]
    fn unset_activation_without_a_shared_tree_uses_the_inventory() {
        let inventory = "release-wheel-multi-arch-10-1-0 x\nrelease-wheel-multi-arch-7-14-1 y\n";
        assert_eq!(
            runtime_key_when_unset(None, inventory).as_deref(),
            Some("release-wheel-multi-arch-10-1-0")
        );
    }

    /// Neither the tree nor the inventory names a canonical runtime: name none,
    /// so the step's panic reports it instead of activating a guess.
    #[test]
    fn unset_activation_names_nothing_when_neither_source_does() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        installed(dir, "release-wheel-gfx94x-dcgpu-7-13-0");
        installed(dir, "release-wheel-gfx110x-all-7-13-0");

        assert_eq!(
            runtime_key_when_unset(Some(dir), "release-wheel-gfx94x-dcgpu-7-13-0 x\n"),
            None
        );
    }

    /// A runtime whose manifest records `python_executable` at `<root>/bin/python`,
    /// with `bin/` holding whatever the caller plants. The interpreter itself is
    /// left to the caller: its state is what the tests differ on.
    fn plant_runtime_with_interpreter(dir: &Path, key: &str) -> std::path::PathBuf {
        let root = dir.join("wheel").join(key);
        let python = root.join("bin").join("python");
        std::fs::create_dir_all(root.join("bin")).expect("create bin");
        write(
            &dir.join("registry").join(format!("{key}.json")),
            &serde_json::json!({
                "runtime_key": key,
                "install_root": root,
                "python_executable": python,
            })
            .to_string(),
        );
        python
    }

    fn report(dir: &Path, key: &str) -> String {
        activation_failure_report(
            Some(dir),
            key,
            1,
            "stdout-marker",
            "Error: runtime Python executable is missing",
            "release-wheel-multi-arch-10-2-0 (inventory text)\n",
        )
    }

    /// The failure this evidence exists for: `bin/python` is a symlink and its
    /// target is gone, so the CLI says the executable is "missing" while the
    /// folder holds an entry named `python`. The report has to say that it is a
    /// symlink, where it points, and that the target does not resolve; "absent"
    /// would send the reader after a different cause.
    #[cfg(unix)]
    #[test]
    fn report_names_a_dangling_interpreter_symlink_and_its_target() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        let python = plant_runtime_with_interpreter(dir, "release-wheel-multi-arch-10-2-0");
        let target = dir.join("rocm-e2e-gone/data/python/cpython-3.14/bin/python3.14");
        std::os::unix::fs::symlink(&target, &python).expect("plant dangling link");

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains("failed (rc=1)") && text.contains("runtime Python executable is missing"),
            "the CLI's own failure leads the report:\n{text}"
        );
        assert!(
            text.contains(&format!("symlink -> {}", target.display())),
            "the link and its target are named:\n{text}"
        );
        assert!(
            text.contains("target does not resolve"),
            "a dangling target is called dangling:\n{text}"
        );
        assert!(
            !text.contains("absent"),
            "an entry that exists is not reported as absent:\n{text}"
        );
        assert!(
            text.contains("stdout-marker"),
            "the CLI's stdout is kept:\n{text}"
        );
        assert!(
            text.contains(&format!(
                "install_root {}",
                dir.join("wheel/release-wheel-multi-arch-10-2-0").display()
            )) && text.contains(&format!("python_executable {}", python.display())),
            "the manifest's recorded paths are named:\n{text}"
        );
    }

    /// No `python` entry at all: say it is absent and show what `bin/` does hold,
    /// so a half-written install (`pip` but no interpreter) reads differently
    /// from a runtime folder that was removed whole.
    #[test]
    fn report_lists_the_folder_when_the_interpreter_is_absent() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        let python = plant_runtime_with_interpreter(dir, "release-wheel-multi-arch-10-2-0");
        write(&python.with_file_name("pip"), "#!stub\n");

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains("python_executable") && text.contains("absent"),
            "the missing interpreter is reported as absent:\n{text}"
        );
        assert!(
            text.contains("pip (file)"),
            "what the interpreter's folder does hold is listed:\n{text}"
        );
    }

    /// An interpreter that is there is reported as there. A report that cried
    /// "absent" for a healthy tree would send the next reader after a fault that
    /// is not one.
    #[test]
    fn report_calls_a_present_interpreter_a_file() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        let python = plant_runtime_with_interpreter(dir, "release-wheel-multi-arch-10-2-0");
        write(&python, "#!stub\n");

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains("regular file"),
            "a present interpreter is a regular file:\n{text}"
        );
        assert!(
            !text.contains("absent") && !text.contains("does not resolve"),
            "nothing is reported missing:\n{text}"
        );
    }

    /// The runtime that failed is one entry of a tree that holds several; whether
    /// its siblings are intact says if the damage is one install's or the tree's.
    /// Also carries the marker, since a leg that activated another runtime last
    /// leaves its name there.
    #[test]
    fn report_compares_every_registered_interpreter_and_the_marker() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        // Created in the order release, oldest, nightly: neither the key order nor
        // its reverse, so a registry listing in creation order or in reverse is
        // unsorted either way.
        let broken = plant_runtime_with_interpreter(dir, "release-wheel-multi-arch-10-2-0");
        let oldest = plant_runtime_with_interpreter(dir, "oldest-wheel-multi-arch-9-9-9");
        write(&oldest, "#!stub\n");
        let intact =
            plant_runtime_with_interpreter(dir, "nightly-wheel-multi-arch-10-3-0a20261203");
        write(&intact, "#!stub\n");
        // The shape the CLI writes (`ActiveRuntimeMarker`, pretty-printed), so the
        // assertion below holds for the real file and not only a one-line fixture.
        write(
            &dir.join("active.json"),
            &serde_json::to_string_pretty(&serde_json::json!({
                "runtime_id": "nightly-wheel-multi-arch-10-3-0a20261203",
                "runtime_key": "nightly-wheel-multi-arch-10-3-0a20261203",
                "manifest_path": dir.join("registry/nightly-wheel-multi-arch-10-3-0a20261203.json"),
                "install_root": dir.join("wheel/nightly-wheel-multi-arch-10-3-0a20261203"),
                "previous_runtime_id": null,
                "previous_runtime_key": null,
                "activated_at_unix_ms": 1_796_279_000_000_u64,
            }))
            .expect("serialize marker"),
        );
        assert!(!broken.exists());

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        let line = |key: &str| {
            text.lines()
                .find(|line| line.trim_start().starts_with(&format!("{key}:")))
                .unwrap_or_else(|| panic!("no line for {key}:\n{text}"))
                .to_owned()
        };
        let table = text
            .split("registered runtimes' interpreters:")
            .nth(1)
            .expect("the table is present");
        assert!(
            table.find("nightly-wheel") < table.find("oldest-wheel")
                && table.find("oldest-wheel") < table.find("release-wheel"),
            "the table is in key order, not directory order:\n{text}"
        );
        assert!(line("release-wheel-multi-arch-10-2-0").contains("absent"));
        assert!(line("nightly-wheel-multi-arch-10-3-0a20261203").contains("regular file"));
        assert!(
            text.contains("active.json: {")
                && text.contains(r#""runtime_key": "nightly-wheel-multi-arch-10-3-0a20261203""#)
                && text.contains(r#""activated_at_unix_ms": 1796279000000"#),
            "the marker is quoted as written:\n{text}"
        );
    }

    /// The runtime inventory the CLI printed rides along: it marks a runtime it
    /// cannot use, in the CLI's own words.
    #[test]
    fn report_carries_the_runtime_inventory() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let text = report(tmp.path(), "release-wheel-multi-arch-10-2-0");
        assert!(text.contains("release-wheel-multi-arch-10-2-0 (inventory text)"));
    }

    /// No manifest for the key: say so, rather than panicking or printing nothing,
    /// and still say what the tree holds.
    #[test]
    fn report_survives_a_key_with_no_manifest() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        let other = plant_runtime_with_interpreter(dir, "nightly-wheel-multi-arch-10-3-0a20261203");
        write(&other, "#!stub\n");

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains("no registry manifest"),
            "a key the registry never held is named as such:\n{text}"
        );
        assert!(text.contains("nightly-wheel-multi-arch-10-3-0a20261203:"));
    }

    /// A scenario with no runtimes folder at all has nothing to inspect: the report
    /// still leads with the CLI's failure and says there is no folder, rather than
    /// claiming anything about a tree.
    #[test]
    fn report_without_a_runtimes_folder_still_carries_the_cli_failure() {
        let text = activation_failure_report(None, "k", 2, "out", "err", "");
        assert!(
            text.contains("failed (rc=2)")
                && text.contains("this scenario has no runtimes folder")
                && text.contains("(empty)"),
            "{text}"
        );
    }

    /// The interpreter's path leaves the tree (a manifest written for a deleted
    /// per-scenario temp dir, rocm-cli#315): the nearest folder that exists is a
    /// parent such as the temp dir, whose entries are other jobs' and say nothing
    /// about this runtime, so the report lists none of them.
    #[test]
    fn report_does_not_list_a_folder_outside_the_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let outside = tempfile::TempDir::with_prefix("outside-").expect("temp dir");
        write(&outside.path().join("someone-elses-file"), "x");
        let dir = tmp.path().join("runtimes");
        let key = "release-wheel-multi-arch-10-2-0";
        write(
            &dir.join("registry").join(format!("{key}.json")),
            &serde_json::json!({
                "runtime_key": key,
                "install_root": outside.path().join("gone"),
                "python_executable": outside.path().join("gone/bin/python"),
            })
            .to_string(),
        );

        let text = report(&dir, key);

        assert!(
            text.contains("no folder of the interpreter's path exists inside the tree"),
            "{text}"
        );
        assert!(
            !text.contains("someone-elses-file"),
            "a folder outside the tree is not listed:\n{text}"
        );
    }

    /// The folder the command reads is the scenario's `data/runtimes`, a link to
    /// the shared tree when linking worked. The report names the link and its
    /// target, so a failed link (an empty directory in its place) reads differently
    /// from a healthy tree.
    #[cfg(unix)]
    #[test]
    fn report_names_a_runtimes_folder_that_is_a_link() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let shared = tmp.path().join("shared");
        let python = plant_runtime_with_interpreter(&shared, "release-wheel-multi-arch-10-2-0");
        write(&python, "#!stub\n");
        let link = tmp.path().join("data-runtimes");
        std::os::unix::fs::symlink(&shared, &link).expect("link the tree");

        let text = report(&link, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains(&format!(
                "runtimes folder {}: symlink -> {}",
                link.display(),
                shared.display()
            )) && text.contains("target is a directory"),
            "{text}"
        );
    }

    /// A folder of more entries than the listing shows: the first forty by name,
    /// whatever order they were created in, and a count of the rest. A fixture with
    /// one entry per folder would pass with the bound and the sort removed.
    #[test]
    fn report_bounds_the_folder_listing_and_counts_the_rest() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        let python = plant_runtime_with_interpreter(dir, "release-wheel-multi-arch-10-2-0");
        let bin = python.parent().expect("bin folder").to_path_buf();
        // Neither ascending nor descending, so a directory that returns entries in
        // creation order or in reverse still hands them back unsorted.
        for n in (20..=LIST_LIMIT).chain(0..20) {
            write(&bin.join(format!("f{n:02}")), "x");
        }

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains("f00 (file), f01 (file)") && text.contains("f39 (file)"),
            "the first entries by name are shown, in order:\n{text}"
        );
        assert!(
            !text.contains("f40 (file)") && text.contains(", ... and 1 more"),
            "the entry past the bound is counted, not named:\n{text}"
        );
    }

    /// Past the read bound the listing says it stopped reading, since the names it
    /// shows are then the first by name among those examined and not among all.
    #[test]
    fn report_says_when_the_folder_read_was_cut_off() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        let python = plant_runtime_with_interpreter(dir, "release-wheel-multi-arch-10-2-0");
        let bin = python.parent().expect("bin folder").to_path_buf();
        for n in 0..=LIST_READ_LIMIT {
            std::fs::write(bin.join(format!("f{n:04}")), "").expect("write entry");
        }

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains(&format!("read stopped after {LIST_READ_LIMIT} entries"))
                && text.contains(&format!(", ... and {} more", LIST_READ_LIMIT - LIST_LIMIT)),
            "the cut-off and the count of what was examined are stated:\n{text}"
        );
    }

    /// The interpreter's own folder is gone but the runtime's folder is not: the
    /// listing is of the nearest folder that exists inside the tree, which says the
    /// install was removed below it and not that nothing was ever there.
    #[test]
    fn report_walks_up_to_the_nearest_existing_folder_inside_the_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let dir = tmp.path();
        let python = plant_runtime_with_interpreter(dir, "release-wheel-multi-arch-10-2-0");
        let root = python
            .parent()
            .and_then(Path::parent)
            .expect("install root")
            .to_path_buf();
        std::fs::remove_dir_all(root.join("bin")).expect("remove bin");
        write(&root.join(".rocm-cli-runtime.json"), "{}");

        let text = report(dir, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains(&format!(
                "nearest existing folder inside the tree {} holds: .rocm-cli-runtime.json (file)",
                root.display()
            )),
            "{text}"
        );
    }

    /// The production shape: the command reads `data/runtimes`, a link to the
    /// shared tree, while the manifests record the shared tree's own path. The
    /// walk up has to accept a recorded path through either spelling, or it reports
    /// "no folder inside the tree" for a tree that has one.
    #[cfg(unix)]
    #[test]
    fn report_lists_the_folder_when_the_tree_is_reached_through_a_link() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let shared = tmp.path().join("shared");
        let python = plant_runtime_with_interpreter(&shared, "release-wheel-multi-arch-10-2-0");
        write(&python.with_file_name("pip"), "#!stub\n");
        let link = tmp.path().join("data-runtimes");
        std::os::unix::fs::symlink(&shared, &link).expect("link the tree");

        let text = report(&link, "release-wheel-multi-arch-10-2-0");

        assert!(
            text.contains("nearest existing folder inside the tree") && text.contains("pip (file)"),
            "{text}"
        );
    }

    /// A prewarm dir shaped as `xtask e2e-prewarm` lays it out (`<prewarm>/data/
    /// runtimes`) and a scenario whose own `data/runtimes` links to it, as
    /// `E2eWorld::use_shared_runtimes` leaves it. `None` when this host will not
    /// create the link.
    fn scenario_sharing_the_tree(tmp: &Path) -> Option<(PathBuf, PathBuf)> {
        let shared = tmp.join("prewarm").join("data").join("runtimes");
        let scenario_data = tmp.join("rocm-e2e-abc").join("data");
        std::fs::create_dir_all(&shared).expect("create shared tree");
        std::fs::create_dir_all(&scenario_data).expect("create scenario data dir");
        try_dir_symlink(&shared, &scenario_data.join("runtimes")).then_some((scenario_data, shared))
    }

    /// A scenario data dir whose `runtimes` *is* the shared tree rather than a link to
    /// it, which every platform can build without the symlink privilege Windows runners
    /// often lack. Returns `(scenario data dir, shared tree)`.
    fn scenario_whose_runtimes_is_the_tree(tmp: &Path) -> (PathBuf, PathBuf) {
        let data = tmp.join("data");
        let shared = data.join("runtimes");
        std::fs::create_dir_all(&shared).expect("create runtimes");
        (data, shared)
    }

    /// The regression this function exists for (rocm-cli#1260). A scenario that
    /// shares the tree must hand `uv` an interpreter folder that outlives the
    /// scenario's data dir, or the runtime it installs links to an interpreter
    /// that is deleted with the scenario, and the next scenario cannot activate it.
    #[test]
    fn a_scenario_sharing_the_tree_installs_interpreters_beside_the_tree() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let Some((scenario_data, shared)) = scenario_sharing_the_tree(tmp.path()) else {
            return;
        };

        assert_eq!(
            python_install_dir_env(&scenario_data, Some(&shared), None),
            Some((
                "UV_PYTHON_INSTALL_DIR",
                tmp.path().join("prewarm").join("data").join("python")
            )),
            "the pre-warm's own `<data>/python`, which a scenario cannot delete"
        );
    }

    /// The same decision where the scenario's `data/runtimes` is the shared tree
    /// itself, so it runs wherever symlinks cannot be made.
    #[test]
    fn a_runtimes_folder_that_is_the_shared_tree_counts_as_sharing_it() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let (data, shared) = scenario_whose_runtimes_is_the_tree(tmp.path());

        assert_eq!(
            python_install_dir_env(&data, Some(&shared), None),
            Some(("UV_PYTHON_INSTALL_DIR", data.join("python")))
        );
    }

    /// The folder is built from the shared tree as it was given, which is the spelling
    /// the lanes export and the pre-warm's `ROCM_CLI_DATA_DIR` had, and the tree is
    /// recognised however it was spelled: a runner's workspace can sit behind a symlinked
    /// parent (rocm-cli#322), so the job's spelling and the scenario's link can differ.
    #[test]
    fn a_shared_tree_reached_through_a_symlinked_parent_is_recognised_as_given() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let real = tmp.path().join("real");
        let via = tmp.path().join("via");
        let real_runtimes = real.join("data").join("runtimes");
        let scenario_data = tmp.path().join("rocm-e2e-abc").join("data");
        std::fs::create_dir_all(&real_runtimes).expect("create real tree");
        std::fs::create_dir_all(&scenario_data).expect("create scenario data dir");
        if !try_dir_symlink(&real, &via) {
            return;
        }
        // The scenario links the resolved tree, the job names it through `via`.
        if !try_dir_symlink(&real_runtimes, &scenario_data.join("runtimes")) {
            return;
        }
        let shared_as_given = via.join("data").join("runtimes");

        assert_eq!(
            python_install_dir_env(&scenario_data, Some(&shared_as_given), None),
            Some(("UV_PYTHON_INSTALL_DIR", via.join("data").join("python")))
        );
    }

    /// A scenario that did not opt in keeps its own, empty `data/runtimes` and the
    /// CLI's own interpreter folder: the clean-slate scenarios assert on exactly
    /// that, and nothing they install outlives them.
    #[test]
    fn a_scenario_with_its_own_runtimes_folder_keeps_the_cli_default() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let shared = tmp.path().join("prewarm").join("data").join("runtimes");
        let scenario_data = tmp.path().join("rocm-e2e-abc").join("data");
        std::fs::create_dir_all(&shared).expect("create shared tree");
        std::fs::create_dir_all(scenario_data.join("runtimes")).expect("create own runtimes");

        assert_eq!(
            python_install_dir_env(&scenario_data, Some(&shared), None),
            None
        );
    }

    /// No shared tree configured (a local run), a scenario data dir with no
    /// `runtimes` at all, and a shared tree that is gone, each leave the default in
    /// place rather than naming a folder.
    #[test]
    fn no_shared_tree_or_a_missing_folder_keeps_the_cli_default() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let shared = tmp.path().join("prewarm").join("data").join("runtimes");
        let scenario_data = tmp.path().join("rocm-e2e-abc").join("data");
        std::fs::create_dir_all(&scenario_data).expect("create scenario data dir");
        std::fs::create_dir_all(&shared).expect("create shared tree");
        assert_eq!(
            python_install_dir_env(&scenario_data, Some(&shared), None),
            None,
            "no runtimes folder in the scenario, though the shared tree exists"
        );

        std::fs::remove_dir_all(&shared).expect("remove shared tree");
        std::fs::create_dir_all(scenario_data.join("runtimes")).expect("create own runtimes");
        assert_eq!(
            python_install_dir_env(&scenario_data, Some(&shared), None),
            None,
            "the shared tree does not exist"
        );
        assert_eq!(
            python_install_dir_env(&scenario_data, None, None),
            None,
            "no shared tree is configured"
        );
    }

    /// The folder is derived from the `<prewarm>/data/runtimes` layout the lanes export,
    /// so a shared tree named otherwise gets no folder rather than one beside an
    /// unrelated parent.
    #[test]
    fn a_shared_tree_not_named_runtimes_keeps_the_cli_default() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let data = tmp.path().join("data");
        let shared = data.join("tree");
        std::fs::create_dir_all(&shared).expect("create tree");
        // The scenario's `runtimes` is this very folder, so only the name can decide.
        let scenario_data = tmp.path().join("scenario");
        std::fs::create_dir_all(&scenario_data).expect("create scenario data dir");
        if !try_dir_symlink(&shared, &scenario_data.join("runtimes")) {
            return;
        }

        assert_eq!(
            python_install_dir_env(&scenario_data, Some(&shared), None),
            None
        );
    }

    /// The CLI honours an interpreter folder the job environment already names
    /// (`resolve_uv_python_install_dir` in `crates/rocm-core/src/uv.rs`), and the
    /// pre-warm used it too, so the interpreters are already where that names.
    /// A blank value counts as unset there, so it does here. Built on the shape that
    /// needs no symlink, so it runs wherever the tests run.
    #[test]
    fn an_interpreter_folder_the_environment_names_is_left_alone() {
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        let (data, shared) = scenario_whose_runtimes_is_the_tree(tmp.path());

        assert_eq!(
            python_install_dir_env(&data, Some(&shared), Some(OsStr::new("/opt/py"))),
            None
        );
        for blank in ["", "   "] {
            assert_eq!(
                python_install_dir_env(&data, Some(&shared), Some(OsStr::new(blank))),
                Some(("UV_PYTHON_INSTALL_DIR", data.join("python"))),
                "blank {blank:?} should count as unset"
            );
        }
    }

    /// The variable and the folder are the CLI's own, not a copy that can drift: what
    /// this returns for the pre-warm's data dir is what `uv_command_env` hands `uv`
    /// for it. Skipped when the process environment already names an interpreter
    /// folder, because the CLI then yields none.
    #[test]
    fn the_name_and_folder_are_the_ones_the_cli_gives_uv_for_the_prewarm_data_dir() {
        if std::env::var_os(rocm_core::uv::UV_PYTHON_INSTALL_DIR_ENV)
            .is_some_and(|value| !value.to_string_lossy().trim().is_empty())
        {
            eprintln!("SKIPPED: UV_PYTHON_INSTALL_DIR is set in this environment");
            return;
        }
        let tmp = tempfile::TempDir::with_prefix("shared-runtime-").expect("temp dir");
        // Built under the temp dir's REAL location, because the two sides answer
        // differently for a route: `managed_python_dir` in `crates/rocm-core/src/uv.rs`
        // resolves the folder it hands `uv` through symlinks (ROCMAI-1591), and this
        // function deliberately does not — it returns the spelling the lanes export.
        // With no link anywhere in the fixture the comparison turns on the folder the
        // two name rather than on whether this host's temp dir happens to be reached
        // through one (macOS's is: `/var` -> `/private/var`; most Linux runners' is not).
        let root =
            rocm_core::canonicalize_for_compare(tmp.path()).expect("canonicalize the temp dir");
        let (data, shared) = scenario_whose_runtimes_is_the_tree(&root);
        let (name, dir) = python_install_dir_env(&data, Some(&shared), None)
            .expect("a scenario sharing the tree names a folder");
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: data,
            cache_dir: root.join("cache"),
        };

        let cli = rocm_core::uv::uv_command_env(&paths)
            .into_iter()
            .find(|(key, _)| key == rocm_core::uv::UV_PYTHON_INSTALL_DIR_ENV)
            .expect("the CLI sets the interpreter folder for uv");

        // The CLI normalises its path for the host (a Windows drive letter, separators);
        // the harness does not, so compare after the same normalisation.
        assert_eq!(
            (
                name,
                rocm_core::normalize_runtime_path_for_host(&dir)
                    .to_string_lossy()
                    .into_owned()
            ),
            (cli.0.as_str(), cli.1)
        );
    }
}
