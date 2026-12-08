// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Pick which runtime a scenario should activate out of a shared pre-warm tree, and where
//! a scenario sharing it keeps `uv`'s interpreters.
//!
//! Scenarios that only need *a* runtime present point their `data/runtimes` at a
//! shared, install-once tree (see `E2eWorld::use_shared_runtimes`). Serving out of
//! that tree used to need no further wiring: the CLI auto-selects a runtime when
//! exactly one is installed, and the tree held exactly one.
//!
//! That stopped being true once the pre-warm started adopting a newer runtime
//! side by side with the old one. The CLI's auto-selection is deliberately
//! all-or-nothing — with two installed it refuses to guess and serve fails with
//! "no active ROCm runtime is configured" — so a tree holding more than one
//! silently broke every GPU serve scenario. The count is not something the suite
//! controls: it follows whatever the upstream channel index has published.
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
//! Sharing the tree also means sharing what its environments link to. On a Unix host a
//! wheel runtime's `bin/python` is a link to the interpreter `uv` provisioned, and
//! `validate_wheel_runtime_manifest` in `apps/rocm/src/runtime_registry.rs` refuses to
//! activate a runtime whose `bin/python` is not a file. The CLI keeps `uv`'s interpreters
//! in `<data dir>/python` (`managed_python_dir` in `crates/rocm-core/src/uv.rs`), and a
//! scenario's data dir is deleted with the scenario, so a runtime a scenario installs into
//! the shared tree would outlive the interpreter it links to. [`python_install_dir_env`]
//! names the interpreter folder that lives as long as the tree does.

use std::ffi::OsStr;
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
        let (data, shared) = scenario_whose_runtimes_is_the_tree(tmp.path());
        let (name, dir) = python_install_dir_env(&data, Some(&shared), None)
            .expect("a scenario sharing the tree names a folder");
        let paths = rocm_core::AppPaths {
            config_dir: tmp.path().join("config"),
            data_dir: data,
            cache_dir: tmp.path().join("cache"),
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
