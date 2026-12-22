// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What a running vLLM server took from the managed TheRock runtime: the judging
//! half of `serve-90`.
//!
//! The scenario reads the server's `/proc/<pid>/environ` and `/proc/<pid>/maps`
//! and the runtime the engine recorded for the service in its state file; this
//! module holds the rules over those plain values, so its own `#[test]`s run (the
//! `e2e` target's step functions are not run by `cargo test`).
//!
//! Three things are held to the recorded runtime, as the manual acceptance
//! script they replace held them:
//!
//! - the SDK variables the server inherited name the recorded runtime root, and
//!   its `bin` folder when one is recorded ([`check_managed_env`]);
//! - the server carries the id of the runtime it was started for
//!   ([`check_managed_env`]);
//! - the HIP runtime and at least one ROCm math library are mapped into the
//!   process, and every one of them was loaded from the runtime's SDK wheel
//!   folders ([`check_loaded_modules`]).
//!
//! The library check is a lower-case prefix of the mapped path that ends at a
//! folder boundary: a folder whose name merely begins with a root's name (a
//! `_rocm_sdk_core_unofficial` beside `_rocm_sdk_core`) does not pass. The
//! mapped paths come from `/proc/<pid>/maps`, so the separator is `/`. The
//! sibling folders a root may load from are named by [`managed_module_roots`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The HIP runtime library. It must be among the loaded modules.
pub const HIP_MODULE: &str = "libamdhip64";

/// The ROCm math libraries, of which at least one must be loaded.
pub const MATH_MODULES: [&str; 3] = ["libhipblas", "libhipblaslt", "librocblas"];

/// The runtime an engine recorded for a running service, read from its state
/// file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedRuntime {
    /// The server process: `server_pid`, or `pid` when that is absent or zero.
    pub pid: u64,
    /// `therock_runtime_env.root`: the SDK root the engine set `ROCM_PATH` and its
    /// siblings to.
    pub root: String,
    /// `therock_runtime_env.bin`, when the runtime has one.
    pub bin: Option<String>,
    /// The `runtime_id` the service was started for.
    pub runtime_id: Option<String>,
}

/// The runtime recorded in an engine state file, or why it records none.
///
/// A state with no `therock_runtime_env.root` is the state of a server that was
/// not started from a managed runtime, for instance through an external
/// `ROCM_CLI_VLLM_COMMAND` or `ROCM_CLI_VLLM_PYTHON`, and it fails here.
pub fn recorded_runtime(state: &Value) -> Result<RecordedRuntime, String> {
    let pid = ["server_pid", "pid"]
        .into_iter()
        .find_map(|key| state.get(key).and_then(Value::as_u64).filter(|p| *p != 0));
    let runtime_env = state.get("therock_runtime_env");
    let text = |key: &str| {
        runtime_env
            .and_then(|env| env.get(key))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    let (Some(pid), Some(root)) = (pid, text("root")) else {
        return Err("state is missing server_pid/pid or therock_runtime_env.root".to_owned());
    };
    Ok(RecordedRuntime {
        pid,
        root,
        bin: text("bin"),
        runtime_id: state
            .get("runtime_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
    })
}

/// The variables of a `/proc/<pid>/environ`: entries are separated by NUL, an
/// entry without `=` is dropped, and the value keeps any `=` it contains.
pub fn parse_environ(bytes: &[u8]) -> BTreeMap<String, String> {
    bytes
        .split(|byte| *byte == 0)
        .filter_map(|entry| {
            let at = entry.iter().position(|byte| *byte == b'=')?;
            Some((
                String::from_utf8_lossy(&entry[..at]).into_owned(),
                String::from_utf8_lossy(&entry[at + 1..]).into_owned(),
            ))
        })
        .collect()
}

/// Holds the server's inherited environment to the recorded runtime, returning
/// the variables that were checked.
pub fn check_managed_env(
    env: &BTreeMap<String, String>,
    runtime: &RecordedRuntime,
) -> Result<BTreeMap<String, String>, String> {
    let mut expected: Vec<(&str, &str)> = ["ROCM_SDK_ROOT", "ROCM_PATH", "ROCM_HOME", "HIP_PATH"]
        .into_iter()
        .map(|key| (key, runtime.root.as_str()))
        .collect();
    if let Some(bin) = runtime.bin.as_deref() {
        expected.push(("ROCM_CLI_THEROCK_SDK_BIN", bin));
    }
    let mut verified = BTreeMap::new();
    for (key, value) in expected {
        let got = env.get(key).map(String::as_str);
        if got != Some(value) {
            return Err(format!(
                "managed TheRock env mismatch for {key}: expected {value:?}, got {got:?}"
            ));
        }
        verified.insert(key.to_owned(), value.to_owned());
    }
    // Both sides must name a runtime: two absent ids are not a match.
    let id = env.get("ROCM_CLI_THEROCK_RUNTIME_ID").map(String::as_str);
    if id.is_none() || id != runtime.runtime_id.as_deref() {
        return Err(format!(
            "ROCM_CLI_THEROCK_RUNTIME_ID does not match service state: \
             the server has {id:?}, the state records {:?}",
            runtime.runtime_id
        ));
    }
    Ok(verified)
}

/// The path column of a `/proc/<pid>/maps` line (`address perms offset dev inode
/// path`). The path may hold spaces, and a deleted file's ends in ` (deleted)`.
fn maps_path(line: &str) -> Option<&str> {
    let mut rest = line.trim_start();
    for _ in 0..5 {
        let end = rest.find(char::is_whitespace)?;
        rest = rest[end..].trim_start();
    }
    let path = rest.trim_end();
    (!path.is_empty()).then_some(path)
}

/// The first mapped path of each wanted module: the HIP runtime and each of
/// `math_modules`. A module is wanted when a mapped file name, lower-cased,
/// starts with `<module>.so`.
pub fn loaded_modules(maps: &str, math_modules: &[&str]) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    for line in maps.lines().filter(|line| line.contains('/')) {
        let Some(path) = maps_path(line) else {
            continue;
        };
        let name = Path::new(path)
            .file_name()
            .map(|name| name.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        for module in std::iter::once(HIP_MODULE).chain(math_modules.iter().copied()) {
            if name.starts_with(&format!("{}.so", module.to_lowercase())) {
                found
                    .entry(module.to_owned())
                    .or_insert_with(|| path.to_owned());
            }
        }
    }
    found
}

/// Holds the loaded modules to the runtime's SDK folders.
///
/// The HIP runtime and at least one of `math_modules` must be loaded, and every
/// loaded module's path must lie inside one of `roots` (lower-case, see
/// [`managed_module_roots`]): begin with the root and continue at a `/`, so a
/// sibling folder that only shares the root's leading characters is outside.
pub fn check_loaded_modules(
    modules: &BTreeMap<String, String>,
    math_modules: &[&str],
    roots: &BTreeSet<String>,
) -> Result<(), String> {
    if !modules.contains_key(HIP_MODULE) {
        return Err(format!("missing loaded HIP module: {HIP_MODULE}"));
    }
    if !math_modules
        .iter()
        .any(|module| modules.contains_key(*module))
    {
        return Err(format!(
            "missing loaded ROCm math module; expected one of {math_modules:?}"
        ));
    }
    for (module, path) in modules {
        let lower = path.to_lowercase();
        if !roots.iter().any(|root| is_within(&lower, root)) {
            return Err(format!(
                "{module} did not load from managed TheRock SDK wheel directories: {path}"
            ));
        }
    }
    Ok(())
}

/// Whether lower-case `path` is `root` or lies beneath it: it starts with `root`
/// and what follows is nothing or begins at a `/`. A trailing `/` on `root` is
/// not part of its name.
fn is_within(path: &str, root: &str) -> bool {
    path.strip_prefix(root.trim_end_matches('/'))
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// The lower-case folders a runtime's libraries may load from.
///
/// These are the root and its resolved path and, for a root named `_rocm_sdk_*`,
/// each `_rocm_sdk_*` folder beside it (the SDK is split over several wheels),
/// with their resolved paths. `canonical` resolves a path; `siblings` are the
/// `_rocm_sdk_*` folders beside the root, see [`sibling_sdk_dirs`].
pub fn managed_module_roots(
    runtime_root: &Path,
    canonical: impl Fn(&Path) -> PathBuf,
    siblings: &[PathBuf],
) -> BTreeSet<String> {
    let lower = |path: &Path| path.to_string_lossy().to_lowercase();
    let mut roots = BTreeSet::from([lower(runtime_root), lower(&canonical(runtime_root))]);
    let split_sdk = runtime_root
        .file_name()
        .is_some_and(|name| name.to_string_lossy().starts_with("_rocm_sdk_"));
    if split_sdk {
        for sibling in siblings {
            roots.insert(lower(sibling));
            roots.insert(lower(&canonical(sibling)));
        }
    }
    roots
}

/// The `_rocm_sdk_*` folders beside `runtime_root`, in name order. None when the
/// parent cannot be listed.
pub fn sibling_sdk_dirs(runtime_root: &Path) -> Vec<PathBuf> {
    let Some(parent) = runtime_root.parent() else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with("_rocm_sdk_")
        })
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();
    dirs
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const ROOT: &str = "/venv/lib/python3.12/site-packages/_rocm_sdk_core";
    const LIBS: &str = "/venv/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx120x_all";

    fn runtime() -> RecordedRuntime {
        RecordedRuntime {
            pid: 4242,
            root: ROOT.to_owned(),
            bin: Some(format!("{ROOT}/bin")),
            runtime_id: Some("therock-release:gfx120X-all".to_owned()),
        }
    }

    fn good_env() -> BTreeMap<String, String> {
        let mut env = BTreeMap::new();
        for key in ["ROCM_SDK_ROOT", "ROCM_PATH", "ROCM_HOME", "HIP_PATH"] {
            env.insert(key.to_owned(), ROOT.to_owned());
        }
        env.insert("ROCM_CLI_THEROCK_SDK_BIN".to_owned(), format!("{ROOT}/bin"));
        env.insert(
            "ROCM_CLI_THEROCK_RUNTIME_ID".to_owned(),
            "therock-release:gfx120X-all".to_owned(),
        );
        env.insert("PATH".to_owned(), "/usr/bin".to_owned());
        env
    }

    fn roots() -> BTreeSet<String> {
        managed_module_roots(Path::new(ROOT), Path::to_path_buf, &[PathBuf::from(LIBS)])
    }

    fn maps_with(lines: &[&str]) -> String {
        lines.join("\n")
    }

    fn mapped(path: &str) -> String {
        format!("7f3a00000000-7f3a00200000 r-xp 00000000 08:01 1234  {path}")
    }

    // The state file.

    #[test]
    fn the_recorded_runtime_is_read_from_the_state_file() {
        let state = json!({
            "server_pid": 4242,
            "runtime_id": "therock-release:gfx120X-all",
            "therock_runtime_env": {"root": ROOT, "bin": format!("{ROOT}/bin")},
        });
        assert_eq!(recorded_runtime(&state), Ok(runtime()));
    }

    #[test]
    fn the_pid_falls_back_to_pid_when_server_pid_is_absent_or_zero() {
        let env = json!({"root": ROOT});
        for state in [
            json!({"pid": 7, "therock_runtime_env": env}),
            json!({"server_pid": 0, "pid": 7, "therock_runtime_env": env}),
        ] {
            assert_eq!(recorded_runtime(&state).map(|r| r.pid), Ok(7), "{state}");
        }
    }

    #[test]
    fn a_state_without_a_pid_or_a_runtime_root_is_refused() {
        let message = "state is missing server_pid/pid or therock_runtime_env.root";
        for state in [
            json!({"therock_runtime_env": {"root": ROOT}}),
            json!({"server_pid": 0, "therock_runtime_env": {"root": ROOT}}),
            json!({"server_pid": 4242}),
            json!({"server_pid": 4242, "therock_runtime_env": {}}),
            json!({"server_pid": 4242, "therock_runtime_env": {"root": ""}}),
            json!({"server_pid": 4242, "therock_runtime_env": null}),
        ] {
            assert_eq!(recorded_runtime(&state), Err(message.to_owned()), "{state}");
        }
    }

    #[test]
    fn an_empty_or_null_bin_is_no_bin() {
        for bin in [json!(""), json!(null)] {
            let state = json!({
                "server_pid": 1,
                "therock_runtime_env": {"root": ROOT, "bin": bin},
            });
            assert_eq!(recorded_runtime(&state).map(|r| r.bin), Ok(None));
        }
    }

    // The environment.

    #[test]
    fn an_environ_is_split_on_nul_and_keeps_equals_signs_in_values() {
        let env = parse_environ(b"A=1\0B=x=y\0NOEQUALS\0\0C=\0");
        assert_eq!(env.get("A").map(String::as_str), Some("1"));
        assert_eq!(env.get("B").map(String::as_str), Some("x=y"));
        assert_eq!(env.get("C").map(String::as_str), Some(""));
        assert!(!env.contains_key("NOEQUALS"));
        assert_eq!(env.len(), 3);
    }

    #[test]
    fn an_environ_that_is_not_utf8_is_read_lossily() {
        let env = parse_environ(b"K=caf\xe9\0");
        assert_eq!(env.get("K").map(String::as_str), Some("caf\u{fffd}"));
    }

    #[test]
    fn an_environment_holding_the_recorded_runtime_passes_and_reports_what_it_checked() {
        let verified = check_managed_env(&good_env(), &runtime()).expect("a matching env passes");
        assert_eq!(verified.len(), 5);
        assert_eq!(verified.get("HIP_PATH").map(String::as_str), Some(ROOT));
        assert!(!verified.contains_key("PATH"));
    }

    #[test]
    fn each_sdk_variable_that_names_another_root_is_refused_by_name() {
        for key in [
            "ROCM_SDK_ROOT",
            "ROCM_PATH",
            "ROCM_HOME",
            "HIP_PATH",
            "ROCM_CLI_THEROCK_SDK_BIN",
        ] {
            let mut env = good_env();
            env.insert(key.to_owned(), "/opt/rocm".to_owned());
            let error = check_managed_env(&env, &runtime()).expect_err(key);
            assert!(
                error.contains(&format!("env mismatch for {key}"))
                    && error.contains("\"/opt/rocm\""),
                "{error}"
            );
            let mut env = good_env();
            env.remove(key);
            let error = check_managed_env(&env, &runtime()).expect_err(key);
            assert!(error.contains("got None"), "{key}: {error}");
        }
    }

    #[test]
    fn the_bin_variable_is_held_to_the_runtime_only_when_one_is_recorded() {
        let mut env = good_env();
        env.insert(
            "ROCM_CLI_THEROCK_SDK_BIN".to_owned(),
            "/elsewhere".to_owned(),
        );
        let no_bin = RecordedRuntime {
            bin: None,
            ..runtime()
        };
        assert!(check_managed_env(&env, &no_bin).is_ok());
        env.remove("ROCM_CLI_THEROCK_SDK_BIN");
        assert!(check_managed_env(&env, &no_bin).is_ok());
    }

    #[test]
    fn the_runtime_id_must_be_present_on_both_sides_and_equal() {
        let mut other = good_env();
        other.insert(
            "ROCM_CLI_THEROCK_RUNTIME_ID".to_owned(),
            "therock-release:gfx1151".to_owned(),
        );
        let mut absent = good_env();
        absent.remove("ROCM_CLI_THEROCK_RUNTIME_ID");
        for env in [other, absent] {
            let error = check_managed_env(&env, &runtime()).expect_err("a different id");
            assert!(error.contains("ROCM_CLI_THEROCK_RUNTIME_ID"), "{error}");
        }
        // Two absent ids are not a match.
        let both_absent = RecordedRuntime {
            runtime_id: None,
            ..runtime()
        };
        let mut env = good_env();
        env.remove("ROCM_CLI_THEROCK_RUNTIME_ID");
        assert!(check_managed_env(&env, &both_absent).is_err());
        // The server has an id the state does not record.
        assert!(check_managed_env(&good_env(), &both_absent).is_err());
    }

    // The mapped libraries.

    #[test]
    fn mapped_libraries_are_found_by_file_name_and_the_first_mapping_wins() {
        let maps = maps_with(&[
            "7f00-7f01 rw-p 00000000 00:00 0",
            &mapped(&format!("{LIBS}/lib/libamdhip64.so.7.1")),
            &mapped(&format!("{LIBS}/lib/LIBAMDHIP64.so.7.1")),
            &mapped(&format!("{LIBS}/lib/libhipblas.so.3")),
            &mapped("/usr/lib/libc.so.6"),
        ]);
        let found = loaded_modules(&maps, &MATH_MODULES);
        assert_eq!(
            found.get("libamdhip64").map(String::as_str),
            Some(format!("{LIBS}/lib/libamdhip64.so.7.1").as_str())
        );
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found.contains_key("libhipblas"));
    }

    #[test]
    fn a_library_whose_name_only_contains_a_module_name_is_not_that_module() {
        let maps = maps_with(&[
            &mapped("/x/libhipblaslt.so.1"),
            &mapped("/x/notlibamdhip64.so"),
            &mapped("/x/libamdhip64.a"),
        ]);
        let found = loaded_modules(&maps, &MATH_MODULES);
        // `libhipblaslt.so` is its own module, and is not `libhipblas`.
        assert_eq!(found.keys().collect::<Vec<_>>(), ["libhipblaslt"]);
    }

    #[test]
    fn a_path_with_spaces_and_a_deleted_file_are_read_whole() {
        let maps = maps_with(&[
            &mapped("/my libs/libamdhip64.so.7 (deleted)"),
            &mapped("/my libs/librocblas.so.5"),
        ]);
        let found = loaded_modules(&maps, &MATH_MODULES);
        assert_eq!(
            found.get("libamdhip64").map(String::as_str),
            Some("/my libs/libamdhip64.so.7 (deleted)")
        );
        assert_eq!(
            found.get("librocblas").map(String::as_str),
            Some("/my libs/librocblas.so.5")
        );
    }

    #[test]
    fn a_line_without_a_path_column_is_skipped() {
        let found = loaded_modules("7f00-7f01 r-xp 0 00:00 /libamdhip64.so", &MATH_MODULES);
        assert!(found.is_empty(), "{found:?}");
    }

    fn modules(paths: &[(&str, &str)]) -> BTreeMap<String, String> {
        paths
            .iter()
            .map(|(module, path)| ((*module).to_owned(), (*path).to_owned()))
            .collect()
    }

    #[test]
    fn libraries_from_the_runtimes_wheel_folders_pass() {
        let loaded = modules(&[
            ("libamdhip64", &format!("{ROOT}/lib/libamdhip64.so.7")),
            ("librocblas", &format!("{LIBS}/lib/librocblas.so.5")),
        ]);
        assert_eq!(
            check_loaded_modules(&loaded, &MATH_MODULES, &roots()),
            Ok(())
        );
    }

    #[test]
    fn a_missing_hip_runtime_or_math_library_is_refused() {
        let no_hip = modules(&[("librocblas", &format!("{LIBS}/lib/librocblas.so.5"))]);
        assert_eq!(
            check_loaded_modules(&no_hip, &MATH_MODULES, &roots()),
            Err("missing loaded HIP module: libamdhip64".to_owned())
        );
        let no_math = modules(&[("libamdhip64", &format!("{ROOT}/lib/libamdhip64.so.7"))]);
        let error = check_loaded_modules(&no_math, &MATH_MODULES, &roots()).expect_err("no math");
        assert!(
            error.starts_with("missing loaded ROCm math module"),
            "{error}"
        );
    }

    #[test]
    fn a_library_loaded_from_outside_the_runtime_is_refused_by_name() {
        let loaded = modules(&[
            ("libamdhip64", &format!("{ROOT}/lib/libamdhip64.so.7")),
            ("libhipblas", "/opt/rocm/lib/libhipblas.so.3"),
        ]);
        let error = check_loaded_modules(&loaded, &MATH_MODULES, &roots()).expect_err("outside");
        assert!(
            error.starts_with("libhipblas did not load from managed TheRock SDK wheel directories")
                && error.ends_with("/opt/rocm/lib/libhipblas.so.3"),
            "{error}"
        );
    }

    #[test]
    fn a_library_from_another_tree_that_embeds_a_managed_path_is_refused() {
        // The managed folder must be where the path starts: a copy under some other
        // tree that merely contains it is not the managed SDK.
        let loaded = modules(&[
            ("libamdhip64", &format!("{ROOT}/lib/libamdhip64.so.7")),
            (
                "libhipblas",
                &format!("/srv/shadow{LIBS}/lib/libhipblas.so.3"),
            ),
        ]);
        let error = check_loaded_modules(&loaded, &MATH_MODULES, &roots()).expect_err("embedded");
        assert!(error.starts_with("libhipblas did not load from"), "{error}");
    }

    #[test]
    fn a_library_from_a_sibling_folder_that_extends_a_root_name_is_refused() {
        // `lower.starts_with(root)` alone accepts both: the folder name only
        // begins with the root's name.
        for outside in [
            format!("{ROOT}_unofficial/lib/libhipblas.so.3"),
            format!("{LIBS}2/lib/libhipblas.so.3"),
        ] {
            let loaded = modules(&[
                ("libamdhip64", &format!("{ROOT}/lib/libamdhip64.so.7")),
                ("libhipblas", &outside),
            ]);
            let error = check_loaded_modules(&loaded, &MATH_MODULES, &roots()).expect_err(&outside);
            assert!(
                error.starts_with("libhipblas did not load from") && error.ends_with(&outside),
                "{error}"
            );
        }
    }

    #[test]
    fn a_root_with_a_trailing_slash_still_admits_what_lies_beneath_it() {
        let roots = BTreeSet::from([format!("{ROOT}/").to_lowercase()]);
        let loaded = modules(&[
            ("libamdhip64", &format!("{ROOT}/lib/libamdhip64.so.7")),
            ("libhipblas", &format!("{ROOT}/lib/libhipblas.so.3")),
        ]);
        assert_eq!(check_loaded_modules(&loaded, &MATH_MODULES, &roots), Ok(()));
        let sibling = modules(&[
            ("libamdhip64", &format!("{ROOT}/lib/libamdhip64.so.7")),
            (
                "libhipblas",
                &format!("{ROOT}_unofficial/lib/libhipblas.so.3"),
            ),
        ]);
        assert!(check_loaded_modules(&sibling, &MATH_MODULES, &roots).is_err());
    }

    #[test]
    fn the_path_comparison_ignores_case() {
        let loaded = modules(&[
            (
                "libamdhip64",
                &format!("{ROOT}/lib/libamdhip64.so.7").to_uppercase(),
            ),
            ("libhipblas", &format!("{LIBS}/lib/libhipblas.so.3")),
        ]);
        assert_eq!(
            check_loaded_modules(&loaded, &MATH_MODULES, &roots()),
            Ok(())
        );
    }

    // The folders libraries may load from.

    #[test]
    fn a_split_sdk_root_may_load_from_its_sibling_sdk_folders_and_their_resolved_paths() {
        let resolve = |path: &Path| {
            if path == Path::new(LIBS) {
                PathBuf::from("/real/libs")
            } else {
                path.to_path_buf()
            }
        };
        let roots = managed_module_roots(Path::new(ROOT), resolve, &[PathBuf::from(LIBS)]);
        assert!(roots.contains(&ROOT.to_lowercase()));
        assert!(roots.contains(&LIBS.to_lowercase()));
        assert!(roots.contains("/real/libs"));
    }

    #[test]
    fn a_root_not_named_for_a_split_sdk_loads_only_from_itself() {
        let roots = managed_module_roots(
            Path::new("/venv/rocm_sdk"),
            Path::to_path_buf,
            &[PathBuf::from("/venv/_rocm_sdk_libraries")],
        );
        assert_eq!(roots, BTreeSet::from(["/venv/rocm_sdk".to_owned()]));
    }

    #[test]
    fn the_sibling_folders_are_the_sdk_directories_beside_the_root_in_name_order() {
        let dir = tempfile::tempdir().expect("scratch dir");
        for name in [
            "_rocm_sdk_libraries_b",
            "_rocm_sdk_core",
            "_rocm_sdk_libraries_a",
            "other",
        ] {
            std::fs::create_dir(dir.path().join(name)).expect("create dir");
        }
        std::fs::write(dir.path().join("_rocm_sdk_file"), "").expect("create file");
        let siblings = sibling_sdk_dirs(&dir.path().join("_rocm_sdk_core"));
        let names: Vec<_> = siblings
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            [
                "_rocm_sdk_core",
                "_rocm_sdk_libraries_a",
                "_rocm_sdk_libraries_b"
            ]
        );
        assert!(sibling_sdk_dirs(Path::new("/no/such/parent/_rocm_sdk_core")).is_empty());
    }
}
