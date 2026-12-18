// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What a freshly installed SDK runtime has to hold, judged apart from the
//! scenario steps that read it.
//!
//! A step reads the runtime manifest the install wrote, and asks the runtime's
//! own interpreter two questions (where `rocm_sdk` finds the HIP libraries, and
//! which distributions are installed). The decisions over those answers live here
//! because the test target's own `#[test]`s never run, so only code in this
//! library can have unit tests that run on a host with no GPU. The two Python snippets the
//! steps run are tested on the host's own Python against a stand-in `rocm_sdk`, and those
//! tests skip on a host with no Python.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use serde_json::Value;

use crate::capability::{self, ProbeError};

/// The libraries `rocm_sdk` has to resolve in a working install.
pub const SDK_LIBRARIES: [&str; 2] = ["amdhip64", "hipblas"];

/// The distributions the SDK itself is made of.
pub const SDK_DISTRIBUTIONS: [&str; 2] = ["rocm", "rocm-sdk-core"];

/// The PyTorch packages an SDK install pins alongside the SDK.
pub const TORCH_DISTRIBUTIONS: [&str; 3] = ["torch", "torchvision", "torchaudio"];

/// Every distribution an install has to leave in the runtime: PyTorch's, then the
/// SDK's.
#[must_use]
pub fn runtime_distributions() -> Vec<&'static str> {
    TORCH_DISTRIBUTIONS
        .iter()
        .chain(SDK_DISTRIBUTIONS.iter())
        .copied()
        .collect()
}

/// The family-specific library wheel, which the SDK's package list names by
/// prefix because the rest of its name is the target family.
const LIBRARIES_WHEEL_PREFIX: &str = "rocm-sdk-libraries";

/// Python for the runtime's interpreter: print, as JSON, the files
/// `rocm_sdk.find_libraries` resolves for each of `names`.
#[must_use]
pub fn library_discovery_code(names: &[&str]) -> String {
    format!(
        "import json, rocm_sdk; names = {}; print(json.dumps({{name: [str(path) for path in \
         rocm_sdk.find_libraries(name)] for name in names}}, sort_keys=True))",
        json_list(names)
    )
}

/// Python for the runtime's interpreter: print, as JSON, the installed version
/// of each distribution in `names`.
///
/// A distribution that is not installed makes the interpreter fail, so the step
/// reports that failure rather than a missing key.
#[must_use]
pub fn distribution_probe_code(names: &[&str]) -> String {
    format!(
        "import importlib.metadata as md, json; names = {}; print(json.dumps({{name: \
         md.version(name) for name in names}}, sort_keys=True))",
        json_list(names)
    )
}

fn json_list(names: &[&str]) -> String {
    // A JSON list of strings is also a Python list of strings.
    serde_json::to_string(names).expect("a list of strings serialises")
}

fn string_at<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str)
}

/// What is wrong with a runtime manifest an SDK install wrote, one line each.
///
/// Empty when the manifest records a wheel install whose interpreter exists, a
/// successful `rocm_sdk` probe with real root and bin folders, the SDK's own
/// distributions and the HIP libraries it resolved.
#[must_use]
pub fn manifest_problems(manifest: &Value) -> Vec<String> {
    let mut problems = Vec::new();

    match string_at(manifest, "format") {
        Some("wheel") => {}
        other => problems.push(format!("the manifest format is {other:?}, not \"wheel\"")),
    }
    match string_at(manifest, "python_executable") {
        Some(python) if Path::new(python).is_file() => {}
        Some(python) => problems.push(format!("the runtime's interpreter {python} is not a file")),
        None => problems.push("the manifest records no python_executable".to_owned()),
    }

    let Some(probe) = manifest.get("rocm_sdk").filter(|probe| probe.is_object()) else {
        problems.push("the manifest records no rocm_sdk probe".to_owned());
        return problems;
    };
    if probe.get("import_ok").and_then(Value::as_bool) != Some(true) {
        problems.push("the rocm_sdk probe did not import successfully".to_owned());
    }
    for key in ["root_path", "bin_path"] {
        match string_at(probe, key) {
            Some(folder) if Path::new(folder).is_dir() => {}
            Some(folder) => problems.push(format!("rocm_sdk {key} {folder} is not a folder")),
            None => problems.push(format!("the rocm_sdk probe records no {key}")),
        }
    }

    let names_in = |list: &str, field: &str| -> Vec<String> {
        probe
            .get(list)
            .and_then(Value::as_array)
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| string_at(entry, field))
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    let packages = names_in("packages", "name");
    for required in SDK_DISTRIBUTIONS {
        if !packages.iter().any(|name| name == required) {
            problems.push(format!(
                "the rocm_sdk probe lists no {required} distribution: {packages:?}"
            ));
        }
    }
    if !packages.iter().any(|name| {
        name.to_ascii_lowercase()
            .starts_with(LIBRARIES_WHEEL_PREFIX)
    }) {
        problems.push(format!(
            "the rocm_sdk probe lists no {LIBRARIES_WHEEL_PREFIX}* wheel: {packages:?}"
        ));
    }
    let libraries = names_in("resolved_libraries", "shortname");
    for required in SDK_LIBRARIES {
        if !libraries.iter().any(|name| name == required) {
            problems.push(format!(
                "the rocm_sdk probe resolved no {required}: {libraries:?}"
            ));
        }
    }
    problems
}

/// What is wrong with the output of [`library_discovery_code`], one line each.
///
/// A library has to resolve to at least one path, and every path has to be a
/// file that exists.
#[must_use]
pub fn library_discovery_problems(output: &str, names: &[&str]) -> Vec<String> {
    let Ok(libraries) = serde_json::from_str::<Value>(output.trim()) else {
        return vec![format!("the library discovery printed no JSON: {output:?}")];
    };
    let mut problems = Vec::new();
    for name in names {
        let paths = libraries
            .get(*name)
            .and_then(Value::as_array)
            .filter(|paths| !paths.is_empty());
        let Some(paths) = paths else {
            problems.push(format!(
                "rocm_sdk.find_libraries resolved no {name}: {libraries}"
            ));
            continue;
        };
        for path in paths.iter().filter_map(Value::as_str) {
            if !Path::new(path).is_file() {
                problems.push(format!(
                    "rocm_sdk.find_libraries returned a missing path for {name}: {path}"
                ));
            }
        }
    }
    problems
}

/// What is wrong with the output of [`distribution_probe_code`], one line each:
/// every distribution in `names` has to report a non-empty version.
#[must_use]
pub fn distribution_problems(output: &str, names: &[&str]) -> Vec<String> {
    let Ok(versions) = serde_json::from_str::<Value>(output.trim()) else {
        return vec![format!(
            "the distribution probe printed no JSON: {output:?}"
        )];
    };
    names
        .iter()
        .filter(|name| string_at(&versions, name).is_none_or(str::is_empty))
        .map(|name| format!("the runtime reports no installed version of {name}: {versions}"))
        .collect()
}

/// Run the runtime's interpreter `python` with `args` and return its stdout, or
/// why there is none.
///
/// It has the deadline a `rocm` probe has ([`capability::probe_timeout_from_env`]
/// over [`capability::PROBE_TIMEOUT_ENV`]), so a hung interpreter fails the step
/// with a named reason instead of holding up the GPU lane, which runs one
/// scenario at a time.
pub fn interpreter_output(python: &str, args: &[&str]) -> Result<String, ProbeError> {
    let timeout = capability::probe_timeout_from_env(
        std::env::var_os(capability::PROBE_TIMEOUT_ENV).as_deref(),
    );
    interpreter_output_within(python, args, timeout, capability::PROBE_DRAIN_GRACE)
}

/// [`interpreter_output`] with the deadline and drain grace passed in, so a
/// test can name them without setting an environment variable.
pub fn interpreter_output_within(
    python: &str,
    args: &[&str],
    timeout: Duration,
    grace: Duration,
) -> Result<String, ProbeError> {
    let mut command = Command::new(python);
    command.args(args);
    let label = std::iter::once(python)
        .chain(args.iter().copied())
        .collect::<Vec<_>>()
        .join(" ");
    capability::probe_command(&label, command, timeout, grace)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use serde_json::{Value, json};

    use super::*;

    /// A runtime tree on disk and the manifest an install of it would write.
    struct Runtime {
        dir: tempfile::TempDir,
        python: PathBuf,
        root: PathBuf,
        bin: PathBuf,
        libraries: Vec<PathBuf>,
        manifest: Value,
    }

    fn runtime() -> Runtime {
        let dir = tempfile::tempdir().expect("scratch directory");
        let root = dir.path().join("sdk");
        let bin = root.join("bin");
        fs::create_dir_all(&bin).expect("create the SDK folders");
        let python = dir.path().join("python");
        fs::write(&python, "python").expect("write the interpreter");
        let libraries: Vec<PathBuf> = SDK_LIBRARIES
            .iter()
            .map(|name| {
                let path = bin.join(format!("lib{name}.so"));
                fs::write(&path, "library").expect("write a library");
                path
            })
            .collect();
        let manifest = json!({
            "format": "wheel",
            "python_executable": python,
            "rocm_sdk": {
                "import_ok": true,
                "root_path": root,
                "bin_path": bin,
                "packages": [
                    {"name": "rocm", "version": "7.14.1"},
                    {"name": "rocm-sdk-core", "version": "7.14.1"},
                    {"name": "rocm-sdk-libraries-gfx1200", "version": "7.14.1"},
                ],
                "resolved_libraries": [
                    {"shortname": "amdhip64", "paths": [libraries[0]]},
                    {"shortname": "hipblas", "paths": [libraries[1]]},
                ],
            },
        });
        Runtime {
            dir,
            python,
            root,
            bin,
            libraries,
            manifest,
        }
    }

    /// What `manifest_problems` says after `edit`, with the fixture's folders
    /// still on disk, so a problem reported is the edit's and no other.
    fn problems_after(edit: impl FnOnce(&mut Value)) -> Vec<String> {
        let mut runtime = runtime();
        edit(&mut runtime.manifest);
        manifest_problems(&runtime.manifest)
    }

    /// The one problem an edit has to cause.
    fn the_one_problem_after(edit: impl FnOnce(&mut Value)) -> String {
        let mut problems = problems_after(edit);
        assert_eq!(problems.len(), 1, "{problems:?}");
        problems.remove(0)
    }

    fn mentions(problems: &[String], needle: &str) -> bool {
        problems.iter().any(|problem| problem.contains(needle))
    }

    #[test]
    fn a_healthy_manifest_has_no_problems() {
        let runtime = runtime();
        assert_eq!(manifest_problems(&runtime.manifest), Vec::<String>::new());
        // The fixture is the thing every other case edits, so its paths are real.
        assert!(runtime.python.is_file() && runtime.root.is_dir() && runtime.bin.is_dir());
    }

    #[test]
    fn each_thing_a_manifest_has_to_record_is_checked() {
        let problem = the_one_problem_after(|m| m["format"] = json!("tarball"));
        assert!(problem.contains("format"), "{problem}");
        let problem = the_one_problem_after(|m| m["python_executable"] = json!("/nowhere/python"));
        assert!(problem.contains("interpreter"), "{problem}");
        let problem = the_one_problem_after(|m| {
            m.as_object_mut()
                .expect("object")
                .remove("python_executable");
        });
        assert!(problem.contains("python_executable"), "{problem}");
        let problem = the_one_problem_after(|m| m["rocm_sdk"]["import_ok"] = json!(false));
        assert!(problem.contains("import"), "{problem}");
        let problem = the_one_problem_after(|m| m["rocm_sdk"]["root_path"] = json!("/nowhere/sdk"));
        assert!(problem.contains("root_path"), "{problem}");
        let problem = the_one_problem_after(|m| m["rocm_sdk"]["bin_path"] = json!("/nowhere/bin"));
        assert!(problem.contains("bin_path"), "{problem}");
        // Without a probe there is nothing further to judge, so it is the only
        // thing said about the SDK.
        let problems = problems_after(|m| {
            m.as_object_mut().expect("object").remove("rocm_sdk");
        });
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("no rocm_sdk probe"), "{problems:?}");
    }

    #[test]
    fn the_sdk_distributions_and_the_libraries_wheel_are_each_required() {
        for missing in SDK_DISTRIBUTIONS {
            let problem = the_one_problem_after(|m| {
                let packages = m["rocm_sdk"]["packages"].as_array_mut().expect("packages");
                packages.retain(|package| package["name"] != missing);
            });
            assert!(
                problem.contains(&format!("no {missing} distribution")),
                "{problem}"
            );
        }
        let problem = the_one_problem_after(|m| {
            let packages = m["rocm_sdk"]["packages"].as_array_mut().expect("packages");
            packages.retain(|package| package["name"] != "rocm-sdk-libraries-gfx1200");
        });
        assert!(problem.contains("rocm-sdk-libraries"), "{problem}");
        // An empty package list is every one of them missing at once.
        let problems = problems_after(|m| m["rocm_sdk"]["packages"] = json!([]));
        assert_eq!(problems.len(), SDK_DISTRIBUTIONS.len() + 1, "{problems:?}");
        assert!(mentions(&problems, "rocm-sdk-libraries"), "{problems:?}");
    }

    #[test]
    fn each_resolved_library_is_required() {
        for missing in SDK_LIBRARIES {
            let problem = the_one_problem_after(|m| {
                let libraries = m["rocm_sdk"]["resolved_libraries"]
                    .as_array_mut()
                    .expect("libraries");
                libraries.retain(|library| library["shortname"] != missing);
            });
            assert!(
                problem.contains(&format!("resolved no {missing}")),
                "{problem}"
            );
        }
    }

    /// What `find_libraries` printing `entries` looks like: one JSON list of paths
    /// per library. Built by serialising, because a path can hold the backslashes
    /// and quotes that a JSON text written by hand would leave unescaped.
    fn discovery_output(entries: &[(&str, &[&str])]) -> String {
        let libraries: serde_json::Map<String, Value> = entries
            .iter()
            .map(|(name, paths)| ((*name).to_owned(), json!(paths)))
            .collect();
        Value::Object(libraries).to_string()
    }

    fn utf8(path: &Path) -> &str {
        path.to_str().expect("a UTF-8 path")
    }

    #[test]
    fn a_library_has_to_resolve_to_a_file_that_exists() {
        let runtime = runtime();
        let (hip, blas) = (utf8(&runtime.libraries[0]), utf8(&runtime.libraries[1]));
        let both = discovery_output(&[("amdhip64", &[hip]), ("hipblas", &[blas])]);
        assert_eq!(
            library_discovery_problems(&both, &SDK_LIBRARIES),
            Vec::<String>::new()
        );

        let only_one = discovery_output(&[("amdhip64", &[hip])]);
        let problems = library_discovery_problems(&only_one, &SDK_LIBRARIES);
        assert!(mentions(&problems, "resolved no hipblas"), "{problems:?}");

        let empty = r#"{"amdhip64": [], "hipblas": []}"#;
        assert_eq!(library_discovery_problems(empty, &SDK_LIBRARIES).len(), 2);

        let missing_file = discovery_output(&[
            ("amdhip64", &["/nowhere/libamdhip64.so"]),
            ("hipblas", &[blas]),
        ]);
        let problems = library_discovery_problems(&missing_file, &SDK_LIBRARIES);
        assert!(
            mentions(&problems, "missing path for amdhip64"),
            "{problems:?}"
        );

        let problems = library_discovery_problems("Traceback", &SDK_LIBRARIES);
        assert!(mentions(&problems, "no JSON"), "{problems:?}");
    }

    /// A Windows path, with the backslashes and the quotes a path may hold, the way
    /// `rocm_sdk.find_libraries` would print it there. Fed in as text so it is the
    /// same on every host.
    const WINDOWS_PATH: &str = r#"C:\Users\a "b"\libamdhip64.dll"#;

    #[test]
    fn a_path_with_backslashes_and_quotes_survives_the_fixture_and_the_judge() {
        let output =
            discovery_output(&[("amdhip64", &[WINDOWS_PATH]), ("hipblas", &[WINDOWS_PATH])]);
        let parsed: Value = serde_json::from_str(&output).expect("the fixture is JSON");
        assert_eq!(parsed["amdhip64"][0], WINDOWS_PATH);
        // The judge reads the path back whole: it is not a file here, and the
        // problem names it as it was printed.
        let problems = library_discovery_problems(&output, &SDK_LIBRARIES);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(mentions(&problems, WINDOWS_PATH), "{problems:?}");
    }

    /// A Python string literal for `text`: JSON's string syntax, which Python reads
    /// the same way for every character a path can hold.
    fn python_literal(text: &str) -> String {
        serde_json::to_string(text).expect("a string serialises")
    }

    #[test]
    fn a_python_literal_keeps_backslashes_quotes_and_control_characters() {
        let Some(python) = host_python() else { return };
        // The control character is what Rust's `{:?}` writes as `\u{1}`, which
        // Python does not read as that character.
        let text = format!("{WINDOWS_PATH}\u{1}");
        let stdout = host_probe(
            python,
            &format!("import sys; sys.stdout.write({})", python_literal(&text)),
            None,
        );
        assert_eq!(stdout, text);
    }

    #[test]
    fn an_install_has_to_leave_pytorch_and_the_sdk_in_the_runtime() {
        assert_eq!(
            runtime_distributions(),
            [
                "torch",
                "torchvision",
                "torchaudio",
                "rocm",
                "rocm-sdk-core"
            ]
        );
    }

    #[test]
    fn a_distribution_has_to_report_a_version() {
        let all = runtime_distributions();
        let good = serde_json::to_string(
            &all.iter()
                .map(|name| ((*name).to_owned(), json!("1.0")))
                .collect::<serde_json::Map<_, _>>(),
        )
        .expect("json");
        assert_eq!(distribution_problems(&good, &all), Vec::<String>::new());

        let blank = good.replace("\"torch\":\"1.0\"", "\"torch\":\"\"");
        let problems = distribution_problems(&blank, &all);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(mentions(&problems, "of torch"), "{problems:?}");

        let without = good.replace("\"rocm-sdk-core\":\"1.0\",", "");
        let problems = distribution_problems(&without, &all);
        assert!(mentions(&problems, "of rocm-sdk-core"), "{problems:?}");

        let problems = distribution_problems("not json", &all);
        assert!(mentions(&problems, "no JSON"), "{problems:?}");
    }

    /// An interpreter that can run the probes, if this host has one. The probes
    /// are written for the runtime's own Python, so these tests run them on
    /// whatever Python the host has and a stand-in `rocm_sdk` beside it; a host
    /// with none skips them, and the GPU lane that runs the scenario runs them
    /// for real.
    fn host_python() -> Option<&'static str> {
        ["python3", "python"].into_iter().find(|candidate| {
            let mut command = Command::new(candidate);
            command.arg("--version");
            capability::output_within(command, TEST_DEADLINE, capability::PROBE_DRAIN_GRACE)
                .is_ok_and(|finished| {
                    matches!(finished, capability::Finished::Exited { output, .. }
                        if output.status.success())
                })
        })
    }

    /// Longer than any of these snippets takes, short enough that a wedged host
    /// interpreter fails the test rather than the unit-test run.
    const TEST_DEADLINE: Duration = Duration::from_mins(1);

    /// `python -c code` under [`TEST_DEADLINE`], with `PYTHONPATH` set when a
    /// stand-in module folder is given; its stdout, or a failed test naming why
    /// there is none.
    fn host_probe(python: &str, code: &str, pythonpath: Option<&Path>) -> String {
        let mut command = Command::new(python);
        command.args(["-c", code]);
        if let Some(path) = pythonpath {
            command.env("PYTHONPATH", path);
        }
        capability::probe_command(
            python,
            command,
            TEST_DEADLINE,
            capability::PROBE_DRAIN_GRACE,
        )
        .unwrap_or_else(|error| panic!("{error}"))
    }

    /// `python -c code` through [`interpreter_output_within`], the call the
    /// scenario steps make, with the deadline and grace a test wants.
    fn run_interpreter(
        python: &str,
        code: &str,
        timeout: Duration,
        grace: Duration,
    ) -> Result<String, ProbeError> {
        interpreter_output_within(python, &["-c", code], timeout, grace)
    }

    #[test]
    fn an_interpreter_that_prints_is_read_whole() {
        let Some(python) = host_python() else { return };
        let stdout = run_interpreter(
            python,
            "print('ok')",
            TEST_DEADLINE,
            capability::PROBE_DRAIN_GRACE,
        )
        .expect("a printing interpreter is read");
        assert_eq!(stdout.trim(), "ok");
    }

    #[test]
    fn a_hung_interpreter_fails_at_the_deadline_instead_of_waiting() {
        let Some(python) = host_python() else { return };
        let started = std::time::Instant::now();
        let error = run_interpreter(
            python,
            "import time; time.sleep(60)",
            Duration::from_secs(1),
            Duration::from_secs(1),
        )
        .expect_err("a sleeping interpreter has no output");
        assert!(
            matches!(error, ProbeError::Timeout { after, .. } if after == Duration::from_secs(1)),
            "{error}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the step waited {:?} for a 1 s deadline",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_interpreter_whose_child_holds_its_stdout_is_not_read_as_finished() {
        let Some(python) = host_python() else { return };
        // The child inherits stdout and outlives the interpreter, which exits 0
        // having printed: the output cannot be known to be whole.
        let code = "import subprocess, sys; print('partial', flush=True); \
                    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'])";
        let error = run_interpreter(python, code, TEST_DEADLINE, Duration::from_millis(500))
            .expect_err("an open stdout is not a finished probe");
        assert!(
            matches!(error, ProbeError::OutputNotClosed { .. }),
            "{error}"
        );
    }

    #[test]
    fn an_interpreter_that_fails_reports_its_exit_and_stderr() {
        let Some(python) = host_python() else { return };
        let error = run_interpreter(
            python,
            "import sys; sys.stderr.write('no rocm_sdk here'); sys.exit(3)",
            TEST_DEADLINE,
            capability::PROBE_DRAIN_GRACE,
        )
        .expect_err("a failing interpreter has no output");
        assert!(
            matches!(&error, ProbeError::Exit { stderr_tail, .. }
                if stderr_tail.contains("no rocm_sdk here")),
            "{error}"
        );
    }

    #[test]
    fn an_interpreter_that_prints_nothing_is_an_error_not_an_empty_answer() {
        let Some(python) = host_python() else { return };
        let error = run_interpreter(python, "pass", TEST_DEADLINE, capability::PROBE_DRAIN_GRACE)
            .expect_err("no output is no answer");
        assert!(matches!(error, ProbeError::EmptyOutput { .. }), "{error}");
    }

    #[test]
    fn an_interpreter_that_is_not_there_fails_to_start() {
        let error = interpreter_output_within(
            "this-interpreter-does-not-exist",
            &["-c", "print(1)"],
            TEST_DEADLINE,
            capability::PROBE_DRAIN_GRACE,
        )
        .expect_err("nothing to run");
        assert!(matches!(error, ProbeError::Spawn { .. }), "{error}");
    }

    #[test]
    fn the_library_discovery_code_prints_what_the_judge_reads() {
        let Some(python) = host_python() else { return };
        let runtime = runtime();
        let site = runtime.dir.path().join("site");
        fs::create_dir_all(&site).expect("create the stand-in site folder");
        let libraries = runtime
            .libraries
            .iter()
            .map(|path| python_literal(utf8(path)))
            .collect::<Vec<_>>();
        fs::write(
            site.join("rocm_sdk.py"),
            format!(
                "def find_libraries(name):\n    return {{'amdhip64': [{}], 'hipblas': [{}]}}[name]\n",
                libraries[0], libraries[1]
            ),
        )
        .expect("write the stand-in rocm_sdk");
        let stdout = host_probe(python, &library_discovery_code(&SDK_LIBRARIES), Some(&site));
        assert_eq!(
            library_discovery_problems(&stdout, &SDK_LIBRARIES),
            Vec::<String>::new(),
            "{stdout}"
        );
    }

    #[test]
    fn the_distribution_probe_code_prints_what_the_judge_reads() {
        let Some(python) = host_python() else { return };
        let dir = tempfile::tempdir().expect("scratch directory");
        let names = ["fake-one", "fake-two"];
        for (index, name) in names.iter().enumerate() {
            let info = dir
                .path()
                .join(format!("{}-1.{index}.dist-info", name.replace('-', "_")));
            fs::create_dir_all(&info).expect("create a dist-info folder");
            fs::write(
                info.join("METADATA"),
                format!("Metadata-Version: 2.1\nName: {name}\nVersion: 1.{index}\n"),
            )
            .expect("write the metadata");
        }
        let stdout = host_probe(python, &distribution_probe_code(&names), Some(dir.path()));
        assert_eq!(
            distribution_problems(&stdout, &names),
            Vec::<String>::new(),
            "{stdout}"
        );
        assert_eq!(
            serde_json::from_str::<Value>(stdout.trim()).expect("json"),
            json!({"fake-one": "1.0", "fake-two": "1.1"})
        );
    }
}
