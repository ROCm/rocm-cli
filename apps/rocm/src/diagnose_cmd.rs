// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm diagnose` and `rocm fix`: the command handlers (`diagnose`, `fix`) and
//! the report step behind `rocm diagnose --report` — `show_prepared_report`
//! prints what a report would carry (built by `prepare_cli_report`, which names
//! this build's leading version) and offers it through `perform_delivery`,
//! which acts on a delivery decision with an injected `Opener`, and
//! `established_entry` picks the catalog entry a report names.
//!
//! Relocated from `main.rs` with no behavior change; see
//! `docs/architecture.md`. Since then `--model` has gained the GGUF estimate's
//! flags, and `--report` ignores a model question and says so on stderr.
//! `diagnose` and `fix` are `pub(crate)`: `dispatch()` calls them through the
//! re-import `use crate::diagnose_cmd::{diagnose, fix};`. The other functions
//! have no caller outside this module and stay private. `diagnose` gets its `--model` verdict from
//! `model_fit.rs`'s `assess_model_on_this_host`, and `fix` reports a failing
//! exit code to `main()` through `FixExitCode`, which stays in `main.rs` with
//! the rest of the exit-code plumbing and is reached as `crate::FixExitCode`.
//!
//! The report and delivery regression tests live in this module's own `mod
//! tests`. The `exit_code_for_*` tests and
//! `dispatch_carries_fixs_exit_code_through_to_exit_code_for`, whose subject is
//! that exit-code plumbing, stay in `main.rs`, as does
//! `the_dashboard_approval_and_the_cli_give_the_same_sender_notice`, which
//! compares two constants and calls nothing from this module.

use anyhow::{Result, bail};
use rocm_core::browser::Opener;
use rocm_core::{AppPaths, RocmCliConfig};
use serde::Serialize;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::FixExitCode;
use crate::cli_report::{JsonOrText, print_json_or_text};
use crate::diagnose_model;
use crate::model_fit::assess_model_on_this_host;

/// What `--symptom` and `--engine` asked for: the error text, exactly as the
/// user gave it, and the engine they said it came from. One value because
/// `--engine` cannot be given without `--symptom`.
pub(crate) struct SymptomQuery {
    pub(crate) text: String,
    pub(crate) engine: Option<rocm_core::SymptomEngine>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn diagnose(
    symptom: Option<SymptomQuery>,
    top: usize,
    json: bool,
    distro: Option<String>,
    python: Option<PathBuf>,
    model: Option<diagnose_model::ModelQuery>,
    report_requested: bool,
    send: bool,
) -> Result<()> {
    // The model verdict is about THIS machine, always. `--distro` retargets the
    // environment examination at another one, but the GPU memory and engine
    // selection behind a model verdict are read locally -- so answering for a
    // model here would describe the wrong host under a heading naming another.
    // Refuse rather than substitute, the same way `--distro` itself does when it
    // cannot reach a machine.
    //
    // Keyed on whether `--distro` was passed, not on anything the probe below
    // populates. An examination-derived signal (e.g. whether `examination.wsl`
    // ended up set, or `locally_probed`) would make this refusal depend on
    // probe internals instead of on the flag the user actually typed --
    // exactly the kind of coupling that lets a future change to the probe
    // silently let a `--distro` run fall through and answer for the local host
    // under a heading naming another machine.
    if model.is_some() && distro.is_some() {
        bail!(
            "--model answers for the machine running this command, and --distro points the \
             examination at a different one. Run `rocm diagnose --model <model>` inside the \
             distribution instead."
        );
    }
    // `rocm diagnose` is a query: it exits 0 whether it matched, found nothing,
    // or is out of scope. Callers read `has_match` / `out_of_scope` /
    // `route_when_no_match` from `--json` rather than branching on the exit code.
    //
    // `--distro` and `--python` are the exceptions that still error: the user
    // named a machine or an environment to inspect, and silently reporting on a
    // different one would be worse than failing. `--distro` with no value means
    // "the only one installed".
    //
    // Path discovery is best-effort, unlike `examine`'s: this command already
    // promises to answer on a degraded host, so a failure must cost only the
    // managed-runtime lookup, never the diagnosis.
    let paths = AppPaths::discover().ok();
    let mut project_interpreter = None;
    let examination = if let Some(name) = distro {
        let selected = (!name.is_empty()).then_some(name);
        rocm_core::probe_wsl_distro_from_host(selected.as_deref())
            .map_err(|reason| anyhow::anyhow!("{reason}"))?
    } else {
        // Like `examine --json`, the catalog reasons over the torch the
        // engines will load, which is the active runtime's -- unless the user
        // named a project environment, which then replaces it for the
        // framework probe only; the library search still emulates what the
        // engines load.
        let runtime = paths.as_ref().and_then(|paths| {
            let config = RocmCliConfig::load(paths).unwrap_or_default();
            rocm_core::active_managed_framework_interpreter(paths, &config)
        });
        let env_root_of = |python: &Path| rocm_core::runtime_python_env_root_for_executable(python);
        let managed = ManagedEnvironments {
            roots: paths
                .as_ref()
                .map(|paths| vec![paths.data_dir.clone(), paths.engine_envs_root()])
                .unwrap_or_default(),
            envs: [
                runtime
                    .as_ref()
                    .and_then(|runtime| env_root_of(&runtime.python)),
                // `rocm engines shell` names its interpreter here, beside the
                // `VIRTUAL_ENV` it exports.
                std::env::var_os("ROCM_CLI_PYTHON")
                    .and_then(|python| env_root_of(Path::new(&python))),
            ]
            .into_iter()
            .flatten()
            .collect(),
        };
        let (interpreter, note) = project_environment_interpreter(
            python.as_deref(),
            std::env::var_os("VIRTUAL_ENV"),
            runtime.is_some(),
            &managed,
        )?;
        if let Some(note) = note {
            eprintln!("{note}");
        }
        project_interpreter = interpreter;
        rocm_core::Examination::probe_with_interpreters(
            rocm_core::FrameworkProbe::Auto,
            runtime.as_ref(),
            project_interpreter.as_ref().or(runtime.as_ref()),
        )
    };
    let inspected_remotely = examination
        .wsl
        .as_ref()
        .is_some_and(|wsl| !wsl.locally_probed);
    let (symptom, engine) =
        symptom.map_or((String::new(), None), |query| (query.text, query.engine));
    let mut report = rocm_core::run_diagnose_with_engine(&examination, &symptom, engine);
    report.python_environment = project_interpreter.as_ref().and_then(|interpreter| {
        rocm_core::PythonEnvironment::from_examination(interpreter, &examination)
    });
    // A prepared report carries no model verdict, and a GGUF estimate may read
    // the model's header from the network -- which `--report` promises it never
    // does -- so under `--report` the model is not assessed at all.
    if report_requested && let Some(query) = &model {
        eprintln!("{}", diagnose_model::report_ignores_model_note(query));
    }
    if let Some(query) = model.as_ref().filter(|_| !report_requested) {
        report.model = Some(assess_model_on_this_host(
            &query.model_ref,
            &examination,
            &query.context,
        ));
    }
    if report_requested {
        return show_prepared_report(&examination, &report, json, send);
    }
    print_json_or_text(
        json,
        &DiagnoseOutput {
            report: &report,
            top,
            inspected_remotely,
        },
    )
}

/// Where the environments this CLI manages live, so an activated one of them is
/// not mistaken for a project of the user's.
#[derive(Default)]
struct ManagedEnvironments {
    /// Folders every managed environment sits under: the data folder and the
    /// engine environments' root, which `ROCM_CLI_ENGINE_ENVS_ROOT` can move.
    roots: Vec<PathBuf>,
    /// Managed environments that can sit elsewhere: the active runtime's own,
    /// which an adopted runtime keeps outside both, and the one a
    /// `rocm engines shell` was opened in.
    envs: Vec<PathBuf>,
}

impl ManagedEnvironments {
    fn contains(&self, env_root: &Path) -> bool {
        self.roots
            .iter()
            .chain(&self.envs)
            .any(|managed| rocm_core::runtime_path_is_same_or_inside(env_root, managed))
    }
}

/// The project Python environment `rocm diagnose` reads torch from instead of
/// the managed runtime or `PATH`, and a note for stderr when there is one.
///
/// `--python` takes an interpreter, or a folder holding one, either in its
/// `bin`/`Scripts` folder (a venv) or directly (an embedded or conda Python on
/// Windows). One that names no runnable interpreter is refused, since the user
/// asked about it by name.
///
/// An activated environment (`VIRTUAL_ENV`) is only ambient. One this CLI
/// manages is the managed runtime's business and is passed over silently. Any
/// other is read when no managed runtime is active: activating it put its
/// interpreter first on `PATH`, so that is the torch the diagnosis would read
/// anyway, now under its own name. With a runtime active, the diagnosis keeps
/// to the runtime's torch, which the engines load, and the note says how to
/// ask about the activated environment instead; one whose interpreter is
/// missing is passed over with a note too.
fn project_environment_interpreter(
    python: Option<&Path>,
    virtual_env: Option<OsString>,
    runtime_active: bool,
    managed: &ManagedEnvironments,
) -> Result<(Option<rocm_core::FrameworkInterpreter>, Option<String>)> {
    let interpreter = |python: PathBuf, origin| rocm_core::FrameworkInterpreter {
        python,
        library_paths: Vec::new(),
        origin,
    };
    if let Some(python) = python {
        // Absolute, so a bare `python` names the file in this folder rather
        // than whatever `python` the spawn finds on PATH.
        let python = std::path::absolute(python).unwrap_or_else(|_| python.to_path_buf());
        let resolved = if python.is_dir() {
            let in_bin = rocm_core::runtime_python_executable_in_env(&python);
            if is_runnable_file(&in_bin) {
                in_bin
            } else {
                python.join(rocm_core::runtime_python_executable_name())
            }
        } else {
            python
        };
        if !is_runnable_file(&resolved) {
            bail!(
                "--python: no Python interpreter at {}. Pass the interpreter itself, or an \
                 environment folder that holds {} or {}.",
                resolved.display(),
                Path::new(rocm_core::runtime_python_bin_dir_name())
                    .join(rocm_core::runtime_python_executable_name())
                    .display(),
                rocm_core::runtime_python_executable_name()
            );
        }
        return Ok((
            Some(interpreter(
                resolved,
                rocm_core::InterpreterOrigin::PythonFlag,
            )),
            None,
        ));
    }
    let Some(env_root) = virtual_env.filter(|root| !root.is_empty()) else {
        return Ok((None, None));
    };
    let env_root = PathBuf::from(env_root);
    if managed.contains(&env_root) {
        return Ok((None, None));
    }
    let python = rocm_core::runtime_python_executable_in_env(&env_root);
    if !is_runnable_file(&python) {
        return Ok((
            None,
            Some(format!(
                "Note: VIRTUAL_ENV names {}, which has no interpreter at {}; examining the \
                 usual one instead.",
                env_root.display(),
                python.display()
            )),
        ));
    }
    if runtime_active {
        return Ok((
            None,
            Some(format!(
                "Note: this diagnosis reads the managed runtime's torch, which the engines load, \
                 not the activated environment at {}. To diagnose that environment's torch, run \
                 `rocm diagnose --python {}`.",
                env_root.display(),
                env_root.display()
            )),
        ));
    }
    Ok((
        Some(interpreter(
            python,
            rocm_core::InterpreterOrigin::VirtualEnv,
        )),
        None,
    ))
}

/// A file this process could start: on Unix, one with an execute bit set.
fn is_runnable_file(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        metadata.is_file()
    }
}

/// What `rocm diagnose` prints: the report as JSON, or the report as text with
/// the parts that depend on how it was gathered (`--top`, a remote inspection).
struct DiagnoseOutput<'a> {
    report: &'a rocm_core::DiagnoseReport,
    top: usize,
    inspected_remotely: bool,
}

impl Serialize for DiagnoseOutput<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.report.serialize(serializer)
    }
}

impl JsonOrText for DiagnoseOutput<'_> {
    // ASCII on the wire: the report can carry the user's paste verbatim
    // (`provenance.symptom`) and host paths in evidence, and a Windows console
    // on the OEM code page shows raw UTF-8 as mojibake (ROCMAI-543). The value
    // is unchanged once the JSON is decoded.
    fn render_json(&self) -> serde_json::Result<String> {
        rocm_core::render_diagnose_json(self.report)
    }

    fn render_text(&self) -> String {
        let mut text = rocm_core::render_diagnose_text(self.report, self.top);
        if let Some(readiness) = &self.report.model {
            text.push('\n');
            text.push_str(&rocm_core::model_readiness::render_model_readiness_text(
                readiness,
            ));
        }
        // Inspecting a distribution from outside it collects no environment, so
        // the checks that read one never run. Without saying so, "no known
        // misconfiguration matched" reads as a clean bill of health for the
        // whole installation, when it only covers the WSL GPU stack.
        if self.inspected_remotely {
            text.push_str(
                "\nNote: inspected from outside the distribution, which sees only its \
                 WSL GPU stack.\nChecks that read the environment (HSA_OVERRIDE_GFX_VERSION, \
                 PATH, the framework/ROCm pairing)\ndid not run. For those, run `rocm diagnose` \
                 inside the distribution.\n",
            );
        }
        text
    }
}

/// The catalog entry a report should name, and whether a fix was offered for it.
///
/// Reads `has_match` rather than taking the head of `matched`. Several checkers
/// open with a nonzero score for a situation that is merely *potentially*
/// relevant, so `matched` is rarely empty even on a healthy machine — taking its
/// head regardless would publish a sub-threshold signal as though it were an
/// established cause, and the counts built on those reports would be wrong in a
/// way nothing downstream could detect.
fn established_entry(report: &rocm_core::DiagnoseReport) -> (Option<&str>, bool) {
    if !report.has_match {
        return (None, false);
    }
    report.matched.first().map_or((None, false), |top| {
        (Some(top.id.as_str()), top.fix.is_some())
    })
}

/// Act on a delivery decision, and say what happened.
///
/// Takes the decision rather than making it, and takes the opener rather than
/// being one. Both for the same reason: the decision is tested in `rocm-core`
/// against every environment, and this half has to be tested against an opener
/// that does not exist, on a machine with no browser. A function that decided
/// and opened could be verified on neither.
fn perform_delivery(
    delivery: &rocm_core::report_delivery::Delivery,
    opener: &dyn Opener,
) -> String {
    use rocm_core::report_delivery::{DESTINATION, Delivery, SENDER_NOTICE};
    let outcome = match delivery {
        // No mail client is started here on purpose, and the reason is worth
        // the line: this is the branch for a machine held over SSH, or a
        // server with no mail client at all, where starting one would open on
        // somebody else's desktop or fail silently. The address is named as
        // well as the link, because a machine in this state often cannot act
        // on a `mailto:` at all and the user has to send the mail by hand.
        Delivery::Show(url) => format!(
            "Nothing has been sent. To send this yourself, mail the report above to \
             {DESTINATION}, or open:\n  {url}"
        ),
        Delivery::Open(url) => match opener.open(url) {
            Ok(()) => format!(
                "Nothing has been sent yet. A prefilled mail to {DESTINATION} was opened, and \
                 it is sent only when you send it:\n  {url}"
            ),
            // A failed open is not a failed command. The user still has the
            // address and the link, which is the whole of what this offers.
            Err(error) => format!(
                "Nothing has been sent. A mail client could not be started ({error}). To send \
                 this yourself, mail the report above to {DESTINATION}, or open:\n  {url}"
            ),
        },
    };
    // Every branch offers a mail the user may send, so every branch says what
    // that mail reveals about them. First, straight under the report: after the
    // link, which wraps over many lines, it scrolls out of sight.
    format!("{SENDER_NOTICE}\n{outcome}")
}

/// The report this machine would contribute, naming this build's leading
/// version: the one `rocm version` starts with.
fn prepare_cli_report(
    examination: &rocm_core::Examination,
    entry: Option<&str>,
    fix_offered: bool,
) -> std::result::Result<rocm_core::Report, rocm_core::ReportRefusal> {
    rocm_core::prepare_report(
        examination,
        entry,
        fix_offered,
        &crate::cli_version_number(),
    )
}

/// The report this machine would contribute for `diagnose`, the one document
/// meant to be shared.
///
/// It takes from the diagnosis only the entry it established and whether a fix
/// was offered. Nothing the user typed reaches it: not the `--symptom` text, and
/// not the `provenance` that `--engine` adds to the diagnosis, which repeats
/// that text verbatim. A pasted log can carry paths, host names or tokens, and
/// this document is printed to be mailed. Pinned by
/// `a_shared_report_never_carries_the_pasted_symptom_or_its_provenance`.
fn shared_report(
    examination: &rocm_core::Examination,
    report: &rocm_core::DiagnoseReport,
) -> std::result::Result<rocm_core::Report, rocm_core::ReportRefusal> {
    let (entry, fix_offered) = established_entry(report);
    prepare_cli_report(examination, entry, fix_offered)
}

/// Print the report this machine would contribute, and send nothing.
fn show_prepared_report(
    examination: &rocm_core::Examination,
    report: &rocm_core::DiagnoseReport,
    json: bool,
    send: bool,
) -> Result<()> {
    // Exit 0 either way. A refusal is this command working, not failing: it
    // decided correctly and said why, and a nonzero code would send a caller
    // looking for a fault. Anything scripting this reads the outcome from
    // `--json` rather than from the exit code, exactly as `rocm diagnose` itself
    // already asks callers to do.
    match shared_report(examination, report) {
        Ok(prepared) => {
            if json {
                println!("{}", serde_json::to_string_pretty(&prepared)?);
            } else {
                println!("This is the whole of what a report would carry:");
                println!();
                println!("{}", serde_json::to_string_pretty(&prepared)?);
                println!();
                // The content is printed above before this decides anything,
                // so a report is always read before its form is offered. That
                // ordering is the promise `--send` makes, and `--send`
                // requires `--report` so it cannot be skipped.
                let delivery = rocm_core::report_delivery::deliver(&prepared, send, &|key| {
                    std::env::var(key).ok()
                });
                println!(
                    "{}",
                    perform_delivery(&delivery, &rocm_core::browser::SystemOpener)
                );
            }
            Ok(())
        }
        Err(refusal) => {
            let explanation = match refusal {
                rocm_core::ReportRefusal::UnreleasedHardware => {
                    // "Doctor" is what the epic calls this capability; the CLI
                    // has no such command, so a user reading this has nothing
                    // to run and nothing to look up.
                    "This machine holds hardware that is not on AMD's published ROCm \
                     compatibility matrix, so no report was prepared. A report describes only \
                     hardware the compatibility matrix lists as supported."
                }
                rocm_core::ReportRefusal::ArchitectureUnreadable => {
                    "No AMD GPU architecture could be read here, so nothing confirms this \
                     hardware is on the ROCm compatibility matrix. No report was prepared."
                }
                rocm_core::ReportRefusal::PlatformNotProbed => {
                    // Says what happened rather than dressing it as a finding
                    // about the machine. The earlier wording told a healthy WSL
                    // user their GPU could not be read, when nothing had looked.
                    "This CLI does not inspect the GPU on WSL yet, so it cannot confirm whether \
                     this hardware is on the ROCm compatibility matrix. No report was prepared. \
                     This is a gap in the tool, not a problem with the machine."
                }
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rocm_core::refusal_envelope(
                        refusal,
                        explanation
                    ))?
                );
            } else {
                println!("{explanation}");
            }
            Ok(())
        }
    }
}

pub(crate) fn fix(
    fix_id: Option<String>,
    yes: bool,
    dry_run: bool,
    device_index: Option<i64>,
    json: bool,
) -> Result<()> {
    let Some(fix_id) = fix_id else {
        if json {
            print!("{}", rocm_core::catalog_manifest_json()?);
        } else {
            print!("{}", rocm_core::list_fix_recipes());
        }
        return Ok(());
    };
    // Refused rather than ignored. "Apply this fix, as JSON" has no meaning, and
    // quietly dropping the flag would let a caller believe it had asked for
    // machine-readable output and got it.
    if json {
        anyhow::bail!(
            "`--json` describes the whole catalog, so it cannot be combined with a fix id. \
             Run `rocm fix --json` to read the catalog, or `rocm fix {fix_id}` to apply this fix."
        );
    }
    let opts = rocm_core::FixOptions {
        yes,
        dry_run,
        device_index,
    };
    let code = rocm_core::apply_fix(&fix_id, &opts);
    if code != 0 {
        return Err(FixExitCode(code).into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use rocm_core::report_delivery::Delivery;

    use super::*;

    /// `rocm diagnose --report` publishes the version `rocm version` leads
    /// with, not `rocm-core`'s frozen package version. The e2e side is
    /// `@id:diagnose-report-names-the-cli-version`.
    #[test]
    fn a_problem_report_names_the_version_rocm_version_leads_with() {
        let examination = rocm_core::Examination {
            os_family: "linux".to_owned(),
            distro_id: "ubuntu".to_owned(),
            distro_version: "22.04".to_owned(),
            has_amd_gpu: true,
            gpus: vec![rocm_core::examine::Gpu {
                name: "test".to_owned(),
                gfx_target: "gfx1100".to_owned(),
                pci_id: String::new(),
                is_apu: Some(false),
                is_amd: true,
            }],
            ..rocm_core::Examination::default()
        };
        let report = prepare_cli_report(&examination, None, false)
            .expect("a released GPU must produce a report");
        let number = crate::cli_version_number();
        assert_eq!(report.cli_version, number);
        assert!(
            crate::cli_version_string().starts_with(&format!("{number} (")),
            "{number:?} does not lead `rocm version`'s string"
        );
    }

    /// ROCMAI-955: `--engine` makes the diagnosis repeat the user's paste
    /// verbatim (`provenance`), and `--report` is built from that same
    /// diagnosis. A paste can carry paths, host names or tokens, and the report
    /// is the document printed for mailing, so neither the paste nor the
    /// provenance may reach it -- not the JSON, and not the mail link `--send`
    /// offers.
    #[test]
    fn a_shared_report_never_carries_the_pasted_symptom_or_its_provenance() {
        let marker = "SECRET-TOKEN-0f3c";
        let paste = format!(
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB\n\
             at /home/someone/{marker}/serve.py on build-host-7"
        );
        let examination = rocm_core::Examination {
            os_family: "linux".to_owned(),
            distro_id: "ubuntu".to_owned(),
            distro_version: "22.04".to_owned(),
            has_amd_gpu: true,
            gpus: vec![rocm_core::examine::Gpu {
                name: "test".to_owned(),
                gfx_target: "gfx1100".to_owned(),
                pci_id: String::new(),
                is_apu: Some(false),
                is_amd: true,
            }],
            ..rocm_core::Examination::default()
        };
        let diagnosis = rocm_core::run_diagnose_with_engine(
            &examination,
            &paste,
            Some(rocm_core::SymptomEngine::Vllm),
        );
        assert_eq!(
            diagnosis.provenance.as_ref().map(|p| p.symptom.as_str()),
            Some(paste.as_str()),
            "the premise: the diagnosis does carry the paste"
        );
        let shared =
            shared_report(&examination, &diagnosis).expect("a released GPU must produce a report");
        // Non-vacuity: the paste decided the entry, so it did flow into this
        // report -- as a catalog id, and as nothing else.
        assert_eq!(shared.entry, "fix-16-vllm-oom");

        let json = serde_json::to_string_pretty(&shared).expect("a report serializes");
        let Delivery::Show(link) = rocm_core::report_delivery::deliver(&shared, false, &|_| None)
        else {
            panic!("a report that is not being sent is only shown");
        };
        for (surface, text) in [("report", &json), ("mail link", &link)] {
            for leaked in [marker, "someone", "build-host-7", "provenance", "symptom"] {
                assert!(
                    !text.contains(leaked),
                    "the {surface} carries {leaked:?} from the user's paste:\n{text}"
                );
            }
        }
    }

    /// An opener that records rather than opens, and can be told to fail.
    ///
    /// The whole reason the opener is a trait: the real one spawns a browser
    /// against whatever desktop exists, so neither "it was opened" nor "it was
    /// deliberately not opened" can be observed in CI without this.
    struct RecordingOpener {
        opened: RefCell<Vec<String>>,
        fails: bool,
    }

    impl RecordingOpener {
        fn working() -> Self {
            Self {
                opened: RefCell::new(Vec::new()),
                fails: false,
            }
        }
        fn broken() -> Self {
            Self {
                opened: RefCell::new(Vec::new()),
                fails: true,
            }
        }
        fn opened(&self) -> Vec<String> {
            self.opened.borrow().clone()
        }
    }

    impl Opener for RecordingOpener {
        fn open(&self, url: &str) -> anyhow::Result<()> {
            self.opened.borrow_mut().push(url.to_owned());
            if self.fails {
                anyhow::bail!("no browser here");
            }
            Ok(())
        }
    }

    /// Nothing is opened unless the decision was to open.
    ///
    /// The assertion that matters is on the opener, not on the wording. A
    /// message saying no browser was started is satisfied by any string; an
    /// opener that recorded nothing is the actual claim.
    #[test]
    fn a_delivery_that_is_not_an_open_never_reaches_the_browser() {
        let delivery = Delivery::Show("mailto:nobody@example.invalid".to_owned());
        let opener = RecordingOpener::working();
        let said = perform_delivery(&delivery, &opener);

        assert!(
            opener.opened().is_empty(),
            "a mail client was started for {delivery:?}, which is the one thing this path must \
             not do on a machine the user is holding over SSH"
        );
        assert!(
            said.contains("Nothing has been sent"),
            "the user has to be told nothing left the machine: {said}"
        );
        // A machine in this state often cannot act on a `mailto:` at all, so
        // the address has to be readable on its own, not only inside the link.
        assert!(
            said.contains(rocm_core::report_delivery::DESTINATION),
            "a user who has to send the mail by hand needs the address: {said}"
        );
    }

    /// Opening is what an open decision does, and the user is told it is not
    /// filed yet.
    #[test]
    fn an_open_decision_reaches_the_browser_and_is_still_not_a_send() {
        let url = "https://example.invalid/new?body=x";
        let opener = RecordingOpener::working();
        let said = perform_delivery(&Delivery::Open(url.to_owned()), &opener);

        assert_eq!(
            opener.opened(),
            vec![url.to_owned()],
            "premise failed: an open decision must reach the opener, otherwise the cases above \
             are satisfied by never opening anything"
        );
        assert!(
            said.contains("only when you send it"),
            "opening a prefilled mail is not sending it, and the user has to know which one \
             happened: {said}"
        );
    }

    /// A browser that will not start still leaves the user the link.
    #[test]
    fn a_browser_that_fails_to_start_still_hands_the_user_the_link() {
        let url = "https://example.invalid/new?body=x";
        let said = perform_delivery(&Delivery::Open(url.to_owned()), &RecordingOpener::broken());

        assert!(
            said.contains(url),
            "the link is the whole of what this offers, so a failed browser must not lose it: \
             {said}"
        );
        assert!(said.contains("Nothing has been sent"));
    }

    /// Every way a mail is offered says it carries the sender's address.
    ///
    /// This pins that the notice is printed on every branch. Its second
    /// sentence, that the report names no user, host, or file path, is proven
    /// against a real machine by the scenarios `diagnose-30`
    /// (`@id:diagnose-report-carries-no-identifying-detail`) and `diagnose-32`
    /// (`@id:diagnose-send-on-a-headless-machine-prints-instead-of-opening`),
    /// which sweep the report for exactly those.
    #[test]
    fn every_offered_mail_says_it_carries_the_senders_address() {
        let url = "mailto:nobody@example.invalid";
        for (delivery, opener) in [
            (Delivery::Show(url.to_owned()), RecordingOpener::working()),
            (Delivery::Open(url.to_owned()), RecordingOpener::working()),
            (Delivery::Open(url.to_owned()), RecordingOpener::broken()),
        ] {
            let said = perform_delivery(&delivery, &opener);
            assert!(
                said.starts_with(rocm_core::report_delivery::SENDER_NOTICE),
                "the user was offered a mail without being told first that it carries their \
                 address: {said}"
            );
            // Before the link, which wraps over many lines and would push a
            // notice after it out of sight.
            assert!(said.find(url) > said.find(rocm_core::report_delivery::SENDER_NOTICE));
        }
    }

    /// A diagnosis report holding exactly one finding.
    ///
    /// `has_match` is passed independently of the score on purpose: the point
    /// under test is that the two are read together, so a fixture that derived
    /// one from the other could not express the case being guarded against.
    fn report_of(
        has_match: bool,
        id: &str,
        score: i32,
        fix: Option<rocm_core::Fix>,
    ) -> rocm_core::DiagnoseReport {
        rocm_core::DiagnoseReport {
            has_match,
            matched: vec![rocm_core::Diagnosis {
                symptom_matched: false,
                id: id.to_owned(),
                title: "under test".to_owned(),
                score,
                evidence: Vec::new(),
                fix,
            }],
            min_score_for_match: 50,
            high_confidence_threshold: 80,
            route_when_no_match: rocm_core::diagnose::Route {
                target: String::new(),
                url: String::new(),
            },
            out_of_scope: None,
            model: None,
            provenance: None,
            python_environment: None,
        }
    }

    /// The entry a report names is one the diagnosis established, not merely
    /// the strongest signal it saw.
    ///
    /// This is a wiring test, not a logic one. `established_entry` is correct in
    /// itself; what it could get wrong is being handed `matched.first()`
    /// unconditionally. Several checkers open with a nonzero score for a
    /// situation that is only potentially relevant, so a healthy machine
    /// produces a `matched` list full of sub-threshold entries — and a report
    /// naming one of those would look like an established cause to every
    /// counter downstream, with nothing able to tell the difference afterwards.
    #[test]
    fn a_report_names_an_established_cause_and_not_the_loudest_weak_signal() {
        let weak_only = report_of(false, "fix-10-container", 25, None);
        assert_eq!(
            established_entry(&weak_only),
            (None, false),
            "nothing cleared the bar, so the report has no entry to name"
        );

        // Non-vacuity: an established cause must come through, or the assertion
        // above is satisfied by never naming anything.
        let established = report_of(true, "fix-6-path", 90, Some(rocm_core::Fix::default()));
        assert_eq!(
            established_entry(&established),
            (Some("fix-6-path"), true),
            "an established cause with a fix is exactly what a report is for"
        );
    }

    fn host_report() -> rocm_core::DiagnoseReport {
        rocm_core::run_diagnose(&rocm_core::Examination::default(), "")
    }

    fn output(report: &rocm_core::DiagnoseReport, inspected_remotely: bool) -> DiagnoseOutput<'_> {
        DiagnoseOutput {
            report,
            top: 5,
            inspected_remotely,
        }
    }

    /// `--json` prints the report itself; the extra fields on the view are for
    /// the text form and must not leak into the document.
    #[test]
    fn diagnose_json_is_the_report_itself() {
        let report = host_report();
        assert_eq!(
            serde_json::to_string(&output(&report, true)).expect("the view serializes"),
            serde_json::to_string(&report).expect("the report serializes")
        );
    }

    /// What `--json` prints is the ASCII rendering, not serde's raw UTF-8.
    ///
    /// The report carries a non-ASCII `provenance.symptom` (an accented path, a
    /// box-drawing character, an emoji), so the two renderings differ: an
    /// all-ASCII report would render the same either way and could not tell
    /// whether `DiagnoseOutput` overrides `render_json` at all. A serialization
    /// error comes back through the same `Result` rather than a panic (see
    /// `a_failing_render_json_hook_is_an_error_and_writes_nothing`).
    #[test]
    fn diagnose_json_is_the_ascii_rendering_of_the_report() {
        use std::fmt::Write as _;
        let paste = "torch.OutOfMemoryError: HIP out of memory\n\u{2502} \
                     /home/jos\u{e9}/serve.py \u{1f525}";
        let examination = rocm_core::Examination {
            os_family: "linux".to_owned(),
            ..rocm_core::Examination::default()
        };
        let report = rocm_core::run_diagnose_with_engine(
            &examination,
            paste,
            Some(rocm_core::SymptomEngine::Vllm),
        );

        let printed = output(&report, false)
            .render_json()
            .expect("the report renders");
        assert!(
            printed.is_ascii(),
            "--json must be ASCII on the wire:\n{printed}"
        );

        // Exactly the plain rendering with each non-ASCII character escaped,
        // nothing more: the same document, only spelled in ASCII.
        let plain = serde_json::to_string_pretty(&report).expect("the report serializes");
        assert!(!plain.is_ascii(), "the fixture must carry non-ASCII text");
        let backslash = char::from(92_u8);
        let mut expected = String::new();
        for c in plain.chars() {
            if c.is_ascii() {
                expected.push(c);
            } else {
                for unit in c.encode_utf16(&mut [0_u16; 2]) {
                    let _ = write!(expected, "{backslash}u{unit:04x}");
                }
            }
        }
        assert_eq!(printed, expected);

        let parsed: serde_json::Value =
            serde_json::from_str(&printed).expect("the printed document is valid JSON");
        assert_eq!(parsed["provenance"]["symptom"].as_str(), Some(paste));
    }

    #[test]
    fn diagnose_text_is_the_report_text_when_nothing_is_appended() {
        let report = host_report();
        assert_eq!(
            output(&report, false).render_text(),
            rocm_core::render_diagnose_text(&report, 5)
        );
    }

    /// The model verdict follows the report after one blank line.
    #[test]
    fn diagnose_text_puts_a_blank_line_before_the_model_readiness() {
        let mut report = host_report();
        let readiness = rocm_core::model_readiness::ModelReadiness {
            model_ref: "example/model".to_owned(),
            canonical_model_id: None,
            verdict: rocm_core::model_readiness::ModelVerdict::Undetermined,
            evidence: vec!["no recipe was read".to_owned()],
            engine: None,
            engine_source: None,
            required_gpu_memory_gib: None,
            available_gpu_memory_gib: None,
            alternatives: Vec::new(),
            fix: None,
            route: None,
            undetermined_reason: None,
            warnings: Vec::new(),
            estimate: None,
        };
        let readiness_text = rocm_core::model_readiness::render_model_readiness_text(&readiness);
        report.model = Some(readiness);
        let report_text = rocm_core::render_diagnose_text(&report, 5);
        assert_eq!(
            output(&report, false).render_text(),
            format!("{report_text}\n{readiness_text}")
        );
    }

    /// An inspection from outside the distribution says so after the report,
    /// and the note ends its last line.
    #[test]
    fn diagnose_text_ends_the_remote_inspection_note_with_a_newline() {
        let report = host_report();
        let text = output(&report, true).render_text();
        let note = text
            .strip_prefix(&rocm_core::render_diagnose_text(&report, 5))
            .expect("the report text comes first");
        assert!(
            note.starts_with("\nNote: inspected from outside the distribution"),
            "unexpected note: {note:?}"
        );
        assert!(
            note.ends_with("run `rocm diagnose` inside the distribution.\n"),
            "unexpected note: {note:?}"
        );
    }

    /// [`project_environment_interpreter`]'s interpreter, without the note, on
    /// a host with no managed runtime active.
    fn resolve(
        python: Option<&Path>,
        virtual_env: Option<OsString>,
        managed: &ManagedEnvironments,
    ) -> Result<Option<rocm_core::FrameworkInterpreter>> {
        project_environment_interpreter(python, virtual_env, false, managed).map(|(found, _)| found)
    }

    /// The interpreter a project environment folder holds, created runnable.
    fn plant_env_interpreter(root: &Path) -> PathBuf {
        let python = rocm_core::runtime_python_executable_in_env(root);
        std::fs::create_dir_all(python.parent().expect("an env bin dir")).unwrap();
        rocm_core::fake_executable::write_fake_executable(&python, "#!/bin/sh\n").unwrap();
        python
    }

    #[test]
    fn python_names_the_interpreter_or_the_environment_folder_holding_it() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-python-flag");
        let python = plant_env_interpreter(&root);
        for named in [python.as_path(), root.path()] {
            let interpreter = resolve(Some(named), None, &ManagedEnvironments::default())
                .unwrap()
                .expect("--python names an environment");
            assert_eq!(interpreter.python, python, "{}", named.display());
            assert_eq!(interpreter.origin, rocm_core::InterpreterOrigin::PythonFlag);
            assert!(interpreter.library_paths.is_empty());
        }
    }

    /// An embedded Python (a ComfyUI portable install, a conda environment on
    /// Windows) keeps its interpreter directly in its folder.
    #[test]
    fn python_takes_a_folder_holding_the_interpreter_directly() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-python-embedded");
        let python = root.join(rocm_core::runtime_python_executable_name());
        rocm_core::fake_executable::write_fake_executable(&python, "#!/bin/sh\n").unwrap();
        let interpreter = resolve(Some(root.path()), None, &ManagedEnvironments::default())
            .unwrap()
            .expect("--python names an environment");
        assert_eq!(interpreter.python, python);
    }

    /// The user asked about that environment by name: answering about another
    /// one would put its torch under their environment's name.
    #[test]
    fn python_naming_no_interpreter_is_refused() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-python-missing");
        std::fs::write(root.join("pyvenv.cfg"), b"home = /usr/bin\n").unwrap();
        let mut refused = vec![root.join("bin").join("nope"), root.to_path_buf()];
        // A file that cannot be started, such as the venv's own config file.
        if cfg!(unix) {
            refused.push(root.join("pyvenv.cfg"));
        }
        for named in refused {
            let error = resolve(Some(&named), None, &ManagedEnvironments::default())
                .expect_err("no interpreter there");
            assert!(
                error
                    .to_string()
                    .starts_with("--python: no Python interpreter at"),
                "{error}"
            );
        }
    }

    /// A relative path, a bare `python` included, is the file it names from
    /// this folder, never the `python` on PATH a spawn by that name would
    /// start.
    #[test]
    fn python_given_a_relative_path_is_made_absolute() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-python-bare");
        let python = root.join("python");
        rocm_core::fake_executable::write_fake_executable(&python, "#!/bin/sh\n").unwrap();
        let cwd = std::env::current_dir().unwrap();
        let relative = pathdiff_from(&cwd, &python);
        let interpreter = resolve(Some(&relative), None, &ManagedEnvironments::default())
            .unwrap()
            .expect("--python names an environment");
        assert!(
            interpreter.python.is_absolute(),
            "{}",
            interpreter.python.display()
        );
        assert_eq!(
            std::fs::canonicalize(&interpreter.python).unwrap(),
            std::fs::canonicalize(&python).unwrap()
        );
    }

    /// `path` relative to `base`, with `..` steps: enough for a test path.
    fn pathdiff_from(base: &Path, path: &Path) -> PathBuf {
        let base: Vec<_> = base.components().collect();
        let path_parts: Vec<_> = path.components().collect();
        let common = base
            .iter()
            .zip(&path_parts)
            .take_while(|(a, b)| a == b)
            .count();
        let mut relative = PathBuf::new();
        for _ in common..base.len() {
            relative.push("..");
        }
        for part in &path_parts[common..] {
            relative.push(part);
        }
        relative
    }

    #[test]
    fn an_activated_environment_is_read_unless_python_names_another() {
        let activated = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv");
        let activated_python = plant_env_interpreter(&activated);
        let named = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-named");
        let named_python = plant_env_interpreter(&named);

        let from_env = resolve(
            None,
            Some(activated.as_os_str().to_owned()),
            &ManagedEnvironments::default(),
        )
        .unwrap()
        .expect("VIRTUAL_ENV names an environment");
        assert_eq!(from_env.python, activated_python);
        assert_eq!(from_env.origin, rocm_core::InterpreterOrigin::VirtualEnv);

        let flag_wins = resolve(
            Some(&named),
            Some(activated.as_os_str().to_owned()),
            &ManagedEnvironments::default(),
        )
        .unwrap()
        .expect("--python names an environment");
        assert_eq!(flag_wins.python, named_python);
        assert_eq!(flag_wins.origin, rocm_core::InterpreterOrigin::PythonFlag);
    }

    /// `rocm engines shell` and a ComfyUI launch export their own environment,
    /// under the CLI's data folder, as `VIRTUAL_ENV`: that is the managed
    /// runtime's torch, not a project of the user's.
    #[test]
    fn an_activated_environment_the_cli_manages_is_left_to_the_managed_runtime() {
        let data = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-managed");
        let env = data.join("venv");
        plant_env_interpreter(&env);
        let managed = |roots: Vec<PathBuf>, envs: Vec<PathBuf>| ManagedEnvironments { roots, envs };
        let activated = || Some(env.clone().into_os_string());
        for (why, environments) in [
            (
                "under the data folder",
                managed(vec![data.to_path_buf()], Vec::new()),
            ),
            (
                "the active runtime's or a `rocm engines shell`'s own",
                managed(Vec::new(), vec![env.clone()]),
            ),
        ] {
            assert!(
                resolve(None, activated(), &environments).unwrap().is_none(),
                "{why}"
            );
        }
        // The control: the same environment, managed by nothing, is read.
        let elsewhere = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-elsewhere");
        assert!(
            resolve(
                None,
                activated(),
                &managed(vec![elsewhere.to_path_buf()], Vec::new())
            )
            .unwrap()
            .is_some()
        );
    }

    /// An activated environment is ambient, so one that is empty, or whose
    /// interpreter is gone, leaves the usual interpreter to be read -- saying
    /// so for the one whose interpreter is gone.
    #[test]
    fn an_activated_environment_without_an_interpreter_is_passed_over() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-gone");
        let (interpreter, note) = project_environment_interpreter(
            None,
            Some(root.as_os_str().to_owned()),
            false,
            &ManagedEnvironments::default(),
        )
        .unwrap();
        assert!(interpreter.is_none());
        let note = note.expect("the user is told the environment was passed over");
        assert!(
            note.starts_with(&format!(
                "Note: VIRTUAL_ENV names {}, which has no interpreter",
                root.display()
            )) && note.ends_with("examining the usual one instead."),
            "{note}"
        );
        assert!(
            resolve(None, Some(OsString::new()), &ManagedEnvironments::default())
                .unwrap()
                .is_none()
        );
        assert!(
            resolve(None, None, &ManagedEnvironments::default())
                .unwrap()
                .is_none()
        );
    }

    /// With a managed runtime active, the diagnosis keeps to the torch the
    /// engines load, and the note names the command that asks about the
    /// activated environment instead -- which then reads it.
    #[test]
    fn an_activated_environment_beside_a_managed_runtime_is_named_not_read() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-beside-runtime");
        plant_env_interpreter(&root);
        let (interpreter, note) = project_environment_interpreter(
            None,
            Some(root.as_os_str().to_owned()),
            true,
            &ManagedEnvironments::default(),
        )
        .unwrap();
        assert!(interpreter.is_none());
        let note = note.expect("the user is told how to ask about the environment");
        let command = format!("rocm diagnose --python {}", root.display());
        assert!(note.contains(&format!("`{command}`")), "{note}");
        // The command the note names reads that environment.
        let named = resolve(Some(root.path()), None, &ManagedEnvironments::default())
            .unwrap()
            .expect("--python reads it");
        assert_eq!(named.origin, rocm_core::InterpreterOrigin::PythonFlag);
    }
}
