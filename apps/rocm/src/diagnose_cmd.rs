// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm diagnose` and `rocm fix`: the command handlers, and the report step behind
//! `rocm diagnose --report`.
//!
//! `diagnose` gets its `--model` verdict from `model_fit.rs`'s
//! `assess_model_on_this_host`. `fix` reports a failing exit code to `main()`
//! through `FixExitCode`, which stays in `main.rs` with the rest of the exit-code
//! plumbing.

use anyhow::{Result, bail};
use rocm_core::browser::Opener;
use rocm_core::{AppPaths, RocmCliConfig};
use serde::Serialize;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::FixExitCode;
use crate::cli_report::{JsonOrText, print_json, print_json_or_text, write_json};
use crate::diagnose_model;
use crate::model_fit::assess_model_on_this_host;

/// The active managed runtime's framework interpreter, when one is recorded.
///
/// Shared by [`diagnose`] and [`probe_this_host`] so both read the torch the
/// engines will load from one lookup. Best-effort: a path-discovery failure
/// (`paths` is `None`) costs only this lookup, never the diagnosis.
fn active_runtime_interpreter(paths: Option<&AppPaths>) -> Option<rocm_core::FrameworkInterpreter> {
    paths.and_then(|paths| {
        let config = RocmCliConfig::load(paths).unwrap_or_default();
        rocm_core::active_managed_framework_interpreter(paths, &config)
    })
}

/// The examination `rocm diagnose` reasons over for this machine when no
/// `--python` is given.
///
/// A function of its own so every caller that quotes `rocm diagnose`'s ranking
/// (the no-GPU refusals of `rocm install sdk`, `therock/no_gpu_cause.rs`) reads
/// the same probe and so cannot rank differently from the command it names:
/// without `--python` the framework probe runs under the active runtime's
/// interpreter, as in [`diagnose`] (`active_runtime_interpreter`).
///
/// Same reasoning as `examine --json`: the catalog reasons over the torch the
/// engines will load, which is the active runtime's.
pub(crate) fn probe_this_host() -> rocm_core::Examination {
    let runtime = active_runtime_interpreter(AppPaths::discover().ok().as_ref());
    rocm_core::Examination::probe_with_interpreter(
        rocm_core::FrameworkProbe::Auto,
        runtime.as_ref(),
    )
}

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
    // managed-runtime lookup and the activated-environment hint (which then
    // cannot tell a managed environment from a project's), never the diagnosis.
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
        let runtime = active_runtime_interpreter(paths.as_ref());
        let interpreter = project_environment_interpreter(python.as_deref())?;
        // An activated environment is only named, never read as a project
        // environment: the project-environment checks and the report's
        // `python_environment` come from `--python` alone. (With no managed
        // runtime, activation still puts its interpreter first on PATH, so the
        // PATH probe reads that torch, as it did before `--python` existed.)
        if interpreter.is_none() {
            let managed = managed_environments(
                paths
                    .as_ref()
                    .map(|paths| vec![paths.data_dir.clone(), paths.engine_envs_root()])
                    .unwrap_or_default(),
                runtime.as_ref().map(|runtime| runtime.python.as_path()),
                // `rocm engines shell` names its interpreter here, beside the
                // `VIRTUAL_ENV` it exports.
                std::env::var_os("ROCM_CLI_PYTHON"),
            );
            if let Some(hint) =
                activated_environment_hint(std::env::var_os("VIRTUAL_ENV"), &managed)
            {
                eprintln!("{hint}");
            }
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
        return show_prepared_report(&mut std::io::stdout(), &examination, &report, json, send);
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

/// The environments this CLI manages: everything under `roots`, and the
/// environments the active runtime's interpreter and `ROCM_CLI_PYTHON` sit in.
fn managed_environments(
    roots: Vec<PathBuf>,
    runtime_python: Option<&Path>,
    rocm_cli_python: Option<OsString>,
) -> ManagedEnvironments {
    ManagedEnvironments {
        roots,
        envs: [runtime_python, rocm_cli_python.as_deref().map(Path::new)]
            .into_iter()
            .flatten()
            .filter_map(rocm_core::runtime_python_env_root_for_executable)
            .collect(),
    }
}

impl ManagedEnvironments {
    fn contains(&self, env_root: &Path) -> bool {
        self.roots
            .iter()
            .chain(&self.envs)
            .any(|managed| rocm_core::runtime_path_is_same_or_inside(env_root, managed))
    }
}

/// The project Python environment `rocm diagnose --python` names, which the
/// diagnosis reads torch from instead of the managed runtime or `PATH`.
///
/// `--python` takes an interpreter, or a folder holding one, either in its
/// `bin`/`Scripts` folder (a venv) or directly (an embedded or conda Python on
/// Windows). One that names no runnable interpreter is refused, since the user
/// asked about it by name.
fn project_environment_interpreter(
    python: Option<&Path>,
) -> Result<Option<rocm_core::FrameworkInterpreter>> {
    let Some(python) = python else {
        return Ok(None);
    };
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
            rocm_core::ascii_for_display(&resolved.to_string_lossy()),
            Path::new(rocm_core::runtime_python_bin_dir_name())
                .join(rocm_core::runtime_python_executable_name())
                .display(),
            rocm_core::runtime_python_executable_name()
        );
    }
    Ok(Some(rocm_core::FrameworkInterpreter {
        python: resolved,
        library_paths: Vec::new(),
        origin: rocm_core::InterpreterOrigin::PythonFlag,
    }))
}

/// A note for stderr naming the `--python` command that diagnoses the
/// environment `VIRTUAL_ENV` names, when that is one of the user's own.
///
/// Only a hint: the diagnosis does not read an activated environment as a
/// project environment, though with no managed runtime its interpreter is the
/// `python` on PATH the diagnosis reads anyway. None for an environment this
/// CLI manages (the managed runtime's business) and for one with no
/// interpreter, which `--python` would refuse.
fn activated_environment_hint(
    virtual_env: Option<OsString>,
    managed: &ManagedEnvironments,
) -> Option<String> {
    let env_root = PathBuf::from(virtual_env.filter(|root| !root.is_empty())?);
    if managed.contains(&env_root)
        || !is_runnable_file(&rocm_core::runtime_python_executable_in_env(&env_root))
    {
        return None;
    }
    Some(format!(
        "Note: an environment is activated ({}). It is not read as a project \
         environment; to check its torch as one, run {}.",
        rocm_core::ascii_for_display(&env_root.to_string_lossy()),
        python_flag_command(&env_root, cfg!(windows))
    ))
}

/// The `rocm diagnose --python` command, in backticks, that reads `env_root`.
///
/// The path itself when it is printable ASCII and pastes back as itself.
/// Otherwise the command names the `VIRTUAL_ENV` variable the path came from,
/// as each shell spells it: a non-ASCII path would break the ASCII-only rule
/// for what `rocm diagnose` prints (ROCMAI-543, kept by `ascii_for_display`), and
/// an escaped one would not
/// paste back. On Windows that also covers `$`, a backtick, `%` and `"`, which
/// PowerShell or `cmd.exe` expand or end inside the double quotes
/// [`quote_path_to_paste`] adds; POSIX single quotes keep every character.
fn python_flag_command(env_root: &Path, windows: bool) -> String {
    let pastes_back =
        |c: char| c.is_ascii() && !c.is_ascii_control() && !(windows && "$`%\"".contains(c));
    let printable = env_root
        .to_str()
        .filter(|path| path.chars().all(pastes_back));
    match printable {
        Some(path) => format!(
            "`rocm diagnose --python {}`",
            quote_path_to_paste(path, windows)
        ),
        // `\.` ends the cmd.exe word in a character other than a backslash,
        // which `\"` would turn into a literal quote were the variable to end
        // in one; it names the same folder.
        None if windows => "`rocm diagnose --python $env:VIRTUAL_ENV` in PowerShell, or \
             `rocm diagnose --python \"%VIRTUAL_ENV%\\.\"` in cmd.exe"
            .to_owned(),
        None => "`rocm diagnose --python \"$VIRTUAL_ENV\"`".to_owned(),
    }
}

/// `path` as one word of a command line to paste.
///
/// POSIX quoting off Windows. On Windows a venv is activated from `cmd.exe`
/// (`activate.bat`) as often as from PowerShell (`Activate.ps1`), and `cmd.exe`
/// keeps single quotes as part of the word, so a path is left bare when every
/// character in it is inert to both, and is otherwise wrapped in double
/// quotes, which both read as one word. A Windows path cannot hold a `"`, but
/// it can end in a `\`, which would escape the closing quote when `cmd.exe`
/// hands the line to the program, so a trailing run of them is doubled.
/// PowerShell keeps backslashes in a double-quoted string as they are and so
/// passes the doubled run on, which Windows reads as the same folder.
///
/// The shared quoters in `rocm_core::quoting` do not fit the Windows case:
/// `powershell_quote` wraps in single quotes, which `cmd.exe` keeps as part of
/// the word, and the POSIX one is for `sh`. A line to paste has to read the same
/// in both Windows shells, so the Windows rule is its own.
fn quote_path_to_paste(path: &str, windows: bool) -> String {
    if !windows {
        return crate::shell_quote::shell_quote(path);
    }
    let inert = |c: char| c.is_ascii_alphanumeric() || "\\/:._-".contains(c);
    if !path.is_empty() && path.chars().all(inert) {
        path.to_owned()
    } else {
        let trailing = path.len() - path.trim_end_matches('\\').len();
        format!("\"{path}{}\"", "\\".repeat(trailing))
    }
}

/// Whether a file's name is one Windows starts as a program, as it has no
/// execute bit: an executable or a batch file, whatever the case.
#[cfg(any(not(unix), test))]
fn has_windows_program_extension(path: &Path) -> bool {
    path.extension().is_some_and(|extension| {
        ["exe", "com", "bat", "cmd"]
            .iter()
            .any(|program| extension.eq_ignore_ascii_case(program))
    })
}

/// A file this process could start: on Unix, one with an execute bit set; on
/// Windows, one named as a program.
///
/// Not the `PATH` lookup (`which` in `probe_exec.rs`, which tries each `PATHEXT`
/// extension on a bare name): `--python` names a file, or a folder whose
/// interpreter has a fixed name, so the question is whether that one file starts.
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
        metadata.is_file() && has_windows_program_extension(path)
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
    // on the OEM code page shows raw UTF-8 as mojibake (ROCMAI-543, `ascii_for_display`). The value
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
///
/// Writes to `out` so a test can read the bytes; the command passes stdout.
fn show_prepared_report(
    out: &mut impl std::io::Write,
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
                write_json(out, &prepared)?;
            } else {
                writeln!(out, "This is the whole of what a report would carry:")?;
                writeln!(out)?;
                write_json(out, &prepared)?;
                writeln!(out)?;
                // The content is printed above before this decides anything,
                // so a report is always read before its form is offered. That
                // ordering is the promise `--send` makes, and `--send`
                // requires `--report` so it cannot be skipped.
                let delivery = rocm_core::report_delivery::deliver(&prepared, send, &|key| {
                    std::env::var(key).ok()
                });
                writeln!(
                    out,
                    "{}",
                    perform_delivery(&delivery, &rocm_core::browser::SystemOpener)
                )?;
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
                write_json(out, &rocm_core::refusal_envelope(refusal, explanation))?;
            } else {
                writeln!(out, "{explanation}")?;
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
            print_json(&rocm_core::catalog_manifest())?;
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

    fn released_gpu_examination() -> rocm_core::Examination {
        rocm_core::Examination {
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
        }
    }

    /// What `rocm diagnose --report` writes to stdout.
    fn shown_report(examination: &rocm_core::Examination, json: bool) -> String {
        let report = rocm_core::run_diagnose_with_engine(examination, "", None);
        let mut out = Vec::new();
        show_prepared_report(&mut out, examination, &report, json, false)
            .expect("writing to a Vec succeeds");
        String::from_utf8(out).expect("the report is UTF-8")
    }

    /// `rocm diagnose --report --json` prints the prepared report as pretty
    /// JSON in the report's field order, ends it with one newline, and prints
    /// nothing else. The expected bytes are what the command printed before it
    /// went through the shared printer: `println!` of `to_string_pretty`.
    #[test]
    fn report_json_is_the_prepared_report_pretty_printed_and_nothing_else() {
        let examination = released_gpu_examination();
        let report = rocm_core::run_diagnose_with_engine(&examination, "", None);
        let prepared = shared_report(&examination, &report).expect("a released GPU is reported");
        let expected = format!(
            "{}\n",
            serde_json::to_string_pretty(&prepared).expect("a report serializes")
        );

        let shown = shown_report(&examination, true);
        assert_eq!(shown, expected);
        assert!(
            shown.starts_with("{\n  \"") && shown.ends_with("\n}\n") && !shown.ends_with("\n\n"),
            "not an indented document ending in one newline:\n{shown}"
        );
    }

    /// The text form carries the same pretty document between its heading and
    /// the delivery notice, one blank line each side.
    #[test]
    fn report_text_wraps_the_pretty_report_between_its_heading_and_the_delivery() {
        let examination = released_gpu_examination();
        let report = rocm_core::run_diagnose_with_engine(&examination, "", None);
        let prepared = shared_report(&examination, &report).expect("a released GPU is reported");
        let delivery = rocm_core::report_delivery::deliver(&prepared, false, &|_| None);
        let expected = format!(
            "This is the whole of what a report would carry:\n\n{}\n\n{}\n",
            serde_json::to_string_pretty(&prepared).expect("a report serializes"),
            perform_delivery(&delivery, &RecordingOpener::working()),
        );

        assert_eq!(shown_report(&examination, false), expected);
    }

    /// A refusal is printed in the same layout: pretty JSON, one trailing
    /// newline, keys in alphabetical order (the envelope is a `serde_json::Value`,
    /// whose object keys sort, not the order `refusal_envelope` writes them in);
    /// the text form is the explanation alone on its line.
    #[test]
    fn a_refusal_prints_as_pretty_json_or_as_its_explanation() {
        // No AMD GPU read: the refusal that needs no hardware to reproduce.
        let examination = rocm_core::Examination {
            os_family: "linux".to_owned(),
            ..rocm_core::Examination::default()
        };
        let report = rocm_core::run_diagnose_with_engine(&examination, "", None);
        let refusal =
            shared_report(&examination, &report).expect_err("no GPU is read, so no report");
        assert_eq!(refusal, rocm_core::ReportRefusal::ArchitectureUnreadable);

        let json = shown_report(&examination, true);
        let lines: Vec<&str> = json.lines().collect();
        assert!(
            json.ends_with("}\n")
                && !json.ends_with("\n\n")
                && lines.len() == 6
                && lines[0] == "{"
                && lines[1].starts_with("  \"architecture_matrix\": \"")
                && lines[2].starts_with("  \"explanation\": \"")
                && lines[3] == "  \"refused\": \"architecture-unreadable\","
                && lines[4].starts_with("  \"schema\": ")
                && lines[5] == "}",
            "not the refusal envelope as pretty JSON:\n{json}"
        );
        let text = shown_report(&examination, false);
        assert!(
            text.starts_with("No AMD GPU architecture could be read here")
                && text.ends_with("No report was prepared.\n")
                && text.lines().count() == 1,
            "not the explanation alone on one line:\n{text}"
        );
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
            quantizations: None,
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
            let interpreter = project_environment_interpreter(Some(named))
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
        let interpreter = project_environment_interpreter(Some(root.path()))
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
        refused.push(root.join("pyvenv.cfg"));
        for named in refused {
            let error =
                project_environment_interpreter(Some(&named)).expect_err("no interpreter there");
            assert!(
                error
                    .to_string()
                    .starts_with("--python: no Python interpreter at"),
                "{error}"
            );
        }
        // The refusal is printed, so a path under an accented folder is
        // escaped in it (ROCMAI-543, `ascii_for_display`).
        let accented = root.join("jos\u{e9}");
        std::fs::create_dir_all(&accented).unwrap();
        let error = project_environment_interpreter(Some(&accented))
            .expect_err("no interpreter there")
            .to_string();
        assert!(error.is_ascii() && error.contains("jos\\u{e9}"), "{error}");
    }

    /// A relative path, a bare `python` included, is the file it names from
    /// this folder, never the `python` on PATH a spawn by that name would
    /// start.
    #[test]
    fn python_given_a_relative_path_is_made_absolute() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-python-bare");
        let python = root.join(rocm_core::runtime_python_executable_name());
        rocm_core::fake_executable::write_fake_executable(&python, "#!/bin/sh\n").unwrap();
        let cwd = std::env::current_dir().unwrap();
        let relative = pathdiff_from(&cwd, &python);
        let interpreter = project_environment_interpreter(Some(&relative))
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

    /// An activated environment is not read as a project environment: the
    /// hint names the command that asks about it -- which then reads it.
    #[test]
    fn an_activated_environment_is_named_not_read() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv");
        plant_env_interpreter(&root);
        let hint = activated_environment_hint(
            Some(root.as_os_str().to_owned()),
            &ManagedEnvironments::default(),
        )
        .expect("the user is told how to ask about the environment");
        // The temp folder's own path decides which form the command takes.
        assert!(
            hint.contains(&python_flag_command(root.path(), cfg!(windows))),
            "{hint}"
        );
        // The command the hint names reads that environment.
        let named = project_environment_interpreter(Some(root.path()))
            .unwrap()
            .expect("--python reads it");
        assert_eq!(named.origin, rocm_core::InterpreterOrigin::PythonFlag);
    }

    /// The hint is a line to paste: a path with a space in it stays one word.
    #[test]
    fn the_hint_quotes_an_environment_path_for_the_shell() {
        let parent = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-spaced");
        let root = parent.join("my project").join(".venv");
        plant_env_interpreter(&root);
        if !root
            .to_str()
            .is_some_and(|path| path.chars().all(|c| c.is_ascii_graphic() || c == ' '))
        {
            // A temp folder outside plain ASCII takes the variable form, which
            // `a_non_ascii_environment_path_is_named_through_its_variable` covers.
            return;
        }
        let hint = activated_environment_hint(
            Some(root.clone().into_os_string()),
            &ManagedEnvironments::default(),
        )
        .expect("a hint");
        let command = hint
            .split('`')
            .nth(1)
            .expect("the hint names a command in backticks");
        assert_eq!(
            shlex::split(command),
            Some(vec![
                "rocm".to_owned(),
                "diagnose".to_owned(),
                "--python".to_owned(),
                root.display().to_string(),
            ]),
            "{hint}"
        );
    }

    /// What `rocm diagnose` prints stays ASCII (ROCMAI-543, `ascii_for_display`), so a path that is
    /// not is escaped where the note shows it, and the command names the
    /// variable it came from rather than a path no shell would read back.
    #[test]
    fn a_non_ascii_environment_path_is_named_through_its_variable() {
        let parent = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-accented");
        let root = parent.join("jos\u{e9}").join(".venv");
        plant_env_interpreter(&root);
        let hint = activated_environment_hint(
            Some(root.clone().into_os_string()),
            &ManagedEnvironments::default(),
        )
        .expect("a hint");
        assert!(hint.is_ascii(), "{hint}");
        assert!(hint.contains("jos\\u{e9}"), "{hint}");
        let posix = python_flag_command(&root, false);
        assert_eq!(posix, "`rocm diagnose --python \"$VIRTUAL_ENV\"`");
        let windows = python_flag_command(&root, true);
        assert!(
            windows.contains("`rocm diagnose --python $env:VIRTUAL_ENV`")
                && windows.contains("`rocm diagnose --python \"%VIRTUAL_ENV%\\.\"`"),
            "{windows}"
        );
        // A variable that ends in a backslash expands to a word ending in `\.`,
        // not in `\"`, which cmd.exe's argument parser reads as a literal quote.
        assert!(windows.contains("\\.\""), "{windows}");
        assert!(
            hint.contains(&python_flag_command(&root, cfg!(windows))),
            "{hint}"
        );
        // An ASCII path is still named as itself.
        let plain = Path::new("/home/me/proj/.venv");
        assert_eq!(
            python_flag_command(plain, false),
            "`rocm diagnose --python /home/me/proj/.venv`"
        );
        // A line break is escaped where the note shows the path, and the
        // command names the variable. Unix only: Windows refuses a file name
        // holding one.
        #[cfg(unix)]
        {
            let broken = parent.join("a\nb").join(".venv");
            plant_env_interpreter(&broken);
            let hint = activated_environment_hint(
                Some(broken.into_os_string()),
                &ManagedEnvironments::default(),
            )
            .expect("a hint");
            assert!(!hint.contains('\n') && hint.contains("a\\nb"), "{hint}");
        }
        assert_eq!(
            python_flag_command(Path::new("/tmp/a\nb/.venv"), false),
            "`rocm diagnose --python \"$VIRTUAL_ENV\"`"
        );
    }

    /// Inside the double quotes a Windows path gets, PowerShell expands `$name`
    /// and backtick escapes and `cmd.exe` expands `%NAME%`, so such a path is
    /// named through the variable; POSIX single quotes keep it as it is.
    #[test]
    fn a_windows_path_a_shell_would_expand_is_named_through_its_variable() {
        for path in [
            "C:\\work\\$proj\\.venv",
            "C:\\work\\a`b\\.venv",
            "C:\\work\\%USERNAME%\\.venv",
        ] {
            let command = python_flag_command(Path::new(path), true);
            assert!(command.contains("$env:VIRTUAL_ENV"), "{path}: {command}");
            assert_eq!(
                python_flag_command(Path::new(path), false),
                format!(
                    "`rocm diagnose --python {}`",
                    crate::shell_quote::shell_quote(path)
                ),
                "{path}"
            );
        }
        assert_eq!(
            python_flag_command(Path::new("C:\\My Projects\\.venv"), true),
            "`rocm diagnose --python \"C:\\My Projects\\.venv\"`"
        );
    }

    /// On Windows the pasted path has to survive `cmd.exe`, which keeps single
    /// quotes as part of the word: bare when nothing in it needs quoting,
    /// double-quoted otherwise.
    #[test]
    fn a_windows_path_is_quoted_as_one_word_for_cmd_and_powershell() {
        assert_eq!(
            quote_path_to_paste("C:\\Users\\me\\proj\\.venv", true),
            "C:\\Users\\me\\proj\\.venv"
        );
        assert_eq!(
            quote_path_to_paste("C:\\Users\\me\\My Projects\\.venv", true),
            "\"C:\\Users\\me\\My Projects\\.venv\""
        );
        assert_eq!(
            quote_path_to_paste("C:\\apps\\a&b\\.venv", true),
            "\"C:\\apps\\a&b\\.venv\""
        );
        assert_eq!(
            quote_path_to_paste("/home/me/My Projects/.venv", false),
            "'/home/me/My Projects/.venv'"
        );
    }

    /// Windows has no execute bit, so `--python` takes a file for an
    /// interpreter by the name it is started under, not for being a file.
    #[test]
    fn only_a_file_named_as_a_program_is_a_windows_interpreter() {
        for program in ["python.exe", "PYTHON.EXE", "python.bat", "py.cmd", "a.com"] {
            assert!(
                has_windows_program_extension(Path::new(program)),
                "{program}"
            );
        }
        for other in ["pyvenv.cfg", "python", "python.txt", "python.exe.bak", ""] {
            assert!(!has_windows_program_extension(Path::new(other)), "{other}");
        }
    }

    /// `"C:\My Projects\"` would end in `\"`, which a Windows program reads as
    /// a literal quote, so the argument would run on past the closing quote.
    #[test]
    fn a_windows_path_ending_in_a_backslash_keeps_its_closing_quote() {
        assert_eq!(
            quote_path_to_paste("C:\\My Projects\\.venv\\", true),
            "\"C:\\My Projects\\.venv\\\\\""
        );
        assert_eq!(quote_path_to_paste("C:\\venv\\", true), "C:\\venv\\");
    }

    /// `rocm engines shell` and a ComfyUI launch export their own environment,
    /// under the CLI's data folder, as `VIRTUAL_ENV`: that is the managed
    /// runtime's torch, not a project of the user's, so there is nothing to
    /// hint.
    #[test]
    fn an_activated_environment_the_cli_manages_gets_no_hint() {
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
                activated_environment_hint(activated(), &environments).is_none(),
                "{why}"
            );
        }
        // The control: the same environment, managed by nothing, is named.
        let elsewhere = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-elsewhere");
        assert!(
            activated_environment_hint(
                activated(),
                &managed(vec![elsewhere.to_path_buf()], Vec::new())
            )
            .is_some()
        );
    }

    /// The list `diagnose` builds from the live paths and the active runtime:
    /// each way an environment can be the CLI's own suppresses the hint, and an
    /// environment that is none of them does not.
    #[test]
    fn the_managed_environments_come_from_the_roots_the_runtime_and_the_shell() {
        let data = crate::test_support::TestRoot::new("rocm-cli-diagnose-managed-list");
        let engine_envs = crate::test_support::TestRoot::new("rocm-cli-diagnose-managed-engines");
        // The roots stay bound: a dropped one is removed, and the environment
        // planted under it afterwards would be left behind.
        let adopted_root = crate::test_support::TestRoot::new("rocm-cli-diagnose-managed-adopted");
        let shell_root = crate::test_support::TestRoot::new("rocm-cli-diagnose-managed-shell");
        let project_root = crate::test_support::TestRoot::new("rocm-cli-diagnose-managed-project");
        let adopted = adopted_root.to_path_buf();
        let shell = shell_root.to_path_buf();
        let project = project_root.to_path_buf();
        let under_data = data.join("runtime").join("venv");
        let under_engines = engine_envs.join("vllm").join("venv");
        for env in [&under_data, &under_engines, &adopted, &shell, &project] {
            plant_env_interpreter(env);
        }
        let runtime_python = rocm_core::runtime_python_executable_in_env(&adopted);
        let shell_python = rocm_core::runtime_python_executable_in_env(&shell);
        let managed = managed_environments(
            vec![data.to_path_buf(), engine_envs.to_path_buf()],
            Some(&runtime_python),
            Some(shell_python.into_os_string()),
        );
        for (why, env) in [
            ("under the data folder", &under_data),
            ("under the engine environments' root", &under_engines),
            ("the active runtime's own", &adopted),
            ("the one `rocm engines shell` opened", &shell),
        ] {
            assert!(
                activated_environment_hint(Some(env.clone().into_os_string()), &managed).is_none(),
                "{why}"
            );
        }
        assert!(
            activated_environment_hint(Some(project.into_os_string()), &managed).is_some(),
            "a project environment is named"
        );
        // With no runtime and no shell variable, only the roots count.
        let bare = managed_environments(vec![data.to_path_buf()], None, None);
        assert!(activated_environment_hint(Some(adopted.into_os_string()), &bare).is_some());
    }

    /// An activated environment that is empty, unset, or whose interpreter is
    /// gone gets no hint: `--python` would refuse it.
    #[test]
    fn an_activated_environment_without_an_interpreter_gets_no_hint() {
        let root = crate::test_support::TestRoot::new("rocm-cli-diagnose-venv-gone");
        for virtual_env in [
            Some(root.as_os_str().to_owned()),
            Some(OsString::new()),
            None,
        ] {
            assert_eq!(
                activated_environment_hint(virtual_env.clone(), &ManagedEnvironments::default()),
                None,
                "{virtual_env:?}"
            );
        }
    }
}
