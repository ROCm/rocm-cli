// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The check that the `flash-attn` wheel a ROCm 10.x vLLM install put in the
//! environment loads and runs, and the log line that names that wheel.
//!
//! The staging index serves `flash-attn` without a ROCm local version, so a
//! rebuild of the same release from another toolchain replaces the wheel under the
//! same name and nothing the install resolves would change. The check does not pin
//! a hash or refuse a wheel; it makes a wheel that no longer loads fail the install
//! with the wheel's name in the message, and it records which wheel was installed
//! so a later swap shows in the log.
//!
//! It never runs on the CPU: with no visible GPU, or a torch that does not import, the result is a
//! note and the install stands, since the wheel was not exercised either way.

use anyhow::{Context, Result, bail};
use rocm_core::split_local_version;
use serde::Deserialize;
use std::path::Path;
use std::process::Command as ProcessCommand;
use std::time::Duration;

use crate::runtime::VllmRuntime;

/// Bound for the interpreter run: loading torch and the first HIP kernel launch on
/// a cold GPU can take a while, and a hang is a failure of the wheel, not a reason
/// to wait forever.
const SMOKE_TIMEOUT: Duration = Duration::from_mins(5);

/// Bound for reading the index page the wheel's hash is taken from.
const INDEX_PAGE_TIMEOUT: Duration = Duration::from_secs(20);

/// An index page is a few hundred lines; anything near this is not one.
const INDEX_PAGE_MAX_BYTES: u64 = 8 * 1024 * 1024;

/// The line the script prints its JSON report after, so Python's own warnings on
/// stdout cannot be mistaken for it.
const REPORT_MARKER: &str = "ROCM_CLI_FLASH_ATTN_SMOKE ";

/// Run inside the runtime's interpreter. It reports the installed distribution
/// first, so a broken torch or wheel still comes back named, then imports torch,
/// then `flash_attn_2_cuda`, then runs a small fp16 `flash_attn_func` forward on
/// the first visible GPU. It never falls back to the CPU: with no GPU it stops and
/// says so.
const SMOKE_SCRIPT: &str = r#"
import json, sys

report = {"stage": "not_installed"}

def finish():
    print("ROCM_CLI_FLASH_ATTN_SMOKE " + json.dumps(report))
    sys.exit(0)

def describe(error):
    return type(error).__name__ + ": " + str(error)

try:
    import importlib.metadata as metadata
    dist = metadata.distribution("flash-attn")
    wheel = (dist.read_text("WHEEL") or "").splitlines()
    report["version"] = dist.version
    report["tags"] = [l.split(":", 1)[1].strip() for l in wheel if l.startswith("Tag:")]
    report["build"] = next((l.split(":", 1)[1].strip() for l in wheel if l.startswith("Build:")), None)
except BaseException as error:
    report["detail"] = describe(error)
    finish()

report["stage"] = "torch_import_failed"
try:
    import torch
except BaseException as error:
    report["detail"] = describe(error)
    finish()

report["stage"] = "import_failed"
try:
    import flash_attn_2_cuda
except BaseException as error:
    report["detail"] = describe(error)
    finish()

if torch.cuda.device_count() == 0:
    report["stage"] = "no_gpu"
    finish()

report["stage"] = "forward_failed"
try:
    from flash_attn import flash_attn_func
    q = torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.float16)
    out = flash_attn_func(q, q, q, causal=True)
    torch.cuda.synchronize()
    if tuple(out.shape) != tuple(q.shape):
        raise RuntimeError("output shape " + str(tuple(out.shape)) + " for input " + str(tuple(q.shape)))
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError("output holds non-finite values")
except BaseException as error:
    report["detail"] = describe(error)
    finish()

report["stage"] = "ok"
finish()
"#;

/// Where the script got to; its `stage` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Stage {
    /// `flash-attn` has no distribution in the environment.
    NotInstalled,
    /// torch itself did not import, so the wheel was never reached.
    TorchImportFailed,
    ImportFailed,
    NoGpu,
    ForwardFailed,
    Ok,
}

#[derive(Debug, Deserialize)]
struct SmokeReport {
    stage: Stage,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    build: Option<String>,
    #[serde(default)]
    detail: Option<String>,
}

/// What the check needs from the install that put `flash-attn` there.
#[derive(Debug, Clone)]
pub(crate) struct FlashAttnInstall {
    /// The requirement the install used, e.g. `flash-attn===2.8.3`.
    pub(crate) pin: String,
    /// The index the wheel came from, which lists its hash.
    pub(crate) index_url: String,
    /// Whether this run installed it. A runtime this run left alone may hold no
    /// `flash-attn` at all (a vLLM from before the discovery route installed one),
    /// which is then not a failure.
    pub(crate) just_installed: bool,
}

/// The check for a runtime this run did not install into, if its SDK line is one the
/// discovery route serves: whatever `flash-attn` it holds is judged, as the run that
/// installed it was.
pub(crate) fn existing_flash_attn(runtime: &VllmRuntime) -> Option<FlashAttnInstall> {
    let build =
        crate::discover_builds::vllm_rocm_discover_build(runtime.rocm_sdk_version.as_deref()?)?;
    Some(FlashAttnInstall {
        pin: "flash-attn".to_owned(),
        index_url: build.vllm_index_url.to_owned(),
        just_installed: false,
    })
}

/// The `flash-attn` requirement among `pins`, if the install pinned one.
pub(crate) fn flash_attn_pin(pins: &[String]) -> Option<&str> {
    pins.iter()
        .map(String::as_str)
        .find(|pin| pin.strip_prefix("flash-attn=").is_some())
}

/// The wheel file name PEP 427 builds from a distribution's `WHEEL` metadata:
/// `flash_attn-2.8.3-cp314-cp314-linux_x86_64.whl`. Several `Tag:` lines (a wheel
/// carrying more than one tag) are compressed the way a wheel's own name does it.
///
/// The installed metadata does not keep the archive's file name, so this is the name
/// those fields spell, not a record of the file: a tag the archive spelled in a
/// compressed form differs here, and the hash lookup then finds no such link and
/// says so instead of naming a hash.
fn wheel_file_name(report: &SmokeReport) -> Option<String> {
    let version = report.version.as_deref()?;
    let mut parts: [Vec<&str>; 3] = Default::default();
    for tag in &report.tags {
        let fields: Vec<&str> = tag.split('-').collect();
        let [python, abi, platform] = fields[..] else {
            return None;
        };
        for (slot, field) in parts.iter_mut().zip([python, abi, platform]) {
            if !slot.contains(&field) {
                slot.push(field);
            }
        }
    }
    if parts.iter().any(Vec::is_empty) {
        return None;
    }
    let build = report
        .build
        .as_deref()
        .map(|build| format!("-{build}"))
        .unwrap_or_default();
    Some(format!(
        "flash_attn-{version}{build}-{}.whl",
        parts.map(|slot| slot.join(".")).join("-")
    ))
}

/// Whether a version's local part names a ROCm build (`2.8.3+rocm10.2.0`,
/// `2.8.3+g1234.d20261208.rocm102`), the way [`crate::install`] reads one.
fn carries_rocm_tag(version: &str) -> bool {
    split_local_version(version)
        .1
        .is_some_and(|local| local.split('.').any(|segment| segment.starts_with("rocm")))
}

/// The `sha256` an index page lists for `file_name`, from the `#sha256=<hex>`
/// fragment of its link. `None` when no link names the file or it carries none.
fn index_page_sha256(page: &str, file_name: &str) -> Option<String> {
    for rest in page.split("href=").skip(1) {
        let Some(quote) = rest.chars().next().filter(|c| matches!(c, '"' | '\'')) else {
            continue;
        };
        let Some(href) = rest[1..].split(quote).next() else {
            continue;
        };
        let (path, fragment) = href.split_once('#').unwrap_or((href, ""));
        let name = path.rsplit('/').next().unwrap_or(path).replace("%2B", "+");
        if name != file_name {
            continue;
        }
        return fragment
            .strip_prefix("sha256=")
            .filter(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_ascii_lowercase);
    }
    None
}

/// Reads `index_url`'s page for `flash-attn` and returns the hash it lists for
/// `file_name`, as it lists it now. That is the hash of the file `uv` fetched only
/// while the index has not replaced the file since: the log line says "as listed by
/// the index", and a rebuild under the same name between the two reads shows as a
/// hash that differs from the previous install's, which is what the line is for.
fn fetch_index_sha256(index_url: &str, file_name: &str) -> Result<Option<String>> {
    let url = format!("{}/flash-attn/", index_url.trim_end_matches('/'));
    let scratch = tempfile::tempdir().context("could not create a scratch directory")?;
    let page_path = scratch.path().join("index.html");
    let mut request = rocm_core::DownloadRequest::new(&url, &page_path, INDEX_PAGE_TIMEOUT);
    request.max_bytes = Some(INDEX_PAGE_MAX_BYTES);
    rocm_core::download_file_streaming(&request)
        .with_context(|| format!("could not read {url}"))?;
    let page = std::fs::read_to_string(&page_path)
        .with_context(|| format!("could not read the page fetched from {url}"))?;
    Ok(index_page_sha256(&page, file_name))
}

/// The line naming the installed wheel: its file, the hash the index lists for it,
/// and whether its version carries a ROCm tag. A wheel nothing says is ROCm-built
/// is named as such, so a swap to an untagged build is visible in the log; it is
/// never refused for that.
fn identity_line(
    pin: &str,
    report: &SmokeReport,
    file_name: Option<&str>,
    sha256: &Result<Option<String>>,
) -> String {
    let wheel = file_name.map_or_else(
        || format!("an unidentified wheel (installed as `{pin}`)"),
        |name| format!("`{name}` (installed as `{pin}`)"),
    );
    let hash = match sha256 {
        Ok(Some(hash)) => format!("sha256 {hash} as listed by the index"),
        Ok(None) => "sha256 not listed by the index for this file".to_owned(),
        Err(error) => format!("sha256 unavailable ({error:#})"),
    };
    let tag = match report.version.as_deref() {
        Some(version) if carries_rocm_tag(version) => {
            format!("it carries a ROCm tag (version `{version}`)")
        }
        Some(version) => format!("it carries no ROCm tag (version `{version}`)"),
        None => "its ROCm tag is unknown (no version found)".to_owned(),
    };
    format!("flash-attn wheel {wheel}: {hash}; {tag}")
}

/// The command that runs [`SMOKE_SCRIPT`] in `python` under the environment the
/// server is launched with.
fn smoke_command(python: &Path, runtime: &VllmRuntime) -> Result<ProcessCommand> {
    let mut command = ProcessCommand::new(python);
    // `-s` and `PYTHONSAFEPATH` as for the tensorizer probe: not `-I`, which would
    // drop the `PYTHONPATH` a ROCm 10.x discover build is launched with.
    command
        .args(["-s", "-c", SMOKE_SCRIPT])
        .env("PYTHONSAFEPATH", "1");
    crate::process::apply_therock_env(&mut command, runtime)
        .context("could not build the environment the server is launched with")?;
    command
        .env_remove("FORCE_COLOR")
        .env("NO_COLOR", "1")
        .env("PYTHON_COLORS", "0");
    Ok(command)
}

/// Runs `command` and reads the report [`SMOKE_SCRIPT`] prints.
fn run_smoke_command(command: ProcessCommand) -> Result<SmokeReport> {
    let output =
        rocm_core::process::run_with_timeout(command, SMOKE_TIMEOUT, "flash-attn smoke test")?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let Some(report) = stdout
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix(REPORT_MARKER))
    else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "the interpreter ended ({}) without a result: {}",
            output.status,
            stderr.lines().last().unwrap_or("no output").trim()
        );
    };
    serde_json::from_str(report).context("could not read the smoke test's result")
}

/// What the check decided, as the lines to show and whether the install stands.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// The wheel loaded and ran, or could not be run here without failing the
    /// install (no GPU, torch unimportable): the notes carry what was and was not
    /// shown.
    Pass(Vec<String>),
    Fail(String),
}

/// Judges `report`, naming the wheel in `identity` wherever it is not clean.
fn judge(report: &SmokeReport, identity: &str, just_installed: bool) -> Verdict {
    let detail = report.detail.as_deref().unwrap_or("no detail");
    match report.stage {
        Stage::Ok => Verdict::Pass(vec![
            identity.to_owned(),
            "flash-attn smoke test passed: flash_attn_2_cuda imports and a flash_attn_func \
             forward ran on a visible GPU"
                .to_owned(),
        ]),
        Stage::NoGpu => Verdict::Pass(vec![
            identity.to_owned(),
            "flash-attn smoke test imported flash_attn_2_cuda but could not run a forward: no \
             GPU is visible to this interpreter (check HIP_VISIBLE_DEVICES and the driver). \
             The wheel was not exercised on a GPU."
                .to_owned(),
        ]),
        Stage::TorchImportFailed => Verdict::Pass(vec![
            identity.to_owned(),
            format!(
                "flash-attn smoke test did not run: torch does not import in this environment \
                 ({detail}), so the wheel was never reached"
            ),
        ]),
        Stage::NotInstalled if !just_installed => Verdict::Pass(vec![format!(
            "flash-attn smoke test did not run: this runtime has no flash-attn installed ({detail})"
        )]),
        Stage::NotInstalled => Verdict::Fail(format!(
            "flash-attn smoke test failed: {identity}; the install reported success but \
             `flash-attn` is not installed in this environment ({detail})"
        )),
        Stage::ImportFailed => Verdict::Fail(format!(
            "flash-attn smoke test failed: {identity}; `import flash_attn_2_cuda` failed: \
             {detail}. This wheel does not load against the installed torch and ROCm; the \
             wheel the index serves for `flash-attn` may have been replaced by a build from \
             another toolchain."
        )),
        Stage::ForwardFailed => Verdict::Fail(format!(
            "flash-attn smoke test failed: {identity}; `flash_attn_2_cuda` imports but a small \
             flash_attn_func forward on the GPU failed: {detail}"
        )),
    }
}

/// [`smoke_test_flash_attn`] with the interpreter run and the hash lookup injected.
fn smoke_test_with(
    install: &FlashAttnInstall,
    run: impl FnOnce() -> Result<SmokeReport>,
    lookup: impl FnOnce(&str) -> Result<Option<String>>,
) -> Result<Vec<String>> {
    let report = match run() {
        Ok(report) => report,
        Err(error) => bail!(
            "flash-attn smoke test failed: the check could not be completed for the wheel \
             installed as `{}`: {error:#}",
            install.pin
        ),
    };
    let file_name = wheel_file_name(&report);
    let sha256 = match file_name.as_deref() {
        Some(name) => lookup(name),
        None => Ok(None),
    };
    let identity = identity_line(&install.pin, &report, file_name.as_deref(), &sha256);
    match judge(&report, &identity, install.just_installed) {
        Verdict::Pass(notes) => Ok(notes),
        Verdict::Fail(message) => bail!("vLLM was installed, but {message}"),
    }
}

/// Imports `flash_attn_2_cuda` and runs a small `flash_attn_func` forward in
/// `runtime`, and returns the notes to show, the first of which names the installed
/// wheel (file, sha256, ROCm tag).
///
/// Fails, naming the wheel, when the import or the forward breaks. Returns a note
/// instead of failing when there is no GPU to run the forward on, or torch itself
/// does not import: the install could not be judged either way, and a CPU run would
/// prove nothing about the wheel. The hash is the one the index lists, no hash is
/// pinned and no wheel is refused.
pub(crate) fn smoke_test_flash_attn(
    runtime: &VllmRuntime,
    install: &FlashAttnInstall,
) -> Result<Vec<String>> {
    let Some(python) = runtime.python_executable.as_deref() else {
        return Ok(vec![format!(
            "flash-attn smoke test did not run: the runtime has no Python interpreter \
             (flash-attn installed as `{}`)",
            install.pin
        )]);
    };
    smoke_test_with(
        install,
        || run_smoke_command(smoke_command(python, runtime)?),
        |file_name| fetch_index_sha256(&install.index_url, file_name),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX_PAGE: &str = r#"<!DOCTYPE html><html><body>
<a href="https://example.test/files/flash_attn-2.8.2-cp314-cp314-linux_x86_64.whl#sha256=1111111111111111111111111111111111111111111111111111111111111111">flash_attn-2.8.2-cp314-cp314-linux_x86_64.whl</a>
<a href="../files/flash_attn-2.8.3-cp314-cp314-linux_x86_64.whl#sha256=ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789">flash_attn-2.8.3-cp314-cp314-linux_x86_64.whl</a>
<a href="flash_attn-2.8.3%2Brocm10.2.0-cp314-cp314-linux_x86_64.whl">no hash here</a>
</body></html>"#;

    const UNTAGGED_FILE: &str = "flash_attn-2.8.3-cp314-cp314-linux_x86_64.whl";

    fn report(stage: Stage, version: Option<&str>, detail: Option<&str>) -> SmokeReport {
        SmokeReport {
            stage,
            version: version.map(str::to_owned),
            tags: vec!["cp314-cp314-linux_x86_64".to_owned()],
            build: None,
            detail: detail.map(str::to_owned),
        }
    }

    fn install() -> FlashAttnInstall {
        FlashAttnInstall {
            pin: "flash-attn===2.8.3".to_owned(),
            index_url: "https://example.test/vllm/".to_owned(),
            just_installed: true,
        }
    }

    #[test]
    fn a_runtime_this_run_left_alone_with_no_flash_attn_is_not_a_failure() {
        let untouched = FlashAttnInstall {
            just_installed: false,
            ..install()
        };
        let mut absent = report(Stage::NotInstalled, None, Some("PackageNotFoundError"));
        absent.tags.clear();
        let notes = smoke_test_with(&untouched, || Ok(absent), |_| Ok(None))
            .expect("an untouched runtime without flash-attn passes");
        assert!(notes[0].contains("no flash-attn installed"), "{notes:?}");
    }

    #[test]
    fn a_runtime_this_run_left_alone_is_still_judged_when_it_holds_a_broken_wheel() {
        let untouched = FlashAttnInstall {
            just_installed: false,
            ..install()
        };
        let broken = report(Stage::ImportFailed, Some("2.8.3"), Some("ImportError: x"));
        let error = smoke_test_with(&untouched, || Ok(broken), |_| Ok(None))
            .expect_err("a broken wheel fails a plain re-install too");
        assert!(format!("{error:#}").contains(UNTAGGED_FILE));
    }

    #[test]
    fn only_a_runtime_on_a_discovery_line_is_checked_when_this_run_did_not_install() {
        let on_line = VllmRuntime {
            rocm_sdk_version: Some("10.2.0".to_owned()),
            ..VllmRuntime::for_test()
        };
        let found = existing_flash_attn(&on_line).expect("10.2 is a discovery line");
        assert!(!found.just_installed);
        assert!(found.index_url.contains("whl-multi-arch-staging"));
        assert!(existing_flash_attn(&VllmRuntime::for_test()).is_none());
        let off_line = VllmRuntime {
            rocm_sdk_version: Some("7.1.0".to_owned()),
            ..VllmRuntime::for_test()
        };
        assert!(existing_flash_attn(&off_line).is_none());
    }

    fn run_with(report: SmokeReport) -> Result<Vec<String>> {
        smoke_test_with(&install(), || Ok(report), |_| Ok(Some("ab".repeat(32))))
    }

    #[test]
    fn the_wheel_file_name_is_built_from_the_wheel_metadata() {
        let plain = report(Stage::Ok, Some("2.8.3"), None);
        assert_eq!(wheel_file_name(&plain).as_deref(), Some(UNTAGGED_FILE));
        let mut tagged = report(Stage::Ok, Some("2.8.3+rocm10.2.0"), None);
        tagged.build = Some("1".to_owned());
        assert_eq!(
            wheel_file_name(&tagged).as_deref(),
            Some("flash_attn-2.8.3+rocm10.2.0-1-cp314-cp314-linux_x86_64.whl")
        );
        let mut many = plain;
        many.tags = vec![
            "cp314-cp314-manylinux_2_28_x86_64".to_owned(),
            "cp314-cp314-linux_x86_64".to_owned(),
        ];
        assert_eq!(
            wheel_file_name(&many).as_deref(),
            Some("flash_attn-2.8.3-cp314-cp314-manylinux_2_28_x86_64.linux_x86_64.whl")
        );
    }

    #[test]
    fn a_wheel_without_readable_metadata_has_no_file_name() {
        let mut none = report(Stage::NotInstalled, None, None);
        none.tags.clear();
        assert_eq!(wheel_file_name(&none), None);
        let mut odd = report(Stage::Ok, Some("2.8.3"), None);
        odd.tags = vec!["cp314-linux_x86_64".to_owned()];
        assert_eq!(wheel_file_name(&odd), None);
    }

    #[test]
    fn a_rocm_tag_is_read_from_the_local_version_only() {
        assert!(carries_rocm_tag("2.8.3+rocm10.2.0"));
        assert!(carries_rocm_tag("2.8.3+g5df63a720.d20261110.rocm102"));
        assert!(!carries_rocm_tag("2.8.3"));
        assert!(!carries_rocm_tag("2.8.3+cpu"));
        // `rocm` in the release part is not a local version.
        assert!(!carries_rocm_tag("2.8.3.post1"));
    }

    #[test]
    fn the_index_hash_is_the_one_listed_for_that_exact_file() {
        assert_eq!(
            index_page_sha256(INDEX_PAGE, UNTAGGED_FILE).as_deref(),
            Some("abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789")
        );
        // A link with no fragment names the file and no hash.
        assert_eq!(
            index_page_sha256(
                INDEX_PAGE,
                "flash_attn-2.8.3+rocm10.2.0-cp314-cp314-linux_x86_64.whl"
            ),
            None
        );
        assert_eq!(
            index_page_sha256(INDEX_PAGE, "flash_attn-9.9.9-cp314-cp314-linux_x86_64.whl"),
            None
        );
    }

    #[test]
    fn the_identity_line_names_the_file_the_hash_and_the_rocm_tag() {
        let notes = run_with(report(Stage::Ok, Some("2.8.3"), None)).expect("passes");
        let line = &notes[0];
        assert!(line.contains(UNTAGGED_FILE), "{line}");
        assert!(line.contains(&"ab".repeat(32)), "{line}");
        assert!(line.contains("carries no ROCm tag"), "{line}");
        let tagged = run_with(report(Stage::Ok, Some("2.8.3+rocm10.2.0"), None)).expect("passes");
        assert!(tagged[0].contains("carries a ROCm tag"), "{}", tagged[0]);
    }

    #[test]
    fn an_unreachable_index_leaves_the_hash_unavailable_and_the_install_standing() {
        let notes = smoke_test_with(
            &install(),
            || Ok(report(Stage::Ok, Some("2.8.3"), None)),
            |_| bail!("connection refused"),
        )
        .expect("a hash lookup that fails does not fail the install");
        assert!(
            notes[0].contains("sha256 unavailable (connection refused)"),
            "{}",
            notes[0]
        );
        assert!(notes[0].contains(UNTAGGED_FILE), "{}", notes[0]);
    }

    #[test]
    fn a_wheel_that_does_not_import_fails_the_install_naming_the_wheel() {
        let error = run_with(report(
            Stage::ImportFailed,
            Some("2.8.3"),
            Some("ImportError: undefined symbol: _ZN3c10"),
        ))
        .expect_err("an unloadable wheel fails");
        let message = format!("{error:#}");
        assert!(message.contains(UNTAGGED_FILE), "{message}");
        assert!(message.contains("flash_attn_2_cuda"), "{message}");
        assert!(message.contains("undefined symbol"), "{message}");
        assert!(message.contains("flash-attn===2.8.3"), "{message}");
    }

    #[test]
    fn a_forward_that_breaks_fails_the_install_naming_the_wheel() {
        let error = run_with(report(
            Stage::ForwardFailed,
            Some("2.8.3"),
            Some("RuntimeError: HIP error: invalid device function"),
        ))
        .expect_err("a broken forward fails");
        let message = format!("{error:#}");
        assert!(message.contains(UNTAGGED_FILE), "{message}");
        assert!(message.contains("invalid device function"), "{message}");
    }

    #[test]
    fn no_visible_gpu_warns_and_does_not_fail() {
        let notes = run_with(report(Stage::NoGpu, Some("2.8.3"), None)).expect("no GPU passes");
        assert!(notes[0].contains(UNTAGGED_FILE), "{notes:?}");
        assert!(
            notes[1].contains("no GPU is visible") && notes[1].contains("not exercised"),
            "{notes:?}"
        );
    }

    #[test]
    fn a_torch_that_does_not_import_is_not_blamed_on_the_wheel() {
        let notes = run_with(report(
            Stage::TorchImportFailed,
            Some("2.8.3"),
            Some("OSError: libamdhip64.so.7: cannot open shared object file"),
        ))
        .expect("an unjudgeable wheel passes");
        assert!(notes[1].contains("torch does not import"), "{notes:?}");
    }

    #[test]
    fn a_missing_distribution_fails_the_install() {
        let mut absent = report(
            Stage::NotInstalled,
            None,
            Some("PackageNotFoundError: flash-attn"),
        );
        absent.tags.clear();
        let error = run_with(absent).expect_err("a missing wheel fails");
        let message = format!("{error:#}");
        assert!(message.contains("not installed"), "{message}");
        assert!(message.contains("flash-attn===2.8.3"), "{message}");
    }

    #[test]
    fn a_check_that_cannot_run_fails_naming_the_pin() {
        let error = smoke_test_with(&install(), || bail!("timed out after 300s"), |_| Ok(None))
            .expect_err("an unfinished check fails");
        let message = format!("{error:#}");
        assert!(message.contains("flash-attn===2.8.3"), "{message}");
        assert!(message.contains("timed out"), "{message}");
    }

    #[test]
    fn the_flash_attn_pin_is_found_among_the_install_pins() {
        let pins = vec![
            "torch==2.14.0".to_owned(),
            "flash-attn===2.8.3".to_owned(),
            "amd-aiter==0.1.24".to_owned(),
        ];
        assert_eq!(flash_attn_pin(&pins), Some("flash-attn===2.8.3"));
        assert_eq!(flash_attn_pin(&pins[..1]), None);
    }

    /// Stand-ins for torch, `flash_attn_2_cuda` and `flash_attn`, and a `flash-attn`
    /// dist-info, that [`SMOKE_SCRIPT`] imports from `PYTHONPATH`. `STUB_GPUS`,
    /// `STUB_TORCH`, `STUB_IMPORT` and `STUB_FORWARD` choose what they do.
    #[cfg(target_os = "linux")]
    fn write_stub_environment(version: &str) -> rocm_core::test_scratch::TestRoot {
        let root = rocm_core::test_scratch::TestRoot::new("flash-attn-smoke");
        let write = |relative: &str, body: &str| {
            let path = root.path().join(relative);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("directory");
            std::fs::write(path, body).expect("stub file");
        };
        write(
            "torch/__init__.py",
            "import os\n\
             if os.environ.get('STUB_TORCH') == 'fail':\n    raise OSError('libamdhip64.so.7: cannot open shared object file')\n\
             float16 = 'float16'\n\
             class Tensor:\n    shape = (1, 32, 2, 64)\n    def all(self):\n        return True\n\
             class Cuda:\n    def device_count(self):\n        return int(os.environ['STUB_GPUS'])\n    def synchronize(self):\n        pass\n\
             cuda = Cuda()\n\
             def randn(*shape, device=None, dtype=None):\n    return Tensor()\n\
             def isfinite(tensor):\n    return tensor\n",
        );
        write(
            "flash_attn_2_cuda.py",
            "import os\nif os.environ.get('STUB_IMPORT') == 'fail':\n    raise ImportError('undefined symbol: _ZN3c10stub')\n",
        );
        write(
            "flash_attn/__init__.py",
            "import os\n\
             def flash_attn_func(q, k, v, causal=False):\n    if os.environ.get('STUB_FORWARD') == 'fail':\n        raise RuntimeError('HIP error: invalid device function')\n    return q\n",
        );
        let dist_info = format!("flash_attn-{version}.dist-info");
        write(
            &format!("{dist_info}/METADATA"),
            &format!("Metadata-Version: 2.1\nName: flash-attn\nVersion: {version}\n"),
        );
        write(
            &format!("{dist_info}/WHEEL"),
            "Wheel-Version: 1.0\nGenerator: stub\nRoot-Is-Purelib: false\nTag: cp314-cp314-linux_x86_64\n",
        );
        root
    }

    /// Runs the real script under `python3` against the stub environment, through
    /// the same judging a runtime's run goes through.
    #[cfg(target_os = "linux")]
    fn run_script(version: &str, stubs: &[(&str, &str)]) -> Result<Vec<String>> {
        let root = write_stub_environment(version);
        let mut command = ProcessCommand::new("python3");
        command
            .args(["-s", "-c", SMOKE_SCRIPT])
            .env("PYTHONPATH", root.path())
            .env("STUB_GPUS", "1")
            .envs(stubs.iter().copied());
        smoke_test_with(
            &install(),
            || run_smoke_command(command),
            |_| Ok(Some("cd".repeat(32))),
        )
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_script_passes_a_wheel_that_imports_and_runs_a_forward() {
        let notes = run_script("2.8.3", &[]).expect("a working wheel passes");
        assert!(notes[0].contains(UNTAGGED_FILE), "{notes:?}");
        assert!(notes[0].contains(&"cd".repeat(32)), "{notes:?}");
        assert!(notes[1].contains("passed"), "{notes:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_script_reports_a_rocm_tagged_version_as_tagged() {
        let notes = run_script("2.8.3+rocm10.2.0", &[]).expect("a tagged wheel passes");
        assert!(notes[0].contains("carries a ROCm tag"), "{notes:?}");
        assert!(
            notes[0].contains("flash_attn-2.8.3+rocm10.2.0-cp314-cp314-linux_x86_64.whl"),
            "{notes:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_script_fails_a_wheel_whose_extension_does_not_import() {
        let error = run_script("2.8.3", &[("STUB_IMPORT", "fail")]).expect_err("fails");
        let message = format!("{error:#}");
        assert!(message.contains(UNTAGGED_FILE), "{message}");
        assert!(
            message.contains("undefined symbol: _ZN3c10stub"),
            "{message}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_script_fails_a_wheel_whose_forward_breaks() {
        let error = run_script("2.8.3", &[("STUB_FORWARD", "fail")]).expect_err("fails");
        let message = format!("{error:#}");
        assert!(message.contains(UNTAGGED_FILE), "{message}");
        assert!(message.contains("invalid device function"), "{message}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_script_warns_instead_of_running_on_the_cpu_when_no_gpu_is_visible() {
        // The forward stub would fail if the script reached it, so a pass here
        // shows it stopped before the forward rather than running it elsewhere.
        let notes = run_script("2.8.3", &[("STUB_GPUS", "0"), ("STUB_FORWARD", "fail")])
            .expect("no GPU passes");
        assert!(notes[1].contains("no GPU is visible"), "{notes:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_script_does_not_blame_the_wheel_for_a_torch_that_will_not_import() {
        let notes = run_script("2.8.3", &[("STUB_TORCH", "fail"), ("STUB_IMPORT", "fail")])
            .expect("an unjudgeable wheel passes");
        assert!(notes[1].contains("libamdhip64.so.7"), "{notes:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_interpreter_that_ends_without_a_report_fails_the_install() {
        let mut command = ProcessCommand::new("python3");
        command.args(["-c", "import os; os._exit(3)"]);
        let error = smoke_test_with(&install(), || run_smoke_command(command), |_| Ok(None))
            .expect_err("a crash is a failure");
        let message = format!("{error:#}");
        assert!(message.contains("without a result"), "{message}");
        assert!(message.contains("flash-attn===2.8.3"), "{message}");
    }
}
