// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Offline CLI coverage of strict companion recovery (a cross-line companion with
//! no plain wheel is refused before anything is installed), SDK torch retention,
//! the flash-attn smoke check (an import failure fails the install, no visible
//! GPU only warns), and vLLM discovery stepping past a build for another ROCm line.
//! The stand-in uv records installed versions separately from its argv log.

use std::path::PathBuf;

use cucumber::{given, then, when};

use crate::E2eWorld;

const KEY: &str = "release-wheel-gfx1151-e2e-companion";
const INDEX: &str = "https://example.invalid/sdk-wheels";
const TEN_TWO_VLLM: &str = "0.32.1.dev0+g5df63a720.d20261204.rocm102";
const TEN_THREE_VLLM: &str = "0.32.1.dev1+g25f4ec829.d20261208.rocm103";

fn runtime(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("isolated root")
        .path()
        .join("companion-runtime")
}

#[given(
    regex = r"^a ROCm (10\.[12]\.0) runtime whose companion index (also serves plain wheels|has no plain wheels)$"
)]
async fn plant(world: &mut E2eWorld, sdk: String, availability: String) {
    plant_runtime(
        world,
        &sdk,
        availability == "also serves plain wheels",
        false,
        Smoke::Ok,
    );
}

/// What the stand-in interpreter answers the flash-attn smoke test with. The
/// report is the one the script in `engines/vllm/src/flash_attn_smoke.rs` prints;
/// that module's unit tests run the real script and its judging.
#[derive(Clone, Copy)]
enum Smoke {
    Ok,
    ImportFails,
    NoGpu,
}

impl Smoke {
    const fn report(self) -> &'static str {
        match self {
            Self::Ok => r#""stage": "ok""#,
            Self::ImportFails => {
                r#""stage": "import_failed", "detail": "ImportError: undefined symbol: _ZN3c10e2e""#
            }
            Self::NoGpu => r#""stage": "no_gpu""#,
        }
    }
}

#[given("a ROCm 10.2.0 runtime whose flash-attn wheel does not import")]
async fn plant_unloadable_flash_attn(world: &mut E2eWorld) {
    plant_runtime(world, "10.2.0", true, false, Smoke::ImportFails);
}

#[given("a ROCm 10.2.0 runtime with no GPU visible")]
async fn plant_without_gpu(world: &mut E2eWorld) {
    plant_runtime(world, "10.2.0", true, false, Smoke::NoGpu);
}

#[given("a ROCm 10.2.0 runtime whose vLLM index also publishes a newer vLLM build for ROCm 10.3")]
async fn plant_ten_three_vllm(world: &mut E2eWorld) {
    // The companions are served as plain wheels too, so the install gets past
    // their recovery and the scenario turns on the vLLM build alone.
    plant_runtime(world, "10.2.0", true, true, Smoke::Ok);
}

/// Plants a ROCm `sdk` runtime and a stand-in `uv` whose index serves plain
/// companion wheels when `plain`, and, when `ten_three_vllm`, a newer vLLM build
/// for ROCm 10.3 that it answers until the requirement excludes it with `!=`.
fn plant_runtime(world: &mut E2eWorld, sdk: &str, plain: bool, ten_three_vllm: bool, smoke: Smoke) {
    let root = world.isolated_root.as_ref().expect("isolated root").path();
    let rt = runtime(world);
    let bin = rt.join("bin");
    let shim = rt.join("shim");
    std::fs::create_dir_all(&bin).expect("runtime bin");
    std::fs::create_dir_all(&shim).expect("shim directory");
    std::fs::create_dir_all(rt.join("lib/python3.14/site-packages"))
        .expect("venv package directory");
    let (torch, vision, audio, vllm, other) = if sdk == "10.1.0" {
        ("2.13.0", "0.28.0", "2.11.0.2", "0.29.1", "10.2.0")
    } else {
        ("2.14.0", "0.29.2", "2.11.1", "0.32.1", "10.1.0")
    };
    let stack = format!(
        "torch=={torch}+rocm{sdk}\ntorchvision=={vision}+rocm{sdk}\ntorchaudio=={audio}+rocm{sdk}\n"
    );
    std::fs::write(rt.join("sdk-stack"), &stack).expect("SDK stack");
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("python"),
        format!(
            r#"#!/bin/sh
case "$*" in
  *sys.version_info*) echo cp314 ;;
  *find_spec*) echo '{{"present": true, "version": "{vllm}"}}' ;;
  *flash_attn_2_cuda*)
    # `read` is a builtin: the run's PATH is the shim directory alone.
    read -r installed < '{state}/flash-attn'
    printf 'ROCM_CLI_FLASH_ATTN_SMOKE {{"version": "%s", "tags": ["cp314-cp314-linux_x86_64"], {smoke_report}}}\n' "$installed" ;;
esac
exit 0
"#,
            state = rt.display(),
            smoke_report = smoke.report()
        ),
    )
    .expect("Python shim");
    rocm_core::fake_executable::write_fake_executable(&bin.join("vllm"), "#!/bin/sh\nexit 0\n")
        .expect("vLLM shim");
    let vllm_answer = if ten_three_vllm {
        format!(
            "vllm==*'!={TEN_THREE_VLLM}'*) echo ' + vllm=={TEN_TWO_VLLM}' >&2 ;;\n      \
             vllm==*) echo ' + vllm=={TEN_THREE_VLLM}' >&2 ;;"
        )
    } else {
        format!("vllm==*) echo ' + vllm=={vllm}+rocm{sdk}' >&2 ;;")
    };
    rocm_core::fake_executable::write_fake_executable(
        &shim.join("uv"),
        format!(
            r#"#!/bin/sh
echo "$*" >> "{state}/uv.log"
for last; do :; done
case "$*" in
  *"pip freeze"*) printf '%s' '{stack}' ;;
  *--dry-run*--config-file*)
    echo ' + flash-attn==2.8.3+rocm{other}' >&2
    echo ' + amd-aiter==0.1.24.post1+rocm{other}' >&2 ;;
  *--dry-run*)
    case "$last" in
      flash-attn===2.8.3|amd-aiter===0.1.24.post1)
        [ '{plain}' = true ] || exit 1
        pkg=${{last%%===*}}
        release=${{last#*===}}
        echo " + $pkg==$release" >&2 ;;
      {vllm_answer}
      *) echo " + $last" >&2 ;;
    esac ;;
  *"pip install"*)
    echo "$*" >> "{state}/installs"
    for arg in "$@"; do
      case "$arg" in
        flash-attn===2.8.3) echo 2.8.3 > "{state}/flash-attn" ;;
        flash-attn==*) echo '2.8.3+rocm{other}' > "{state}/flash-attn" ;;
        amd-aiter===0.1.24.post1) echo 0.1.24.post1 > "{state}/amd-aiter" ;;
        amd-aiter==*) echo '0.1.24.post1+rocm{other}' > "{state}/amd-aiter" ;;
        vllm==*) echo "${{arg#vllm==}}" > "{state}/vllm" ;;
      esac
    done ;;
esac
exit 0
"#,
            state = rt.display()
        ),
    )
    .expect("uv shim");
    for (name, body) in [
        (
            "ldconfig",
            "#!/bin/sh\necho 'libmpi.so.40 (libc6,x86-64) => /usr/lib/libmpi.so.40'\n",
        ),
        ("mpirun", "#!/bin/sh\nexit 0\n"),
    ] {
        rocm_core::fake_executable::write_fake_executable(&shim.join(name), body)
            .expect("MPI shim");
    }
    let registry = root.join("data/runtimes/registry");
    std::fs::create_dir_all(&registry).expect("registry");
    let manifest = serde_json::json!({
        "runtime_key": KEY, "runtime_id": KEY, "channel": "release", "format": "wheel",
        "family": "gfx1151", "family_source": "e2e", "version": sdk,
        "install_root": rt, "python_executable": bin.join("python"),
        "index_url": INDEX, "installed_at_unix_ms": 1,
        "selected_artifact_url": "https://example.invalid/sdk.whl",
    });
    std::fs::write(
        registry.join(format!("{KEY}.json")),
        serde_json::to_vec(&manifest).expect("manifest JSON"),
    )
    .expect("manifest");
}

#[when("the user reinstalls vLLM against the mixed companion index")]
async fn reinstall(world: &mut E2eWorld) {
    install_vllm(world, true);
}

#[when("the user installs vLLM again without reinstalling")]
async fn install_again(world: &mut E2eWorld) {
    // What the first run installed, for the step that checks nothing more was.
    let rt = runtime(world);
    std::fs::copy(rt.join("installs"), rt.join("installs-first-run")).expect("first install log");
    install_vllm(world, false);
}

fn install_vllm(world: &mut E2eWorld, reinstall: bool) {
    let shim = runtime(world).join("shim");
    let mut args = vec!["engines", "install", "vllm", "--runtime-id", KEY, "--yes"];
    if reinstall {
        args.push("--reinstall");
    }
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &args,
        &[
            // The smoke test reads the wheel's hash off the index page; a proxy
            // nothing listens on makes that lookup fail at once, so the run never
            // reaches the real index.
            ("HTTPS_PROXY", "http://127.0.0.1:9"),
            ("PATH", shim.to_str().expect("shim path")),
            (
                "ROCM_CLI_UV_BINARY",
                shim.join("uv").to_str().expect("uv path"),
            ),
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

fn output(world: &E2eWorld) -> String {
    format!(
        "{}{}",
        world.cli_output.as_deref().unwrap_or_default(),
        world.cli_stderr.as_deref().unwrap_or_default()
    )
}

#[then("the plain companion wheels are installed and the recovery is reported")]
async fn assert_recovered(world: &mut E2eWorld) {
    let output = output(world);
    assert_eq!(world.cli_rc, Some(0), "{output}");
    for (pkg, release) in [("flash-attn", "2.8.3"), ("amd-aiter", "0.1.24.post1")] {
        assert_eq!(
            std::fs::read_to_string(runtime(world).join(pkg))
                .expect("installed version")
                .trim(),
            release,
            "{output}"
        );
        assert!(
            output.contains(&format!("with `{pkg}=={release}` from `{pkg}==={release}`")),
            "{output}"
        );
    }
}

#[then("the SDK torch stack is realigned from its recorded index")]
async fn assert_stack(world: &mut E2eWorld) {
    let rt = runtime(world);
    let installs = std::fs::read_to_string(rt.join("installs")).expect("install log");
    let realign = installs
        .lines()
        .find(|line| line.contains("torchvision=="))
        .expect("trio realign");
    for pin in std::fs::read_to_string(rt.join("sdk-stack"))
        .expect("SDK stack")
        .lines()
    {
        assert!(
            realign.split_whitespace().any(|arg| arg == pin),
            "{realign}"
        );
    }
    assert!(
        realign.contains(&format!("--index-url {INDEX}")),
        "{realign}"
    );
}

#[then("the cross-line companion is refused and no packages are installed")]
async fn assert_refused(world: &mut E2eWorld) {
    let output = output(world);
    assert_ne!(world.cli_rc, Some(0), "{output}");
    assert!(
        output.contains("flash-attn==2.8.3+rocm10.1.0") && output.contains("10.2"),
        "{output}"
    );
    assert!(!runtime(world).join("installs").exists(), "{output}");
}

#[then("the ROCm 10.2 vLLM build is installed and the skipped ROCm 10.3 build is reported")]
async fn assert_stepped_past(world: &mut E2eWorld) {
    let output = output(world);
    assert_eq!(world.cli_rc, Some(0), "{output}");
    let rt = runtime(world);
    assert_eq!(
        std::fs::read_to_string(rt.join("vllm"))
            .expect("installed vLLM version")
            .trim(),
        TEN_TWO_VLLM,
        "{output}"
    );
    let installs = std::fs::read_to_string(rt.join("installs")).expect("install log");
    assert!(!installs.contains(TEN_THREE_VLLM), "{installs}");
    assert!(
        output.contains(&format!(
            "Skipped vLLM `vllm=={TEN_THREE_VLLM}`, whose local version does not name ROCm \
             10.2.0; installing `vllm=={TEN_TWO_VLLM}`."
        )),
        "{output}"
    );
}

const RECOVERED_WHEEL: &str = "flash_attn-2.8.3-cp314-cp314-linux_x86_64.whl";

#[then(
    "the report names the installed flash-attn wheel, that it has no ROCm tag, and that the smoke test passed"
)]
async fn assert_wheel_named(world: &mut E2eWorld) {
    let output = output(world);
    assert_eq!(world.cli_rc, Some(0), "{output}");
    // The wheel the report names is the one the install put there.
    assert_eq!(
        std::fs::read_to_string(runtime(world).join("flash-attn"))
            .expect("installed flash-attn version")
            .trim(),
        "2.8.3",
        "{output}"
    );
    for expected in [
        RECOVERED_WHEEL,
        "installed as `flash-attn===2.8.3`",
        "carries no ROCm tag",
        "flash-attn smoke test passed",
    ] {
        assert!(output.contains(expected), "missing `{expected}`: {output}");
    }
    // The lookup of the index's hash has no index to reach here, and says so
    // rather than inventing one.
    assert!(output.contains("sha256 unavailable"), "{output}");
}

#[then("the install fails naming the flash-attn wheel and the import error")]
async fn assert_import_failure_names_wheel(world: &mut E2eWorld) {
    let output = output(world);
    assert_ne!(world.cli_rc, Some(0), "{output}");
    for expected in [
        RECOVERED_WHEEL,
        "flash-attn smoke test failed",
        "import flash_attn_2_cuda",
        "undefined symbol: _ZN3c10e2e",
    ] {
        assert!(output.contains(expected), "missing `{expected}`: {output}");
    }
}

#[then("the second install fails naming the flash-attn wheel without installing anything")]
async fn assert_second_install_fails(world: &mut E2eWorld) {
    let output = output(world);
    assert_ne!(world.cli_rc, Some(0), "{output}");
    assert!(output.contains(RECOVERED_WHEEL), "{output}");
    assert!(output.contains("flash-attn smoke test failed"), "{output}");
    let rt = runtime(world);
    assert_eq!(
        std::fs::read_to_string(rt.join("installs")).expect("install log"),
        std::fs::read_to_string(rt.join("installs-first-run")).expect("first install log"),
        "the second run must be the check alone: {output}"
    );
}

#[then("the install succeeds and warns that the flash-attn wheel was not exercised on a GPU")]
async fn assert_no_gpu_warning(world: &mut E2eWorld) {
    let output = output(world);
    assert_eq!(world.cli_rc, Some(0), "{output}");
    assert!(output.contains(RECOVERED_WHEEL), "{output}");
    assert!(
        output.contains("no GPU is visible") && output.contains("not exercised on a GPU"),
        "{output}"
    );
}
