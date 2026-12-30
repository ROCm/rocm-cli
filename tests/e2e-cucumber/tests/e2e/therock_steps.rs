// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `therock_next_generation.feature` and `download_progress_pty.feature`.
//!
//! Scenarios 01-05 serve both the canonical release layout and the ROCm 10
//! ("next") layout from one loopback server, under `current/` and `next/`
//! prefixes, and point the gated `ROCM_CLI_THEROCK_*_BASE` overrides at them.
//! Serving both — rather than only the one a scenario expects to be used — is
//! what makes "the canonical stream is still canonical" and "the next stream is
//! only reached when explicitly pinned" assertable: a dispatch regression
//! resolves the *other* fixture instead of failing to resolve anything.
//!
//! Scenario 06 sets an override without the trust opt-in and resolves the live
//! default index, proving the child CLI ignores the untrusted value end to end.
//!
//! Scenario 07 installs for real against `stable.repo.amd.com` on a self-hosted
//! GPU runner, with no `--family` override. The fixture scenarios prove dispatch
//! and refusal logic for a supplied exact arch; this one proves the exact arch
//! can come from `resolve_family`'s host probe (`detect_host_gfx_target`) and that
//! the resulting managed SDK/Torch stack executes a real GPU kernel.
//!
//! Also the steps of `runtime_setup.feature`'s runtime-40 and runtime-41, the
//! failed-managed-Python and failed-package-lookup installs: a recording `uv`
//! that fails every command, and assertions on the sentence naming the failed
//! step (runtime-40) or on the first cause the error lists (runtime-41),
//! together with the state the failure leaves behind.
//!
//! And those of runtime-45, runtime-46 and runtime-47, the previews that fail on
//! an untrusted certificate: a recording `uv` that fails on one (runtime-45, and
//! runtime-46 with the variable an older `uv` reads), and the CLI's own read of
//! the package index from the loopback HTTPS fixture of `tls_fixture.rs`
//! (runtime-47), each followed by a second preview run with the variable or file
//! the failure named.
//!
//! And those of runtime-48, runtime-49 and runtime-50, the previews whose read of
//! a package index or tarball catalog fails for a reason other than a
//! certificate: a loopback server that has no such listing (runtime-48 and, by
//! the pinned route, runtime-50) and a catalog address nothing listens on
//! (runtime-49), with assertions on the sentence naming the step that failed.
//!
//! And those of runtime-51 to runtime-53, the real installs whose `uv` step fails:
//! the advice at the end of the failure (runtime-51, and runtime-52 for a failure
//! that is not about a certificate), and that `uv` was given the terminal for its
//! progress, under a pty (runtime-53).

use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

use cucumber::{given, then, when};
use e2e_cucumber::cli_failure_report;
use e2e_cucumber::loopback_http::LoopbackServer;
use e2e_cucumber::paced_download::{
    PacedDownloadServer, build_gzip_tarball, deterministic_payload,
};
use e2e_cucumber::tls_fixture::{REJECTION_LOG_TIMEOUT, TlsFixtureServer};

use crate::E2eWorld;
use crate::e2e::tui_driver::TuiSession;

/// The exact GFX arch the next layout needs. Not a group label: the aggregate
/// source publishes one `rocm-sdk-device-<arch>` payload per arch, and
/// `device-gfx120X-all` is not an extra it declares at all.
pub(super) const RAW_ARCH: &str = "gfx1200";
/// The family label `RAW_ARCH` normalizes to, used for the tarball file names
/// and the canonical (non-next) resolution.
const GROUP_FAMILY: &str = "gfx120X-all";

const NEXT_ROCM_VERSION: &str = "10.0.0";
const NEXT_TORCH_VERSION: &str = "2.12.0+rocm10.0.0";
const NEXT_TORCHVISION_VERSION: &str = "0.27.0+rocm10.0.0";
const NEXT_TORCHAUDIO_VERSION: &str = "2.9.1+rocm10.0.0";

/// A newer ROCm 10 build published beside `NEXT_ROCM_VERSION`, for the scenario
/// that pins the older one.
const NEWER_NEXT_ROCM_VERSION: &str = "10.1.0";
const NEWER_NEXT_TORCH_VERSION: &str = "2.13.0+rocm10.1.0";
const NEWER_NEXT_TORCHVISION_VERSION: &str = "0.28.0+rocm10.1.0";
/// Published for `NEWER_NEXT_ROCM_VERSION` after `NEWER_NEXT_TORCH_VERSION`, with
/// no torchvision built for it. Left to `uv`, the SDK takes this one and the
/// pair cannot register `torchvision::nms`; the series in `rocm-core`'s torch
/// stack table (torch 2.13, torchvision 0.28) is what keeps it off.
const NEWER_NEXT_UNPAIRED_TORCH_VERSION: &str = "2.14.0+rocm10.1.0";
/// The newer build's torchaudio, shaped like the live `whl-next` index's
/// `+rocm10.1.0` builds: an original release (CPU-only on the live index), the
/// hardware-verified rebuild, and a newer rebuild sharing the same label. The
/// verified one is the release `rocm_core::torch_stack::verified_torchaudio_release`
/// records for ROCm 10.1 (the torch stack table's exact torchaudio pin); this
/// fixture has to change with it.
const NEWER_NEXT_TORCHAUDIO_ORIGINAL_VERSION: &str = "2.11.0+rocm10.1.0";
const NEWER_NEXT_TORCHAUDIO_VERIFIED_VERSION: &str = "2.11.0.2+rocm10.1.0";
const NEWER_NEXT_TORCHAUDIO_NEWEST_VERSION: &str = "2.11.0.3+rocm10.1.0";
const NEWER_NEXT_TORCHAUDIO_VERSIONS: [&str; 3] = [
    NEWER_NEXT_TORCHAUDIO_ORIGINAL_VERSION,
    NEWER_NEXT_TORCHAUDIO_VERIFIED_VERSION,
    NEWER_NEXT_TORCHAUDIO_NEWEST_VERSION,
];
/// A rebuild of `NEXT_TORCHAUDIO_VERSION`, published the way the live index
/// publishes torchaudio rebuilds: as a fourth release segment.
const NEXT_TORCHAUDIO_REBUILD_VERSION: &str = "2.9.1.2+rocm10.0.0";
/// A still newer rebuild of the same build, published only as a wheel no host
/// running this suite can install (another CPython and OS).
const NEXT_TORCHAUDIO_FOREIGN_WHEEL_VERSION: &str = "2.9.1.3+rocm10.0.0";

/// The tag every fixture wheel carries unless a scenario says otherwise.
const ANY_WHEEL_TAG: &str = "py3-none-any";
const FOREIGN_WHEEL_TAG: &str = "cp39-cp39-macosx_11_0_arm64";

pub(super) const CURRENT_ROCM_VERSION: &str = "7.10.0";
const CURRENT_TORCH_VERSION: &str = "2.9.0+rocm7.10.0";
const CURRENT_TORCHVISION_VERSION: &str = "0.24.0+rocm7.10.0";
const CURRENT_TORCHAUDIO_VERSION: &str = "2.9.0+rocm7.10.0";

const NEXT_REAL_TARBALL: &str = "therock-dist-linux-gfx120X-all-10.0.0.tar.gz";
/// The non-release sibling the live catalog publishes beside the real archive.
const NEXT_TESTS_TARBALL: &str = "therock-dist-linux-gfx120X-all-tests-10.0.0.tar.gz";
const CURRENT_TARBALL: &str = "therock-dist-linux-gfx120X-all-7.10.0.tar.gz";
/// The ROCm version `NEXT_REAL_TARBALL` carries, as the preview reports it.
const NEXT_TARBALL_VERSION: &str = "10.0.0";

/// A host ROCm newer than `NEXT_TARBALL_VERSION`, reported with a packaging
/// build number the way a system install's `.info/version` reports one.
const HOST_ROCM_NEWER_WITH_BUILD_NUMBER: &str = "10.5.1-33";
/// The same host version with a suffix that is neither a build number nor a
/// PEP 440 stage. Dropping the whole suffix would read it as `10.5.1`, newer
/// than `NEXT_TARBALL_VERSION`; it must be read as "can't tell" instead.
const HOST_ROCM_WITH_UNREADABLE_SUFFIX: &str = "10.5.1-33rc1";

/// The nightly fixtures. The earlier nightly stream's last build is
/// 2026-08-22 and the newest layout's first is 2026-08-23, so the earlier build
/// can only be read from the earlier stream and the others only from the newest
/// layout's. `UNBUILT` is a `rocm` build published without its PyTorch wheels,
/// as a nightly `rocm` build is for a while after it lands.
const EARLIER_NIGHTLY_ROCM_VERSION: &str = "10.1.0a20260822";
const EARLIER_NIGHTLY_TORCH_VERSION: &str = "2.11.0+rocm10.1.0a20260822";
const EARLIER_NIGHTLY_TORCHVISION_VERSION: &str = "0.26.0+rocm10.1.0a20260822";
const EARLIER_NIGHTLY_TORCHAUDIO_VERSION: &str = "2.11.0+rocm10.1.0a20260822";
const NEXT_NIGHTLY_ROCM_VERSION: &str = "10.3.0a20261110";
const NEXT_NIGHTLY_TORCH_VERSION: &str = "2.15.0+rocm10.3.0a20261110";
const NEXT_NIGHTLY_TORCHVISION_VERSION: &str = "0.29.2+rocm10.3.0a20261110";
const NEXT_NIGHTLY_TORCHAUDIO_VERSION: &str = "2.11.1+rocm10.3.0a20261110";
const NEXT_NIGHTLY_UNBUILT_ROCM_VERSION: &str = "10.3.0a20261111";

/// How many leading bytes of `"Downloading {NEXT_REAL_TARBALL}"` to check for in
/// [`assert_spinner_lines_cleared`] below. Comfortably under the ~48-column
/// label budget `assemble_status_line` leaves on an 80-column terminal even at
/// the widest realistic progress suffix (see that assertion's comment) — the
/// full string would never fully render while the line is live, so a prefix
/// this short is what actually needs to disappear on clear.
const DOWNLOADING_PREFIX_LEN: usize = 30;

/// The `current/` fixture's served base, i.e. what the canonical release
/// overrides are pointed at.
fn current_pip_base(world: &E2eWorld) -> String {
    format!("{}/current", server_base(world))
}

/// The `next/` fixture's served base, i.e. what the ROCm 10 overrides are
/// pointed at.
fn next_pip_base(world: &E2eWorld) -> String {
    format!("{}/next", server_base(world))
}

fn next_tarball_base(world: &E2eWorld) -> String {
    format!("{}/tarball/next/", server_base(world))
}

fn server_base(world: &E2eWorld) -> String {
    world
        .artifact_server
        .as_ref()
        .expect("scenario started no fixture server")
        .base_url()
}

fn root(world: &E2eWorld) -> &Path {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
}

fn write_fixture(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("failed to create fixture directory");
    }
    std::fs::write(path, contents).expect("failed to write fixture file");
}

/// A PEP 503 style root listing. `validate_aggregate_index_layout` requires the
/// four stack packages, and `parse_aggregate_device_targets` reads the exact
/// published arches out of the `rocm-sdk-device-*` links — so the fixture has to
/// publish `rocm-sdk-device-gfx1200` for `device-gfx1200` to be requestable.
fn aggregate_root_html() -> String {
    [
        "rocm",
        "torch",
        "torchvision",
        "torchaudio",
        "rocm-sdk-device-gfx1200",
    ]
    .iter()
    .fold(String::new(), |mut html, name| {
        writeln!(html, "<a href=\"{name}/\">{name}</a>").expect("write fixture HTML");
        html
    })
}

/// One PEP 503 package page with PEP 658 metadata. The metadata lets uv resolve
/// the published dependency contract without downloading a wheel.
fn write_wheel_index(served: &Path, package: &str, version: &str, requires: &[String]) {
    write_wheel_index_builds(
        served,
        package,
        &[(version, ANY_WHEEL_TAG, requires.to_vec())],
    );
}

/// [`write_wheel_index`] for a page that lists several published builds, each
/// as `(version, wheel tag, requirements)`.
fn write_wheel_index_builds(served: &Path, package: &str, builds: &[(&str, &str, Vec<String>)]) {
    let mut html = String::new();
    for (version, wheel_tag, requires) in builds {
        let file_name = format!("{package}-{version}-{wheel_tag}.whl");
        writeln!(
            html,
            "<a href=\"{file_name}\" data-dist-info-metadata=\"true\">{file_name}</a>"
        )
        .expect("write fixture HTML");
        let mut metadata = format!("Metadata-Version: 2.3\nName: {package}\nVersion: {version}\n");
        if matches!(package, "rocm" | "torch" | "torchvision") {
            metadata.push_str("Provides-Extra: device-gfx1200\n");
        }
        if package == "rocm" {
            metadata.push_str("Provides-Extra: libraries\nProvides-Extra: devel\n");
        }
        for requirement in requires {
            writeln!(metadata, "Requires-Dist: {requirement}").expect("write fixture metadata");
        }
        write_fixture(&served.join(format!("{file_name}.metadata")), &metadata);
    }
    write_fixture(&served.join("index.html"), &html);
}

fn write_pip_index(served: &Path, versions: [(&str, &str); 4]) {
    write_fixture(&served.join("index.html"), &aggregate_root_html());
    let torch_version = versions
        .iter()
        .find_map(|(package, version)| (*package == "torch").then_some(*version))
        .expect("fixture must include torch");
    for (package, version) in versions {
        let requires = if matches!(package, "torchvision" | "torchaudio") {
            vec![format!("torch=={torch_version}")]
        } else {
            Vec::new()
        };
        write_wheel_index(&served.join(package), package, version, &requires);
    }
}

/// The scrapeable listing the tarball catalog publishes: a JS array of
/// `{name, mtime}` records.
fn tarball_index_html(files: &[(&str, f64)]) -> String {
    let entries = files
        .iter()
        .map(|(name, mtime)| format!("{{\"name\": \"{name}\", \"mtime\": {mtime:?}}}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("<html><body><script>const files = [{entries}];</script></body></html>")
}

fn allow_base_overrides(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_THEROCK_ALLOW_BASE_OVERRIDE", "1".into()));
}

/// Only the canonical release index, for a scenario that never pins ROCm 10 and
/// so never reaches the next layout.
#[given("a canonical release pip index fixture")]
async fn canonical_pip_index_fixture(world: &mut E2eWorld) {
    write_canonical_release_index(world);
    serve_pip_fixtures(world);
}

/// Writes the canonical release index under `therock-pip-fixtures/current` and
/// returns the folder that holds it.
fn write_canonical_release_index(world: &E2eWorld) -> std::path::PathBuf {
    let served = root(world).join("therock-pip-fixtures");
    write_pip_index(
        &served.join("current"),
        [
            ("rocm", CURRENT_ROCM_VERSION),
            ("torch", CURRENT_TORCH_VERSION),
            ("torchvision", CURRENT_TORCHVISION_VERSION),
            ("torchaudio", CURRENT_TORCHAUDIO_VERSION),
        ],
    );
    served
}

/// File the recording `uv` appends to, one line per invocation.
pub(super) const UV_INVOCATION_LOG: &str = "uv-invocations.log";

/// The per-scenario cache folder, under the scenario root.
const SCRATCH_CACHE_DIR: &str = "scratch-cache";

/// A host where the CLI can find no Python: `PATH` is one empty folder, so the
/// search comes up empty and no managed Python has been saved. `uv` is a
/// recording stand-in named through `ROCM_CLI_UV_BINARY`, so a CLI that goes on
/// to prepare a managed Python reaches it, instead of downloading the real one,
/// and leaves a line behind.
///
/// Relies on the ambient environment not naming a Python: a set
/// `ROCM_CLI_PYTHON` would answer the search before it looks at `PATH`, and a
/// set `ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP` would turn the case this
/// scenario is about into an error. Either would make the scenario pass or fail
/// for a reason it does not name, so they are refused up front.
#[given("a host with no usable Python and a recording uv")]
async fn host_with_no_python_and_recording_uv(world: &mut E2eWorld) {
    let scenario_root = host_without_python(world);
    let uv = scenario_root
        .join("recording-uv-bin")
        .join(e2e_cucumber::fixture_binary::fixture_target_name("uv"));
    crate::install_fixture_binary("fake-uv", &uv);
    world
        .command_env
        .push(("ROCM_CLI_UV_BINARY", uv.into_os_string()));
    world.command_env.push((
        "FAKE_UV_LOG",
        scenario_root.join(UV_INVOCATION_LOG).into_os_string(),
    ));
}

/// The same host with no `uv` anywhere: none named by `ROCM_CLI_UV_BINARY` and no
/// managed copy under the scenario's data folder, so a CLI that needs one would
/// have to download it. Nothing here can observe a `uv` run, since there is none to
/// run; what it can observe is the state a download leaves, which is why the
/// scenario's data and cache folders are the evidence.
#[given("a host with no uv and no usable Python")]
async fn host_with_no_uv_and_no_python(world: &mut E2eWorld) {
    assert!(
        std::env::var_os(rocm_core::uv::UV_BINARY_ENV).is_none(),
        "{} is set in the environment running the suite, which would put a uv on this host; \
         unset it",
        rocm_core::uv::UV_BINARY_ENV
    );
    host_without_python(world);
}

/// What the hosts these steps build share: `PATH` is one empty folder, so no Python is found
/// and none has been saved, and the CLI has a cache folder of its own. Returns
/// the scenario root.
fn host_without_python(world: &mut E2eWorld) -> std::path::PathBuf {
    for var in [
        "ROCM_CLI_PYTHON",
        "ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP",
    ] {
        assert!(
            std::env::var_os(var).is_none(),
            "{var} is set in the environment running the suite, which would change what this \
             scenario exercises; unset it"
        );
    }
    let scenario_root = root(world).to_path_buf();
    let empty_path = scenario_root.join("no-python-on-path");
    std::fs::create_dir_all(&empty_path).expect("failed to create the empty PATH folder");
    world
        .command_env
        .push(("PATH", empty_path.into_os_string()));
    // A cache folder of this scenario's own. The harness otherwise points the
    // CLI at a cache shared across scenarios and, on CI, across runs, where a
    // tool archive an earlier run left would trip the backstop check for one in
    // the cache. Overrides the shared one for this scenario only.
    let scratch_cache = scenario_root.join(SCRATCH_CACHE_DIR);
    std::fs::create_dir_all(&scratch_cache).expect("failed to create the scratch cache folder");
    world
        .command_env
        .push(("ROCM_CLI_CACHE_DIR", scratch_cache.into_os_string()));
    scenario_root
}

#[given("a canonical release pip index fixture and a ROCm 10 pip index fixture")]
async fn pip_index_fixtures(world: &mut E2eWorld) {
    let served = root(world).join("therock-pip-fixtures");
    write_pip_index(
        &served.join("current"),
        [
            ("rocm", CURRENT_ROCM_VERSION),
            ("torch", CURRENT_TORCH_VERSION),
            ("torchvision", CURRENT_TORCHVISION_VERSION),
            ("torchaudio", CURRENT_TORCHAUDIO_VERSION),
        ],
    );
    write_pip_index(
        &served.join("next"),
        [
            ("rocm", NEXT_ROCM_VERSION),
            ("torch", NEXT_TORCH_VERSION),
            ("torchvision", NEXT_TORCHVISION_VERSION),
            ("torchaudio", NEXT_TORCHAUDIO_VERSION),
        ],
    );
    serve_pip_fixtures(world);
}

/// Serves `therock-pip-fixtures/` and points both the canonical release and
/// the ROCm 10 pip bases at it, through the explicit trust gate.
fn serve_pip_fixtures(world: &mut E2eWorld) {
    let served = root(world).join("therock-pip-fixtures");
    world.artifact_server = Some(LoopbackServer::start(&served));
    arm_pip_fixture_env(world);
}

/// Points the next CLI call at the running pip fixtures. The scenario's
/// environment is handed to one call and then dropped
/// (`scenario_command` in `tests/e2e.rs`, which `run_rocm_with_scenario_env_off_executor`
/// calls), so a scenario that runs the CLI twice has to
/// arm it again before the second; otherwise that call reads the live index.
fn arm_pip_fixture_env(world: &mut E2eWorld) {
    allow_base_overrides(world);
    let current = current_pip_base(world);
    let next = next_pip_base(world);
    world
        .command_env
        .push(("ROCM_CLI_THEROCK_RELEASE_PIP_BASE", current.into()));
    world
        .command_env
        .push(("ROCM_CLI_THEROCK_NEXT_PIP_BASE", next.into()));
}

/// Two ROCm 10 builds on one ROCm 10 index, with each package's dependency
/// contract shaped like the live preview index's: torch requires its exact
/// `rocm` build, so pinning `rocm` carries it. The older build's torchvision
/// requires its exact torch; the newer build's requires any torch, and a newer
/// torch than it was built against is published beside it (see
/// `NEWER_NEXT_UNPAIRED_TORCH_VERSION`). Torchaudio requires neither, so
/// nothing in its metadata ties it to a build. `torchaudio` lists the
/// torchaudio builds the index publishes, each with its wheel tag.
fn serve_two_next_builds(world: &mut E2eWorld, torchaudio: &[(&str, &str)]) {
    let served = root(world).join("therock-pip-fixtures").join("next");
    write_fixture(&served.join("index.html"), &aggregate_root_html());
    let builds = [
        (
            NEXT_ROCM_VERSION,
            NEXT_TORCH_VERSION,
            NEXT_TORCHVISION_VERSION,
        ),
        (
            NEWER_NEXT_ROCM_VERSION,
            NEWER_NEXT_TORCH_VERSION,
            NEWER_NEXT_TORCHVISION_VERSION,
        ),
    ];
    let rocm = builds.map(|(rocm, ..)| (rocm, ANY_WHEEL_TAG, Vec::new()));
    let mut torch = builds
        .map(|(rocm, torch, _)| (torch, ANY_WHEEL_TAG, vec![format!("rocm=={rocm}")]))
        .to_vec();
    // A torch newer than the one torchvision was built against, for the same
    // `rocm` build, as the live index published for ROCm 10.1.0.
    torch.push((
        NEWER_NEXT_UNPAIRED_TORCH_VERSION,
        ANY_WHEEL_TAG,
        vec![format!("rocm=={NEWER_NEXT_ROCM_VERSION}")],
    ));
    // The newer build's torchvision names no exact torch, as on the live index,
    // so only the series the SDK asks for keeps it off the newer torch above.
    let torchvision = builds.map(|(rocm, torch, torchvision)| {
        let requires = if rocm == NEWER_NEXT_ROCM_VERSION {
            "torch".to_owned()
        } else {
            format!("torch=={torch}")
        };
        (torchvision, ANY_WHEEL_TAG, vec![requires])
    });
    let torchaudio = torchaudio
        .iter()
        .map(|(version, wheel_tag)| (*version, *wheel_tag, Vec::new()))
        .collect::<Vec<_>>();
    write_wheel_index_builds(&served.join("rocm"), "rocm", &rocm);
    write_wheel_index_builds(&served.join("torch"), "torch", &torch);
    write_wheel_index_builds(&served.join("torchvision"), "torchvision", &torchvision);
    write_wheel_index_builds(&served.join("torchaudio"), "torchaudio", &torchaudio);
    serve_pip_fixtures(world);
}

/// The older build also carries a torchaudio rebuild, as the live index does,
/// and a newer rebuild still that this host cannot install. The newer build
/// carries a hardware-verified torchaudio with a newer rebuild beside it.
fn serve_two_next_builds_with_torchaudio_rebuilds(world: &mut E2eWorld) {
    let mut torchaudio = vec![
        (NEXT_TORCHAUDIO_VERSION, ANY_WHEEL_TAG),
        (NEXT_TORCHAUDIO_REBUILD_VERSION, ANY_WHEEL_TAG),
        (NEXT_TORCHAUDIO_FOREIGN_WHEEL_VERSION, FOREIGN_WHEEL_TAG),
    ];
    torchaudio.extend(NEWER_NEXT_TORCHAUDIO_VERSIONS.map(|version| (version, ANY_WHEEL_TAG)));
    serve_two_next_builds(world, &torchaudio);
}

#[given("a ROCm 10 pip index fixture that also publishes a newer ROCm 10 build")]
async fn pip_index_fixture_with_newer_next_build(world: &mut E2eWorld) {
    serve_two_next_builds_with_torchaudio_rebuilds(world);
}

/// The same index as the newer-build fixture, named for what the
/// verified-torchaudio scenario needs from it: ROCm 10.1.0's original
/// torchaudio release, its hardware-verified rebuild and a newer rebuild all
/// share the `+rocm10.1.0` label.
#[given("a ROCm 10 pip index fixture where several torchaudio rebuilds share one ROCm label")]
async fn pip_index_fixture_with_torchaudio_rebuilds_sharing_a_label(world: &mut E2eWorld) {
    serve_two_next_builds_with_torchaudio_rebuilds(world);
}

/// The pinned build's only torchaudio is a wheel this host cannot install, so
/// for this Python and platform it publishes none; the newer build publishes
/// installable ones.
#[given(
    "a ROCm 10 pip index fixture whose ROCm 10.0.0 torchaudio is only a wheel this host cannot install"
)]
async fn pip_index_fixture_without_pinned_torchaudio(world: &mut E2eWorld) {
    let mut torchaudio = vec![(NEXT_TORCHAUDIO_FOREIGN_WHEEL_VERSION, FOREIGN_WHEEL_TAG)];
    torchaudio.extend(NEWER_NEXT_TORCHAUDIO_VERSIONS.map(|version| (version, ANY_WHEEL_TAG)));
    serve_two_next_builds(world, &torchaudio);
}

/// Registry key for the planted manifest below. Filename-safe (no `:`), same
/// reasoning as `runtime_lifecycle_steps.rs`'s planted keys.
const NEXT_GROUPED_FAMILY_RUNTIME_KEY: &str = "release-wheel-next-v1-gfx120x-all-9-0-0";

/// Plants a `wheel`/`next-v1` runtime manifest whose family is a *group* label
/// (`gfx120X-all` — every family this PR adds is one), with the exact arch it
/// was installed for recorded in `wheel_composition.rocm_sdk_target`, exactly
/// the shape a real ROCm 10 install produces. `apply_runtime_update` ->
/// `install_sdk_for_update` -> `install_wheel_runtime` must resolve past this
/// without the user ever typing `--family gfx1200` again.
///
/// Version `9.0.0` (older than the fixture's published `NEXT_ROCM_VERSION`) so
/// the update plan finds one available; nothing about this scenario depends on
/// a real ROCm 9 having existed, since the layout is read from
/// `source_layout_generation`, not derived from the version string.
#[given("a registered ROCm 10 wheel runtime with a grouped family")]
async fn registered_next_wheel_runtime_with_grouped_family(world: &mut E2eWorld) {
    let install_root = root(world).join("runtime-next-grouped-family");
    std::fs::create_dir_all(&install_root).expect("failed to create install root");

    let registry = root(world).join("data").join("runtimes").join("registry");
    std::fs::create_dir_all(&registry).expect("failed to create registry dir");
    let manifest = serde_json::to_string_pretty(&serde_json::json!({
        "runtime_key": NEXT_GROUPED_FAMILY_RUNTIME_KEY,
        "runtime_id": format!("therock-release:{GROUP_FAMILY}"),
        "channel": "release",
        "format": "wheel",
        "family": GROUP_FAMILY,
        "family_source": "manual",
        "version": "9.0.0",
        "install_root": install_root,
        "selected_artifact_url": "https://example.invalid/rocm",
        "source_layout_generation": "next-v1",
        "read_only": false,
        "wheel_composition": {
            "source_layout_generation": "next-v1",
            "package_specs": [
                format!("rocm[libraries,devel,device-{RAW_ARCH}]==9.0.0"),
                "torch==2.9.0+rocm9.0.0",
                "torchvision==0.24.0+rocm9.0.0",
                "torchaudio==2.9.0+rocm9.0.0",
            ],
            "rocm_sdk_target": RAW_ARCH,
        },
        "installed_at_unix_ms": 1_700_000_000_000u64,
    }))
    .expect("failed to serialize runtime manifest");
    std::fs::write(
        registry.join(format!("{NEXT_GROUPED_FAMILY_RUNTIME_KEY}.json")),
        manifest,
    )
    .expect("failed to write runtime manifest");
}

/// Registry key for the planted canonical wheel runtime below.
const OLDER_WHEEL_RUNTIME_KEY: &str = "release-wheel-gfx1200-7-9-0";

/// Plants a canonical-layout wheel runtime older than the release index the
/// fixture serves, whose manifest records no Python (a runtime registered before
/// the field was written, or whose recorded interpreter is gone). The update
/// check then has to find an interpreter for itself, which on the host the
/// recording-uv Given builds means preparing one. No `source_layout_generation`
/// is recorded, so the manifest reads as the canonical stream, as an old one does.
#[given("a registered wheel runtime older than the index with no recorded Python")]
async fn registered_older_wheel_runtime_without_python(world: &mut E2eWorld) {
    plant_older_wheel_runtime(world, RAW_ARCH);
}

/// The same runtime of the earlier release stream, recorded with only a family
/// label (`gfx120X-all`) and no exact arch, as an install made with a group
/// label leaves it. Updating it reads the stream it was recorded in, which serves
/// group labels, so it must not be asked for an exact arch.
#[given("a registered wheel runtime of the earlier release stream with a grouped family")]
async fn registered_older_wheel_runtime_with_grouped_family(world: &mut E2eWorld) {
    plant_older_wheel_runtime(world, GROUP_FAMILY);
}

fn plant_older_wheel_runtime(world: &mut E2eWorld, family: &str) {
    let install_root = root(world).join("runtime-older-wheel");
    std::fs::create_dir_all(&install_root).expect("failed to create install root");
    let registry = root(world).join("data").join("runtimes").join("registry");
    std::fs::create_dir_all(&registry).expect("failed to create registry dir");
    let manifest = serde_json::to_string_pretty(&serde_json::json!({
        "runtime_key": OLDER_WHEEL_RUNTIME_KEY,
        "runtime_id": format!("therock-release:{family}"),
        "channel": "release",
        "format": "wheel",
        "family": family,
        "family_source": "manual",
        "version": "7.9.0",
        "install_root": install_root,
        "selected_artifact_url": "https://example.invalid/rocm",
        "read_only": false,
        "installed_at_unix_ms": 1_700_000_000_000u64,
    }))
    .expect("failed to serialize runtime manifest");
    std::fs::write(
        registry.join(format!("{OLDER_WHEEL_RUNTIME_KEY}.json")),
        manifest,
    )
    .expect("failed to write runtime manifest");
}

#[when("the user checks for updates against the pip index")]
async fn check_updates_against_pip_index(world: &mut E2eWorld) {
    preview_ok(world, &["update"]).await;
}

#[when("the user previews applying the update to that wheel runtime")]
async fn preview_apply_update_to_older_wheel_runtime(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "update",
            "--apply",
            "--dry-run",
            "--runtime",
            OLDER_WHEEL_RUNTIME_KEY,
        ],
    )
    .await;
}

/// The report reached a verdict (the runtime is behind the index) and says what
/// the update would do about Python, without a path that would be a guess.
#[then("the report offers the newer runtime and says it would prepare a managed Python")]
async fn report_offers_update_and_names_the_python_it_would_prepare(world: &mut E2eWorld) {
    assert_contains(
        world,
        &format!("runtime {OLDER_WHEEL_RUNTIME_KEY} format=wheel"),
        "the runtime line",
    );
    assert_contains(world, "status=update_available", "the runtime's verdict");
    assert_contains(
        world,
        &format!("latest={CURRENT_ROCM_VERSION}"),
        "the version the index publishes",
    );
    assert_contains(
        world,
        &format!(
            "python_note: no usable Python was found; updating would use uv to install managed \
             Python {CANONICAL_MANAGED_PYTHON}"
        ),
        "the note about the Python an update would prepare",
    );
}

/// The check says it prepared no Python, and the state it left agrees. Claim and
/// filesystem are checked together: the note alone would pass with the bug
/// present, and so would empty folders alone if the check had stopped before it
/// got to Python.
#[then("the update check prepared no Python, as it says")]
async fn update_check_prepared_no_python(world: &mut E2eWorld) {
    assert_contains(
        world,
        "which this check did not do",
        "the note about what the check skipped",
    );
    assert_no_python_prepared(world);
}

/// Makes the planted ROCm 10 runtime the active default, so a real install
/// without consent reaches the non-interactive refusal: past every point where
/// the plan is chosen and announced, but before `uv`, any download or any
/// change on disk.
#[given("that runtime is the active default")]
async fn planted_runtime_is_the_active_default(world: &mut E2eWorld) {
    // Black-box: plain JSON matching the CLI's on-disk config schema, as
    // `examine_steps.rs` plants it. Every field defaults.
    let config_dir = root(world).join("config");
    std::fs::create_dir_all(&config_dir).expect("failed to create config dir");
    let config = serde_json::json!({ "active_runtime_key": NEXT_GROUPED_FAMILY_RUNTIME_KEY });
    std::fs::write(
        config_dir.join("config.json"),
        serde_json::to_string_pretty(&config).expect("failed to serialize config"),
    )
    .expect("failed to write config");
}

#[when("the user installs a wheel SDK for arch gfx1200 pinned to ROCm 10.0.0 without confirming")]
async fn install_pinned_wheel_without_confirming(world: &mut E2eWorld) {
    // No `--dry-run`: the install-log note is printed only past the preview.
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            NEXT_ROCM_VERSION,
        ],
    )
    .await;
}

#[then("the install is refused without replacing the active default runtime")]
async fn install_refused_before_replacing_active_default(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no recorded exit code");
    let reported = format!(
        "{}\n{}",
        stdout(world),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    assert!(
        rc != 0 && reported.contains("--approve-replacing-active-default"),
        "expected the non-interactive refusal (rc {rc}):\n{reported}"
    );
    // The refusal comes before `uv` creates an environment: nothing installed.
    assert!(
        !reported.contains("Creating Python environment"),
        "the install went past the refusal:\n{reported}"
    );
    let registry = root(world).join("data").join("runtimes").join("registry");
    let registered = std::fs::read_dir(&registry)
        .expect("failed to read the runtime registry")
        .map(|entry| entry.expect("bad registry entry").file_name())
        .collect::<Vec<_>>();
    assert_eq!(
        registered,
        [std::ffi::OsString::from(format!(
            "{NEXT_GROUPED_FAMILY_RUNTIME_KEY}.json"
        ))],
        "the refused install registered a runtime"
    );
}

#[then(
    "the install log notes that its torchaudio is the newest build for ROCm 10.0.0 and not hardware-verified"
)]
async fn install_log_notes_unverified_torchaudio(world: &mut E2eWorld) {
    // The same build therock-next-11's preview pins on this fixture, so the
    // note names the build the install would have taken, not another one.
    assert_contains(
        world,
        &format!(
            "Note: torchaudio {NEXT_TORCHAUDIO_REBUILD_VERSION}, the newest build published for \
             ROCm {NEXT_ROCM_VERSION}; it is not hardware-verified, because no torchaudio release \
             is recorded as verified for this ROCm line"
        ),
        "unverified torchaudio install-log note",
    );
}

#[when("the user previews applying the pending update to that runtime")]
async fn preview_apply_pending_update(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "update",
            "--apply",
            "--dry-run",
            "--runtime",
            NEXT_GROUPED_FAMILY_RUNTIME_KEY,
        ],
    )
    .await;
}

#[given("an untrusted ROCm 10 pip base override")]
async fn untrusted_pip_index_fixture(world: &mut E2eWorld) {
    let served = root(world).join("untrusted-therock-pip-fixture");
    write_pip_index(
        &served,
        [
            ("rocm", NEXT_ROCM_VERSION),
            ("torch", NEXT_TORCH_VERSION),
            ("torchvision", NEXT_TORCHVISION_VERSION),
            ("torchaudio", NEXT_TORCHAUDIO_VERSION),
        ],
    );
    world.artifact_server = Some(LoopbackServer::start(&served));
    let untrusted = server_base(world);
    world
        .command_env
        .push(("ROCM_CLI_THEROCK_NEXT_PIP_BASE", untrusted.into()));
}

#[given("a canonical release tarball fixture and a ROCm 10 tarball fixture with a tests sibling")]
async fn tarball_index_fixtures(world: &mut E2eWorld) {
    let served = root(world).join("therock-tarball-fixtures");
    write_fixture(
        &served.join("tarball").join("current").join("index.html"),
        &tarball_index_html(&[(CURRENT_TARBALL, 1_787_000_000.0)]),
    );
    // The real archive is OLDER than its `-tests-` sibling, exactly as the live
    // catalog publishes them, so mtime alone selects the wrong file.
    write_fixture(
        &served.join("tarball").join("next").join("index.html"),
        &tarball_index_html(&[
            (NEXT_REAL_TARBALL, 1_787_612_008.0),
            (NEXT_TESTS_TARBALL, 1_787_612_032.0),
        ]),
    );
    world.artifact_server = Some(LoopbackServer::start(&served));
    allow_base_overrides(world);
    let base = server_base(world);
    let next = next_tarball_base(world);
    world.command_env.push((
        "ROCM_CLI_THEROCK_RELEASE_TARBALL_BASE",
        format!("{base}/tarball/current/").into(),
    ));
    world
        .command_env
        .push(("ROCM_CLI_THEROCK_NEXT_TARBALL_BASE", next.into()));
}

/// A host name that resolves nowhere, so a fixture behind it is reachable only
/// by asking the proxy named in `HTTP_PROXY`.
const PROXIED_CATALOG_HOST: &str = "sdk-catalog.invalid";

fn proxied_next_tarball_base() -> String {
    format!("http://{PROXIED_CATALOG_HOST}/tarball/next/")
}

#[given("the ROCm 10 tarball catalog is reachable only through the HTTP proxy setting")]
async fn next_tarball_catalog_behind_proxy(world: &mut E2eWorld) {
    let proxy = server_base(world);
    // Later entries win, so this replaces the loopback catalog base the
    // fixture step set with one that resolves nowhere.
    world.command_env.push((
        "ROCM_CLI_THEROCK_NEXT_TARBALL_BASE",
        proxied_next_tarball_base().into(),
    ));
    // Lower-case names win over upper-case ones, and a host's own `NO_PROXY`
    // could exempt the catalog, so name both spellings and clear the exemption.
    for name in ["HTTP_PROXY", "http_proxy"] {
        world.command_env.push((name, proxy.clone().into()));
    }
    for name in ["NO_PROXY", "no_proxy"] {
        world.command_env.push((name, "".into()));
    }
}

/// Size and pacing for the paced tarball fixture below: large enough (versus
/// the chunk size) that several chunk boundaries — and therefore several
/// observable progress frames — land before the transfer completes, and slow
/// enough per chunk that the PTY's poll cadence reliably samples an
/// intermediate, sub-100% frame rather than racing straight to completion.
///
/// The payload is tens of MB, not a few hundred KB, so that `tar -xf`
/// (spawned synchronously once the download completes — see
/// `extract_tarball`) takes long enough, via its own subprocess-spawn and
/// real disk I/O over a ~20MB archive, for the "Extracting …" spinner frame
/// to still be on screen the next time the PTY's poll checks it — the poll
/// cadence only governs how often the already-rendered screen is sampled, not
/// how fast extraction itself runs. The chunk size scales with the payload,
/// so the number of paced chunks — and therefore the download's observed
/// wall time — stays the same as before.
const PACED_TARBALL_PAYLOAD_BYTES: usize = 20_000_000;
const PACED_TARBALL_CHUNK_BYTES: usize = 1_600_000;
const PACED_TARBALL_CHUNK_DELAY: Duration = Duration::from_millis(150);
/// Wait budget for the PTY-driven download scenario below, mirroring
/// `engines_steps.rs`'s file-local `SCREEN_TIMEOUT` convention.
const PTY_SCREEN_TIMEOUT: Duration = Duration::from_secs(30);

#[given("a paced next-layout release tarball fixture")]
async fn paced_tarball_fixture(world: &mut E2eWorld) {
    let served = root(world).join("therock-paced-tarball-fixture");
    write_fixture(
        &served.join("tarball").join("next").join("index.html"),
        &tarball_index_html(&[(NEXT_REAL_TARBALL, 1_787_000_000.0)]),
    );

    // Build a real gzip tarball so `extract_tarball` (auto-detecting `-xf`) has
    // a genuine archive to unpack once the paced download completes. The
    // payload bytes come from a seeded CSPRNG (`StdRng`) rather than a simple
    // multiplicative-hash sequence: the latter looked scrambled but gzip still
    // crushed it down to under 2 KB (well under one paced chunk), collapsing
    // the whole "transfer" into a single unpaced chunk and defeating the
    // pacing entirely. `StdRng` output is high-entropy enough that gzip
    // cannot shrink it, keeping the wire transfer close to
    // `PACED_TARBALL_PAYLOAD_BYTES`.
    let build_dir = root(world).join("therock-paced-tarball-build");
    let payload_dir = build_dir.join("payload");
    std::fs::create_dir_all(&payload_dir).expect("failed to create tarball payload directory");
    let payload = deterministic_payload(PACED_TARBALL_PAYLOAD_BYTES);
    std::fs::write(payload_dir.join("payload.bin"), &payload)
        .expect("failed to write tarball payload");
    let contents = build_gzip_tarball(&build_dir, NEXT_REAL_TARBALL, "payload").await;

    world.paced_download_server = Some(PacedDownloadServer::start(
        &served,
        &format!("tarball/next/{NEXT_REAL_TARBALL}"),
        contents,
        PACED_TARBALL_CHUNK_BYTES,
        PACED_TARBALL_CHUNK_DELAY,
    ));
    allow_base_overrides(world);
    let base = world
        .paced_download_server
        .as_ref()
        .expect("paced download server was just started")
        .base_url();
    world.command_env.push((
        "ROCM_CLI_THEROCK_NEXT_TARBALL_BASE",
        format!("{base}/tarball/next/").into(),
    ));
}

#[when("the user installs the tarball SDK for arch gfx1200 under a real terminal")]
async fn install_tarball_sdk_under_pty(world: &mut E2eWorld) {
    // No `--version`: an unpinned release install reads the newest layout's
    // catalog, which the given-step populated with exactly one candidate,
    // `NEXT_REAL_TARBALL`. That layout picks its payload by exact arch, hence
    // `RAW_ARCH` rather than a group family.
    //
    // This scenario is testing the download spinner, not the post-install
    // torch-runtime-dependency setup — but a real SDK install completing
    // successfully triggers `ensure_libatomic_for_torch`/`ensure_libnuma_for_torch`,
    // which install a missing PyTorch runtime library through the real system
    // package manager whenever the test host happens to lack it. That is slow,
    // network-dependent, and mutates host state, none of which this scenario
    // should depend on, so disable it here.
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_TORCH_RUNTIME_DEP_CHECKS", "1".into()));
    let session = TuiSession::spawn(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "tarball",
            "--family",
            RAW_ARCH,
            "--yes",
        ],
    )
    .unwrap_or_else(|e| panic!("failed to spawn `rocm install sdk` under a pty: {e}"));
    world.tui = Some(session);
    // A successful install's summary is ~20 lines; on the default 24-row
    // screen it would scroll the download/extraction spinner rows off the top
    // before `assert_spinner_lines_cleared` ever reads them — that assertion
    // reads `screen_text`, the visible grid only, not the scrollback the
    // emulator retains behind it —
    // turning that assertion into a tautology regardless of whether
    // `Spinner::clear` actually ran. Grow rows only — not `use_detail_size`,
    // which also widens the terminal and would stop the label from
    // truncating, defeating the whole point of this scenario.
    //
    // Issued immediately after spawn with no synchronization point: this
    // assumes the child process's fork/exec and first spinner repaint take
    // longer than this resize call, so the grow always lands before more
    // than 24 lines could have been written. True at real process-startup
    // timings; there's no signal to wait on that would prove it instead.
    world
        .tui
        .as_mut()
        .expect("tui session was just set")
        .grow_rows(60)
        .unwrap_or_else(|e| panic!("failed to grow the pty's row count: {e}"));
}

#[then("the terminal shows an intermediate download progress frame")]
async fn assert_intermediate_download_progress_frame(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_mut()
        .expect("no pty session for the tarball install");
    session
        .assert_intermediate_download_progress_frame("the tarball install", PTY_SCREEN_TIMEOUT)
        .await;
}

#[then("the terminal shows the archive being extracted")]
async fn assert_extraction_frame_is_shown(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_mut()
        .expect("no pty session for the tarball install");
    session
        .wait_for_screen(
            &format!("Extracting {NEXT_REAL_TARBALL}"),
            PTY_SCREEN_TIMEOUT,
        )
        .await
        .unwrap_or_else(|e| panic!("extraction spinner frame never appeared: {e}"));
}

#[then("the tarball install exits cleanly")]
async fn assert_tarball_install_exits_cleanly(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_mut()
        .expect("no pty session for the tarball install");
    session
        .assert_exits_cleanly("the tarball install", PTY_SCREEN_TIMEOUT)
        .await;
}

#[then("the final terminal screen shows neither spinner line")]
async fn assert_spinner_lines_cleared(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_ref()
        .expect("no pty session for the tarball install");
    let screen = session.screen_text();
    // A live progress suffix (kept intact by `assemble_status_line`) can
    // truncate this label to a fraction of its length on an 80-column
    // terminal, so the download line never actually contains the full
    // "Downloading {NEXT_REAL_TARBALL}" string while it's showing — checking
    // for that full string here would pass trivially whether or not the line
    // was cleared. Truncation always keeps the label's head intact and cuts
    // its tail, so a short prefix is present whenever the line is live and
    // gone once `Spinner::clear` erases it.
    //
    // Note this download-line check by itself can't distinguish a real
    // `Drop`-time clear from the extraction spinner's first repaint simply
    // overwriting the same row with `Clear(CurrentLine)` — it would pass
    // either way, since extraction always starts once the download spinner
    // stops. The extraction assertion just below, and the ComfyUI scenario's
    // equivalent check (a spinner with nothing after it to overwrite its
    // row), are what actually prove `Spinner::clear` runs on `Drop`.
    let downloading = format!("Downloading {NEXT_REAL_TARBALL}");
    let downloading_prefix = downloading
        .get(..DOWNLOADING_PREFIX_LEN)
        .unwrap_or_else(|| {
            panic!(
                "DOWNLOADING_PREFIX_LEN ({DOWNLOADING_PREFIX_LEN}) is not a char boundary in \
             {downloading:?} — pick a length that lands on one, otherwise this assertion \
             would silently degrade to checking the untruncated label, which a live \
             truncated line never shows"
            )
        });
    assert!(
        !screen.contains(downloading_prefix),
        "download spinner line was not cleared on completion:\n{screen}"
    );
    assert!(
        !screen.contains(&format!("Extracting {NEXT_REAL_TARBALL}")),
        "extract spinner line was not cleared on completion:\n{screen}"
    );
}

async fn preview(world: &mut E2eWorld, args: &[&str]) -> i32 {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(world, args).await;
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
    rc
}

async fn preview_ok(world: &mut E2eWorld, args: &[&str]) {
    let rc = preview(world, args).await;
    assert!(
        rc == 0,
        "{}",
        cli_failure_report(
            args,
            rc,
            world.cli_output.as_deref().unwrap_or_default(),
            world.cli_stderr.as_deref().unwrap_or_default(),
        )
    );
}

/// A preview of the canonical (earlier) layout takes its exact GPU target from
/// the host, not from `--family`, so on a host with no matching GPU it prints its
/// whole plan and then fails with `dry_run_refusal:`, the refusal a real install
/// makes (scenario runtime-34 asserts that on its own). The scenarios that use
/// this helper are about what the plan resolved, so that refusal is the only
/// failure they let through; any other failure still fails them.
async fn preview_plan(world: &mut E2eWorld, args: &[&str]) {
    let rc = preview(world, args).await;
    assert!(
        rc == 0 || stdout(world).contains("\n  dry_run_refusal:"),
        "{}",
        cli_failure_report(
            args,
            rc,
            world.cli_output.as_deref().unwrap_or_default(),
            world.cli_stderr.as_deref().unwrap_or_default(),
        )
    );
}

#[when("the user previews a wheel SDK install for arch gfx1200 with no version pin")]
async fn preview_unpinned_wheel_install(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--dry-run",
        ],
    )
    .await;
}

#[when(
    "the user previews a wheel SDK install for arch gfx1200 with no version pin, asking for its details"
)]
async fn preview_unpinned_wheel_install_asking_for_details(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--verbose",
            "--dry-run",
        ],
    )
    .await;
}

#[then("the preview is marked as a dry run and claims nothing was installed")]
async fn preview_claims_nothing_was_installed(world: &mut E2eWorld) {
    assert_contains(world, "\n  mode: dry-run\n", "the dry-run marker");
    assert!(
        !stdout(world).contains("Installed ROCm SDK"),
        "a preview claimed an install:\n{}",
        stdout(world)
    );
}

/// A release pin below ROCm 10 is the one request that still reads the earlier
/// (canonical) release stream, so the scenarios whose subject is that stream
/// say so with a pin instead of leaning on a default that now reads the newest
/// layout.
#[when(
    "the user previews a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release"
)]
async fn preview_earlier_release_wheel_install(world: &mut E2eWorld) {
    preview_plan(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            CURRENT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

/// A `uv` the preview can use without fetching one. The resolution these
/// scenarios assert on is a real `uv pip compile` against the loopback fixtures,
/// so the stand-in `uv` of runtime-27 would not do; this installs the managed one
/// the way a real install would have (from the network, into the scenario's own
/// data folder, or, when `ROCM_CLI_UV_BINARY` names one, that one).
///
/// The download runs on a blocking thread: the suite is polled from one thread
/// (see `run_rocm_with_scenario_env_off_executor` in `tests/e2e.rs`), so a
/// synchronous download here stops every dashboard scenario's quit loop from
/// being polled for as long as it takes (#1312).
#[given("a uv is already installed")]
async fn a_uv_is_already_installed(world: &mut E2eWorld) {
    let paths = world.app_paths();
    tokio::task::spawn_blocking(move || rocm_core::ensure_uv_binary(&paths))
        .await
        .unwrap_or_else(|error| panic!("the thread installing uv failed: {error}"))
        .unwrap_or_else(|error| panic!("failed to install uv for the scenario: {error:#}"));
}

#[when("the user previews a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0")]
async fn preview_pinned_wheel_install(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            NEXT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[when(
    "the user previews a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0 on Python 3.12"
)]
async fn preview_pinned_wheel_install_on_python_312(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            NEXT_ROCM_VERSION,
            "--python-version",
            "3.12",
            "--dry-run",
        ],
    )
    .await;
}

#[when(
    "the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release on Python 3.13"
)]
async fn try_preview_earlier_release_wheel_install_on_python_313(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            CURRENT_ROCM_VERSION,
            "--python-version",
            "3.13",
            "--dry-run",
        ],
    )
    .await;
}

/// The plan names the requested interpreter and its tag. The default's tag is
/// checked absent too: a plan that printed both would pass the first two checks.
#[then("the preview plans Python 3.12 and its cp312 wheel tag and not the default")]
async fn preview_plans_requested_python(world: &mut E2eWorld) {
    assert_contains(
        world,
        "would use uv to install managed Python 3.12",
        "python note",
    );
    assert_contains(world, "python_wheel_tag: cp312", "python wheel tag");
    let out = stdout(world);
    assert!(
        !out.contains("cp314") && !out.contains("Python 3.14"),
        "the default Python must not appear in the plan:\n{out}"
    );
}

#[then(
    "the preview is refused because the layout has no wheels for that Python, and prepared none"
)]
async fn preview_refused_for_unpublished_python(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert!(
        stderr.contains("--python-version applies only to ROCm 10 and newer installs")
            && stderr.contains("this install uses Python 3.12"),
        "expected the refusal to name the Python that is allowed:\n{stderr}"
    );
    assert_no_python_prepared(world);
}

#[when(
    "the user previews a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0 with the toolchain"
)]
async fn preview_pinned_wheel_install_with_devel(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            NEXT_ROCM_VERSION,
            "--devel",
            "--dry-run",
        ],
    )
    .await;
}

#[then("the preview requests the gfx1200 device extras with the toolchain")]
async fn preview_requests_device_extras_with_devel(world: &mut E2eWorld) {
    // The opt-in half of the same assertion. Whole line for the same reason:
    // `devel` has to be added to the rocm extras without disturbing the device
    // payload on any of the four requirements.
    let expected = format!(
        "package_specs: rocm[libraries,devel,device-{RAW_ARCH}]=={NEXT_ROCM_VERSION} \
         torch[device-{RAW_ARCH}]=={NEXT_TORCH_VERSION} \
         torchvision[device-{RAW_ARCH}]=={NEXT_TORCHVISION_VERSION} \
         torchaudio=={NEXT_TORCHAUDIO_VERSION}"
    );
    assert_contains(world, &expected, "device extras with devel");
    assert_version_resolution_extras(world, true);
}

/// Distinct from [`preview_pinned_wheel_install`]: this scenario's whole point
/// is that the override is ignored and resolution falls through to the real
/// `DEFAULT_NEXT_RELEASE_PIP_BASE`, so the pin has to be a version that source
/// actually publishes right now — a hardcoded `10.0.0` would go stale the
/// moment it is superseded, same reasoning as `discover_latest_next_rocm_version`'s
/// other caller.
#[when(
    "the user previews a wheel SDK install for arch gfx1200 pinned to the latest published ROCm 10 version"
)]
async fn preview_pinned_wheel_install_latest_next_version(world: &mut E2eWorld) {
    let version = discover_latest_next_rocm_version().await;
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            &version,
            "--dry-run",
        ],
    )
    .await;
}

#[when("the user tries to preview a wheel SDK install for family gfx120X-all with no version pin")]
async fn try_preview_unpinned_wheel_install_with_group_family(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            GROUP_FAMILY,
            "--dry-run",
        ],
    )
    .await;
}

/// The refusal for a group family names pinning an earlier release as the way
/// to still install one, so the pin it names has to work: a group family with
/// an earlier ROCm 7 pin resolves from the earlier stream, which serves groups.
#[when(
    "the user previews a wheel SDK install for family gfx120X-all pinned to an earlier ROCm 7 release"
)]
async fn preview_earlier_release_wheel_install_with_group_family(world: &mut E2eWorld) {
    arm_pip_fixture_env(world);
    preview_plan(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            GROUP_FAMILY,
            "--version",
            CURRENT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[when(
    "the user tries to preview a wheel SDK install for family gfx120X-all pinned to an earlier ROCm 7 release"
)]
async fn try_preview_earlier_release_wheel_install_with_group_family(world: &mut E2eWorld) {
    arm_pip_fixture_env(world);
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            GROUP_FAMILY,
            "--version",
            CURRENT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[then(
    "the preview says a real install would fail for want of a GPU target, and still shows the plan"
)]
async fn preview_reports_the_refusal_with_its_plan(world: &mut E2eWorld) {
    let out = stdout(world);
    // The plan is whole: it got as far as the command line and the specs.
    assert!(out.contains("\n  mode: dry-run"), "no plan in:\n{out}");
    // Whatever the reason: a host with no GPU has no target, and a WSL host whose
    // passthrough is not ready reports one of another family. Both are refused,
    // and the plan's own line and the error must give the same one.
    let reason = out
        .lines()
        .find_map(|line| line.strip_prefix("  dry_run_refusal: a real install would fail: "))
        .unwrap_or_else(|| panic!("the plan does not say a real install would fail:\n{out}"));
    let err = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        err.contains("dry-run: a real install would fail") && err.contains(reason),
        "the error does not give the plan's reason `{reason}`:\n{err}"
    );
    assert!(
        !err.contains("preview the plan with `--dry-run`"),
        "the refusal still sends the user to --dry-run:\n{err}"
    );
    assert!(
        err.contains("`rocm examine --verbose`"),
        "the refusal should point at the detected GPU details:\n{err}"
    );
    if cfg!(windows) {
        assert!(
            !err.contains("`rocm diagnose`"),
            "native Windows should point at hardware examination:\n{err}"
        );
    }
}

#[when("the user previews a wheel SDK install for family gfx120X-all pinned to ROCm 10.0.0")]
async fn preview_pinned_wheel_install_with_group_family(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            GROUP_FAMILY,
            "--version",
            NEXT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[when("the user previews a wheel SDK install for arch gfx1200 pinned to ROCm 10.1.0")]
async fn preview_newer_pinned_wheel_install(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            NEWER_NEXT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[when("the user tries to preview a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0")]
async fn try_preview_pinned_wheel_install(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            NEXT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[when("the user previews a tarball SDK install for arch gfx1200 with no version pin")]
async fn preview_unpinned_tarball_install_for_arch(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "tarball",
            "--family",
            RAW_ARCH,
            "--dry-run",
        ],
    )
    .await;
}

/// A tarball catalog resolves a pin only in the newest layout, so a pin into the
/// earlier release stream is refused and points at the wheel install, which
/// does resolve it.
#[when(
    "the user tries to preview a tarball SDK install for arch gfx1200 pinned to an earlier ROCm 7 release"
)]
async fn try_preview_earlier_release_tarball_install(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "tarball",
            "--family",
            RAW_ARCH,
            "--version",
            CURRENT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[then("the failure points to a wheel install for that earlier release")]
async fn failure_points_to_a_wheel_install(world: &mut E2eWorld) {
    let reported = format!(
        "{}\n{}",
        stdout(world),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    assert!(
        reported.contains("use `--format wheel`"),
        "the refusal did not point to a wheel install:\n{reported}"
    );
    // The command it points to must itself work: the same pin as a wheel
    // install resolves from the earlier stream.
    arm_pip_fixture_env(world);
    preview_plan(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            CURRENT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
    assert_contains(
        world,
        &format!("selected_rocm_version: {CURRENT_ROCM_VERSION}"),
        "the earlier release the refusal points to",
    );
}

#[when("the user previews a tarball SDK install for arch gfx1200 pinned to ROCm 10.0.0")]
async fn preview_pinned_tarball_install(world: &mut E2eWorld) {
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "tarball",
            "--family",
            RAW_ARCH,
            "--version",
            NEXT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

#[when("the user previews a tarball SDK install for family gfx120X-all pinned to ROCm 10.0.0")]
async fn preview_pinned_tarball_install_with_group_family(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "tarball",
            "--family",
            GROUP_FAMILY,
            "--version",
            NEXT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

/// The install folder therock-next-15 asks for: inside the scenario's root, with
/// a lone `'` in its name — the shape the old dry-run quoter left bare.
const QUOTED_FOLDER_NAME: &str = "it's-here";

#[when(
    "the user previews a wheel SDK install for arch gfx1200 into a folder whose name has a quote"
)]
async fn preview_unpinned_wheel_install_into_quoted_folder(world: &mut E2eWorld) {
    preview_unpinned_wheel_install_into(world, QUOTED_FOLDER_NAME).await;
}

/// The install folder chat-22's assistant asks for, inside the scenario's root:
/// `&` starts a second command when a line holding it is pasted into `cmd.exe`,
/// even inside the POSIX single quotes the CLI renders it in.
pub(crate) const AMPERSAND_FOLDER_NAME: &str = "R&D-rocm";

/// Where chat-22's folder lives, so the assistant's step and the user's own
/// preview name the same one.
pub(crate) fn ampersand_folder(world: &E2eWorld) -> std::path::PathBuf {
    root(world).join(AMPERSAND_FOLDER_NAME)
}

#[when("the user previews that install into the same folder themselves")]
async fn preview_install_into_the_ampersand_folder(world: &mut E2eWorld) {
    preview_unpinned_wheel_install_into(world, AMPERSAND_FOLDER_NAME).await;
}

async fn preview_unpinned_wheel_install_into(world: &mut E2eWorld, folder_name: &str) {
    let prefix = root(world).join(folder_name).to_string_lossy().into_owned();
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--prefix",
            &prefix,
            "--dry-run",
        ],
    )
    .await;
}

#[then("the dry-run command line names that folder as a single argument")]
async fn assert_dry_run_command_keeps_quoted_folder_whole(world: &mut E2eWorld) {
    assert_dry_run_command_names_folder(world, QUOTED_FOLDER_NAME);
}

#[then("the dry-run command line names the folder with an ampersand as a single argument")]
async fn assert_dry_run_command_keeps_ampersand_folder_whole(world: &mut E2eWorld) {
    assert_dry_run_command_names_folder(world, AMPERSAND_FOLDER_NAME);
}

fn assert_dry_run_command_names_folder(world: &E2eWorld, folder_name: &str) {
    let output = stdout(world);
    let line = output
        .lines()
        .find_map(|line| line.trim().strip_prefix("command: "))
        .unwrap_or_else(|| panic!("no `command:` line in the dry-run preview:\n{output}"));
    let words = shlex::split(line)
        .unwrap_or_else(|| panic!("the dry-run `command:` line does not parse: `{line}`"));
    // By file name rather than the full path: the CLI resolves the prefix
    // through symlinks, so the folder's parent may be spelled differently from
    // the one this step built. What must hold is that one whole word names it.
    assert!(
        words
            .iter()
            .any(|word| { Path::new(word).file_name() == Some(std::ffi::OsStr::new(folder_name)) }),
        "the dry-run `command:` line must name the install folder as one argument, got `{line}`"
    );
}

fn stdout(world: &E2eWorld) -> &str {
    world.cli_output.as_deref().unwrap_or_default()
}

fn assert_contains(world: &E2eWorld, needle: &str, what: &str) {
    assert!(
        stdout(world).contains(needle),
        "{what}: expected {needle:?} in the preview:\n{}",
        stdout(world)
    );
}

/// The managed interpreter the canonical layout needs. Keep in step with
/// `DEFAULT_MANAGED_PYTHON_VERSION` in `apps/rocm/src/therock/python.rs`.
const CANONICAL_MANAGED_PYTHON: &str = "3.12";

#[then("the preview says a real install would prepare a managed Python")]
async fn preview_says_managed_python_would_be_prepared(world: &mut E2eWorld) {
    assert_contains(world, "python_source: managed", "python source");
    assert_contains(
        world,
        "python_launcher: not prepared by this preview",
        "python launcher",
    );
    assert_contains(
        world,
        &format!("would use uv to install managed Python {CANONICAL_MANAGED_PYTHON}"),
        "python note",
    );
}

/// The preview says it prepared no Python, and the state it left agrees. The
/// claim and the filesystem are checked together: the note alone would pass
/// with the bug present, and so would the empty folders alone if the preview
/// had simply stopped before it got to the Python.
#[then("the preview prepared no Python, as it says")]
async fn preview_prepared_no_python(world: &mut E2eWorld) {
    assert_contains(
        world,
        "which this preview did not do",
        "the note about what the preview skipped",
    );
    assert_contains(
        world,
        &format!(
            "a real install would prepare Python {CANONICAL_MANAGED_PYTHON}. This preview does not."
        ),
        "the progress line about what the preview skipped",
    );
    assert_no_python_prepared(world);
}

/// A command that is not about updates, so the CLI runs its startup update check
/// ahead of it. The check is due: no record of an earlier one exists.
#[when("the user lists the runtimes with the startup update check on")]
async fn list_runtimes_with_startup_update_check_on(world: &mut E2eWorld) {
    assert!(
        std::env::var_os("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK").is_none(),
        "ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK is set in the environment running the suite, \
         which would switch off the check this scenario is about; unset it"
    );
    preview_ok(world, &["runtimes", "list"]).await;
}

#[then("the command succeeds and lists the runtime")]
async fn command_lists_the_planted_runtime(world: &mut E2eWorld) {
    assert_contains(
        world,
        NEXT_GROUPED_FAMILY_RUNTIME_KEY,
        "the planted runtime",
    );
}

/// What the startup check saved, as the CLI wrote it. The record is the evidence
/// that the check ran at all: without it, a scenario about what the check did not
/// do would also pass if the check had stopped before it got that far.
fn startup_check_record_text(world: &E2eWorld) -> String {
    let record = root(world)
        .join(SCRATCH_CACHE_DIR)
        .join("therock")
        .join("startup-update-check.json");
    std::fs::read_to_string(&record).unwrap_or_else(|error| {
        panic!(
            "the startup check left no record at {}: {error}",
            record.display()
        )
    })
}

#[then("the startup update check recorded that it needs uv instead of downloading it")]
async fn startup_check_recorded_it_needs_uv(world: &mut E2eWorld) {
    let text = startup_check_record_text(world);
    assert!(
        text.contains("\"status\": \"error\"") && text.contains("needs uv"),
        "the startup check's record does not say it stopped for want of uv:\n{text}"
    );
}

/// A real `uv` that finds no interpreter for the version it is asked about downloads
/// one, unless it was told not to; the stand-in does the same, so a scenario can
/// tell whether the CLI told it not to.
///
/// Whether it was told not to must come from the CLI alone, so the two variables a
/// runner may export about `uv`'s Pythons are removed: `UV_PYTHON_DOWNLOADS=never`
/// would stop the stand-in's download whatever the CLI did, and a
/// `UV_PYTHON_INSTALL_DIR` would send it to a folder [`no_python_was_downloaded`]
/// does not read. With both gone the stand-in downloads into the CLI's own
/// `<data>/python`.
#[given("the recording uv downloads a Python of its own whenever it is allowed to")]
async fn recording_uv_downloads_python_when_allowed(world: &mut E2eWorld) {
    world.command_env_remove.extend([
        rocm_core::uv::UV_PYTHON_DOWNLOADS_ENV,
        rocm_core::uv::UV_PYTHON_INSTALL_DIR_ENV,
    ]);
    world
        .command_env
        .push(("FAKE_UV_COMPILE_DOWNLOADS_PYTHON", "1".into()));
}

/// The folder `uv` keeps its Pythons in holds none: it is absent or empty. The log of
/// the recording `uv` shows it was used, and the record shows the check reached a
/// verdict, so an empty folder is not just a check that stopped early.
#[then("no Python was downloaded")]
async fn no_python_was_downloaded(world: &mut E2eWorld) {
    let python_dir = world.app_paths().data_dir.join("python");
    let entries: Vec<_> = std::fs::read_dir(&python_dir)
        .map(|dir| dir.flatten().map(|entry| entry.path()).collect())
        .unwrap_or_default();
    assert!(
        entries.is_empty(),
        "uv downloaded a Python into {}: {entries:?}",
        python_dir.display()
    );
}

#[then("nothing was downloaded or prepared")]
async fn nothing_was_downloaded_or_prepared(world: &mut E2eWorld) {
    assert_no_python_prepared(world);
}

/// The other polarity of the step above: with a `uv` there, the check ran it, once
/// and for `uv pip compile` only, and recorded the verdict that the runtime is
/// behind the index, not a stop for want of `uv`. The log shows `uv` was used and
/// the record shows the check went on to a verdict, so neither alone could pass
/// for a check that skipped the step or one that failed after it.
#[then(
    "the startup update check recorded that the runtime is behind the index, using the uv that was present"
)]
async fn startup_check_used_the_present_uv(world: &mut E2eWorld) {
    assert_uv_ran_compile_once(world, "the startup update check");
    let text = startup_check_record_text(world);
    let record: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("the startup check's record is not JSON: {error}\n{text}"));
    assert_eq!(
        record["status"], "update_available",
        "the check did not reach the verdict that the runtime is behind the index:\n{text}"
    );
}

/// The state half of the claim: the recording `uv` was never run (the evidence
/// that nothing was prepared), no managed tools folder, no saved configuration,
/// and, as a backstop only, no tool archive in the scenario's cache. It holds for
/// both layouts, because a preview never fetches `uv`: the canonical layout needs
/// none, and the ROCm 10 layout runs one only when it is already present (see
/// runtime-27 and runtime-28). A scenario that gives the preview a `uv` and expects
/// it to run must not call this.
fn assert_no_python_prepared(world: &E2eWorld) {
    let paths = world.app_paths();
    let scenario_root = root(world).to_path_buf();
    let uv_log = scenario_root.join(UV_INVOCATION_LOG);
    assert!(
        !uv_log.exists(),
        "the preview ran uv, which it says it did not:\n{}",
        std::fs::read_to_string(&uv_log).unwrap_or_default()
    );
    let tools = rocm_core::managed_tools_dir(&paths.data_dir);
    assert!(
        !tools.exists(),
        "the preview created the managed tools folder {}, which would hold a managed uv and Python",
        tools.display()
    );
    // A backstop, not the detector. `ROCM_CLI_UV_BINARY` makes `ensure_uv_binary`
    // return the recording `uv` before any download could begin, so this folder
    // stays empty even if the preview did go on to prepare a Python; the `uv`
    // log above is what shows that. It is the scenario's own cache folder (see
    // the Given), not `paths.cache_dir`, which is the shared one where a run's
    // leftovers would already be.
    let cache_tools = scenario_root.join(SCRATCH_CACHE_DIR).join("tools");
    assert!(
        !cache_tools.exists(),
        "the preview downloaded a tool archive into {}",
        cache_tools.display()
    );
    let config = paths.config_path();
    assert!(
        !config.exists(),
        "the preview saved a configuration at {}, which would record a managed Python: {}",
        config.display(),
        std::fs::read_to_string(&config).unwrap_or_default()
    );
}

/// What the `--dry-run` help and README promise beyond Python and `uv`: no
/// runtime is added. A real install leaves a manifest in the runtimes folder's
/// registry and, unless `--prefix` points it elsewhere (none of the scenarios
/// using this step passes it), its install root under that folder (the plan's
/// `manifest:` and `target:` lines); the preview creates the folder empty but
/// no file inside it.
#[then("the preview installed no runtime")]
async fn preview_installed_no_runtime(world: &mut E2eWorld) {
    assert_no_runtime_files(world);
}

fn assert_no_runtime_files(world: &E2eWorld) {
    let runtimes = world.app_paths().data_dir.join("runtimes");
    let files = e2e_cucumber::tree_files::files_under(&runtimes);
    assert!(
        files.is_empty(),
        "the command added files to {}, which a runtime install would: {files:?}",
        runtimes.display()
    );
}

/// Plants an interpreter on the empty `PATH` folder that cannot serve the
/// install: `fake-python` answers the wheel-tag probe with `{}`, which is not
/// the tag the layout needs, so the search finds a Python and rejects it.
#[given("the only Python on the host's path is not usable")]
async fn only_unusable_python_on_path(world: &mut E2eWorld) {
    let python = root(world).join("no-python-on-path").join("python3");
    crate::install_fixture_binary("fake-python", &python);
}

#[given("managed Python bootstrap is disabled")]
async fn managed_python_bootstrap_disabled(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP", "1".into()));
}

/// The refusal is the whole story: the output states the finding about the
/// `PATH` Python and the policy refusal, and no line says what a real install
/// would go on to do, since it would do nothing.
#[then("the preview is refused because managed Python is disabled, without a promise")]
async fn preview_refused_for_disabled_bootstrap(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert!(
        stderr.contains("managed Python bootstrap is disabled"),
        "expected the policy refusal:\n{stderr}"
    );
    let out = stdout(world);
    assert!(
        out.contains("Python from PATH is not usable for this ROCm install (cp312 is required).\n"),
        "expected the finding about the PATH Python:\n{out}"
    );
    for promise in [
        "a real install would",
        "ROCm CLI will prepare",
        "sdk install",
    ] {
        assert!(
            !out.contains(promise),
            "the output promised {promise:?} before refusing:\n{out}"
        );
    }
    assert_no_python_prepared(world);
}

#[given("the managed Python version is overridden to 3.13")]
async fn managed_python_version_overridden(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_MANAGED_PYTHON_VERSION", "3.13".into()));
}

#[when(
    "the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release"
)]
async fn try_preview_earlier_release_wheel_install(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            CURRENT_ROCM_VERSION,
            "--dry-run",
        ],
    )
    .await;
}

/// The refusal names the version and the tag rule, as a real install would
/// meet it, and the state agrees that nothing was prepared on the way to it.
#[then("the preview is refused because the install would refuse that Python")]
async fn preview_refused_for_python_version(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    for needle in [
        "would prepare managed Python 3.13",
        "Python wheel tag cp313 is not supported",
        "cp312 is required",
    ] {
        assert!(
            stderr.contains(needle),
            "expected {needle:?} in the refusal:\n{stderr}"
        );
    }
    // The progress lines must not promise what the refusal then takes back: the
    // output holds no "would prepare Python 3.13" and no plan.
    let out = stdout(world);
    assert!(
        out.contains("Checking Python for the ROCm install.\n"),
        "expected the neutral Python check line:\n{out}"
    );
    for promise in [
        "would prepare Python 3.13",
        "ROCm CLI will prepare",
        "sdk install",
    ] {
        assert!(
            !out.contains(promise),
            "the output promised {promise:?} before refusing:\n{out}"
        );
    }
    assert_no_python_prepared(world);
}

/// The four pins `uv pip compile` would print for the ROCm 10 fixture, one
/// `name==version` per line, which the CLI reads back as the chosen stack.
#[given("the recording uv answers uv pip compile with the ROCm 10 fixture's versions")]
async fn recording_uv_answers_compile(world: &mut E2eWorld) {
    let pins = [
        ("rocm", NEXT_ROCM_VERSION),
        ("torch", NEXT_TORCH_VERSION),
        ("torchvision", NEXT_TORCHVISION_VERSION),
        ("torchaudio", NEXT_TORCHAUDIO_VERSION),
    ]
    .map(|(name, version)| format!("{name}=={version}"))
    .join("\n");
    world.command_env.push(("FAKE_UV_STDOUT", pins.into()));
    // The CLI pipes the requirements into `uv pip compile -`; see the stand-in.
    world.command_env.push(("FAKE_UV_DRAIN_STDIN", "1".into()));
}

/// A `uv` that is present is still used: it ran `uv pip compile`, once and for
/// nothing else, and the preview did not report the step as skipped. The log is
/// the evidence, since the plan's versions alone could not tell a compile from a
/// guess.
#[then("the preview resolved the versions with the uv that was present")]
async fn preview_resolved_with_present_uv(world: &mut E2eWorld) {
    assert_uv_ran_compile_once(world, "the preview");
    let out = stdout(world);
    for unresolved in ["resolution_note:", "not resolved by this preview"] {
        assert!(
            !out.contains(unresolved),
            "the preview ran uv but reported the step as skipped ({unresolved:?}):\n{out}"
        );
    }
}

/// The recording `uv` ran once, for `uv pip compile` and nothing else; `what` is
/// the command that was expected to run it, for the failure message.
fn assert_uv_ran_compile_once(world: &E2eWorld, what: &str) {
    let log_path = root(world).join(UV_INVOCATION_LOG);
    let log = std::fs::read_to_string(&log_path).unwrap_or_else(|error| {
        panic!(
            "the recording uv has no log at {}, so {what} never ran it: {error}",
            log_path.display()
        )
    });
    let runs: Vec<&str> = log.lines().collect();
    assert!(
        matches!(runs.as_slice(), [run] if run.starts_with("pip compile ")),
        "{what} should run uv once, for `uv pip compile`, and for nothing else:\n{log}"
    );
}

/// What a preview of the ROCm 10 layout says when no `uv` is there to run, and the
/// state it left. The claim and the filesystem are checked together: the note alone
/// would pass with a preview that also downloaded `uv`, and the empty folders alone
/// would pass if the preview had stopped before it got to the question.
#[then("the preview says it did not resolve the ROCm 10 package versions, as it says")]
async fn preview_did_not_resolve_without_uv(world: &mut E2eWorld) {
    assert_contains(
        world,
        "No uv is installed; a real install would fetch it and resolve the torch and torchvision \
         versions with `uv pip compile`. This preview does not.",
        "the progress line about what the preview skipped",
    );
    assert_contains(
        world,
        "resolution_note: no uv is installed, so a real install would fetch it and run `uv pip \
         compile` to choose the torch and torchvision versions and to check that the published \
         packages install together, which this preview did not do",
        "the note about what the preview skipped",
    );
    // Everything made from the versions `uv` would choose is marked, not guessed.
    for key in [
        "target",
        "runtime_key",
        "package_specs",
        "command",
        "manifest",
    ] {
        assert_contains(
            world,
            &format!("\n  {key}: not resolved by this preview\n"),
            "a line made from the unchosen versions",
        );
    }
    // What needs no `uv` is still printed, from the same decisions a real install
    // takes: the exact device payload, the requirements `uv` would be asked about,
    // and the pinned torchaudio.
    assert_contains(
        world,
        &format!("device_target: {RAW_ARCH}"),
        "the device target",
    );
    assert_version_resolution_extras(world, false);
    assert_contains(
        world,
        &format!("selected_rocm_version: {NEXT_ROCM_VERSION}"),
        "the ROCm version",
    );
    assert_contains(
        world,
        &format!("torchaudio_selection: torchaudio {NEXT_TORCHAUDIO_VERSION}, "),
        "the torchaudio pin",
    );
    for chosen_by_uv in [NEXT_TORCH_VERSION, NEXT_TORCHVISION_VERSION] {
        assert!(
            !stdout(world).contains(chosen_by_uv),
            "the preview named {chosen_by_uv}, which only `uv pip compile` could have chosen:\n{}",
            stdout(world)
        );
    }
    assert_no_python_prepared(world);
}

#[then("the preview resolves the canonical release pip index")]
async fn preview_resolves_canonical_pip_index(world: &mut E2eWorld) {
    let base = current_pip_base(world);
    assert_contains(
        world,
        &format!("canonical_source: {base}"),
        "canonical source",
    );
    assert_contains(world, &format!("index_url: {base}"), "resolved index");
    assert_contains(
        world,
        &format!("latest_compatible_version: {CURRENT_ROCM_VERSION}"),
        "resolved canonical version",
    );
}

#[then("the preview reports the canonical multi-arch source layout generation")]
async fn preview_reports_canonical_generation(world: &mut E2eWorld) {
    assert_contains(
        world,
        "source_layout_generation: multi-arch-v2",
        "canonical layout generation",
    );
}

#[then("the preview never mentions the ROCm 10 pip index")]
async fn preview_never_mentions_next_index(world: &mut E2eWorld) {
    let next = next_pip_base(world);
    assert!(
        !stdout(world).contains(&next),
        "a release install pinned to an earlier ROCm 7 release reached the ROCm 10 index {next}:\n{}",
        stdout(world)
    );
    assert!(
        !stdout(world).contains("next-v1"),
        "a release install pinned to an earlier ROCm 7 release selected the next source layout:\n{}",
        stdout(world)
    );
}

#[then("the preview never mentions the canonical release pip index")]
async fn preview_never_mentions_canonical_index(world: &mut E2eWorld) {
    let canonical = current_pip_base(world);
    assert!(
        !stdout(world).contains(&canonical),
        "an unpinned release install read the earlier release stream {canonical}:\n{}",
        stdout(world)
    );
    assert!(
        !stdout(world).contains("multi-arch-v2"),
        "an unpinned release install selected the earlier source layout:\n{}",
        stdout(world)
    );
}

#[then("the preview resolves the ROCm 10 pip index")]
async fn preview_resolves_next_pip_index(world: &mut E2eWorld) {
    let base = next_pip_base(world);
    assert_contains(world, &format!("canonical_source: {base}"), "next source");
    assert_contains(world, &format!("index_url: {base}"), "resolved index");
    assert_contains(
        world,
        &format!("latest_compatible_version: {NEXT_ROCM_VERSION}"),
        "resolved next version",
    );
}

#[then("the preview resolves the default ROCm 10 pip index")]
async fn preview_resolves_default_next_pip_index(world: &mut E2eWorld) {
    assert_contains(
        world,
        &format!("canonical_source: {DEFAULT_NEXT_RELEASE_PIP_BASE}"),
        "default next source",
    );
    assert_contains(
        world,
        &format!("index_url: {DEFAULT_NEXT_RELEASE_PIP_BASE}"),
        "default resolved index",
    );
}

#[then("the preview never mentions the untrusted ROCm 10 pip index")]
async fn preview_never_mentions_untrusted_next_index(world: &mut E2eWorld) {
    let untrusted = server_base(world);
    assert!(
        !stdout(world).contains(&untrusted),
        "an override without explicit trust redirected the install to {untrusted}:\n{}",
        stdout(world)
    );
}

#[then("the preview reports the next source layout generation")]
async fn preview_reports_next_generation(world: &mut E2eWorld) {
    assert_contains(
        world,
        "source_layout_generation: next-v1",
        "next layout generation",
    );
}

#[then("the preview requests the gfx1200 device extras")]
async fn preview_requests_device_extras(world: &mut E2eWorld) {
    // The exact line, not four substring checks: the value of this assertion is
    // that the install would request one exact device payload for rocm, torch
    // and torchvision and none for torchaudio, which only the whole spec list
    // shows. A group-bucket or `device-all` regression still matches any subset.
    let expected = format!(
        "package_specs: rocm[libraries,device-{RAW_ARCH}]=={NEXT_ROCM_VERSION} \
         torch[device-{RAW_ARCH}]=={NEXT_TORCH_VERSION} \
         torchvision[device-{RAW_ARCH}]=={NEXT_TORCHVISION_VERSION} \
         torchaudio=={NEXT_TORCHAUDIO_VERSION}"
    );
    assert_contains(world, &expected, "device extras");
    assert_version_resolution_extras(world, false);
    assert_contains(
        world,
        &format!("device_target: {RAW_ARCH}"),
        "device target",
    );
}

/// What version resolution asked `uv pip compile` for, as opposed to what the
/// install plan says it will install.
///
/// These are produced by two different code paths from one `include_devel`, and
/// only this assertion covers the first. `package_specs` alone passed while the
/// requirements handed to `uv` were hardcoded to `rocm[libraries,devel,...]`,
/// which constrained the chosen versions by a toolchain a default install never
/// asked for.
fn assert_version_resolution_extras(world: &mut E2eWorld, include_devel: bool) {
    let extras = if include_devel {
        "libraries,devel"
    } else {
        "libraries"
    };
    let expected = format!(
        "version_resolution_specs: rocm[{extras},device-{RAW_ARCH}]=={NEXT_ROCM_VERSION} \
         torch[device-{RAW_ARCH}]==2.12.* torchvision[device-{RAW_ARCH}]==0.27.* \
         torchaudio=={NEXT_TORCHAUDIO_VERSION}"
    );
    assert_contains(world, &expected, "version resolution extras");
}

#[then("every package in the preview is built for ROCm 10.0.0")]
async fn preview_installs_one_rocm_build(world: &mut E2eWorld) {
    // The whole line: one package from the newer build is the regression, and
    // which package drifts depends on whose metadata fails to name its build.
    // torchaudio is the build's newest rebuild, not its original release.
    let expected = format!(
        "package_specs: rocm[libraries,device-{RAW_ARCH}]=={NEXT_ROCM_VERSION} \
         torch[device-{RAW_ARCH}]=={NEXT_TORCH_VERSION} \
         torchvision[device-{RAW_ARCH}]=={NEXT_TORCHVISION_VERSION} \
         torchaudio=={NEXT_TORCHAUDIO_REBUILD_VERSION}"
    );
    assert_contains(world, &expected, "single ROCm build");
}

/// The `torchaudio_selection:` line, which must name the very torchaudio the
/// `package_specs:` line installs: the two are asserted together so a note that
/// describes one build while the plan installs another fails here.
fn assert_torchaudio_selection(world: &E2eWorld, torchaudio: &str, description: &str) {
    assert_contains(
        world,
        &format!("torchaudio=={torchaudio}"),
        "torchaudio in the install plan",
    );
    assert_contains(
        world,
        &format!("torchaudio_selection: torchaudio {torchaudio}, {description}"),
        "torchaudio selection note",
    );
}

#[then(
    "the preview says its torchaudio is the newest build for ROCm 10.0.0 and not hardware-verified"
)]
async fn preview_notes_unverified_torchaudio(world: &mut E2eWorld) {
    // ROCm 10.0 has no verified torchaudio recorded, so the newest build is
    // pinned and the plan says that is all it is.
    assert_torchaudio_selection(
        world,
        NEXT_TORCHAUDIO_REBUILD_VERSION,
        &format!(
            "the newest build published for ROCm {NEXT_ROCM_VERSION}; it is not hardware-verified, \
             because no torchaudio release is recorded as verified for this ROCm line"
        ),
    );
}

#[then(
    "the preview installs the hardware-verified torchaudio for ROCm 10.1.0, not the newer rebuild"
)]
async fn preview_installs_verified_torchaudio(world: &mut E2eWorld) {
    let expected = format!(
        "package_specs: rocm[libraries,device-{RAW_ARCH}]=={NEWER_NEXT_ROCM_VERSION} \
         torch[device-{RAW_ARCH}]=={NEWER_NEXT_TORCH_VERSION} \
         torchvision[device-{RAW_ARCH}]=={NEWER_NEXT_TORCHVISION_VERSION} \
         torchaudio=={NEWER_NEXT_TORCHAUDIO_VERIFIED_VERSION}"
    );
    assert_contains(world, &expected, "verified torchaudio plan");
    assert_torchaudio_selection(
        world,
        NEWER_NEXT_TORCHAUDIO_VERIFIED_VERSION,
        &format!("the build verified on hardware for ROCm {NEWER_NEXT_ROCM_VERSION}"),
    );
    // Recency picked the newer rebuild before; it must appear nowhere now.
    assert!(
        !stdout(world).contains(NEWER_NEXT_TORCHAUDIO_NEWEST_VERSION)
            && !stdout(world).contains("not hardware-verified"),
        "the preview still names the newer rebuild or an unverified note:\n{}",
        stdout(world)
    );
}

#[then("the preview resolves the ROCm 10 tarball catalog")]
async fn preview_resolves_next_tarball_catalog(world: &mut E2eWorld) {
    let base = next_tarball_base(world);
    assert_contains(
        world,
        &format!("canonical_source: {base}"),
        "next tarball catalog",
    );
    assert_contains(
        world,
        &format!("tarball_url: {base}{NEXT_REAL_TARBALL}"),
        "selected artifact url",
    );
}

#[then("the preview resolves the ROCm 10 tarball catalog behind the proxy")]
async fn preview_resolves_next_tarball_catalog_behind_proxy(world: &mut E2eWorld) {
    let base = proxied_next_tarball_base();
    assert_contains(
        world,
        &format!("canonical_source: {base}"),
        "next tarball catalog",
    );
    assert_contains(
        world,
        &format!("tarball_url: {base}{NEXT_REAL_TARBALL}"),
        "selected artifact url",
    );
}

#[then("the preview selects the real tarball artifact")]
async fn preview_selects_real_tarball(world: &mut E2eWorld) {
    assert_contains(
        world,
        &format!("tarball: {NEXT_REAL_TARBALL}"),
        "selected artifact",
    );
    assert_contains(
        world,
        &format!("latest_version: {NEXT_ROCM_VERSION}"),
        "selected artifact version",
    );
}

#[then("the preview does not select the tests artifact")]
async fn preview_does_not_select_tests_tarball(world: &mut E2eWorld) {
    assert!(
        !stdout(world).contains(NEXT_TESTS_TARBALL),
        "the preview selected the non-release tests sibling:\n{}",
        stdout(world)
    );
}

#[then("the install fails")]
async fn install_fails(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no recorded exit code");
    assert!(
        rc != 0,
        "expected a refusal, but the install succeeded:\n{}",
        stdout(world)
    );
}

#[then(
    "the failure says no torchaudio for ROCm 10.0.0 is published for this platform, without falling back to another"
)]
async fn failure_names_the_missing_torchaudio_build(world: &mut E2eWorld) {
    let reported = format!(
        "{}\n{}",
        stdout(world),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    // This sentence is only produced where the torchaudio pin is chosen, before
    // `uv` runs, so it places the failure there rather than at any later check.
    assert!(
        reported.contains(&format!(
            "no torchaudio built for ROCm {NEXT_ROCM_VERSION} is published for this Python and platform"
        )),
        "the refusal did not name the missing torchaudio build:\n{reported}"
    );
    // The sentence above is what tells the pin refused; these are a second,
    // cheaper guard. The refusal names no version, so neither fallback build —
    // the pinned ROCm build's wheel for another platform, or the newer ROCm
    // build's — can appear unless the pin error was swallowed and resolution
    // carried on with one of them.
    for fallback in
        std::iter::once(NEXT_TORCHAUDIO_FOREIGN_WHEEL_VERSION).chain(NEWER_NEXT_TORCHAUDIO_VERSIONS)
    {
        assert!(
            !reported.contains(fallback),
            "resolution continued with torchaudio {fallback}:\n{reported}"
        );
    }
    // Likewise for a swallowed error: no install plan was printed.
    assert!(
        !reported.contains("package_specs:"),
        "the refusal still printed an install plan:\n{reported}"
    );
}

#[then("the failure asks for an exact GPU arch and names --family gfx1200")]
async fn failure_names_the_exact_arch_flag(world: &mut E2eWorld) {
    // Both streams: what matters is that the user is told how to fix it, not
    // which file descriptor carried the sentence.
    let reported = format!(
        "{}\n{}",
        stdout(world),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    assert!(
        reported.contains("requires an exact GPU arch"),
        "the refusal did not say an exact arch is required:\n{reported}"
    );
    assert!(
        reported.contains(&format!("--family {RAW_ARCH}")),
        "the refusal did not name the flag that fixes it:\n{reported}"
    );
}

/// The default (un-overridden) ROCm 10 preview pip index base. Matches
/// `THEROCK_NEXT_PIP_INDEX_BASE` in `apps/rocm/src/therock/source.rs`.
const DEFAULT_NEXT_RELEASE_PIP_BASE: &str = "https://stable.repo.amd.com/rocm/whl-next";

/// The newest `rocm` version the live ROCm 10 preview source actually
/// publishes right now, discovered at run time rather than hardcoded: the
/// preview source is a moving target, and a version this scenario doesn't
/// control would go stale the moment a newer one is published.
async fn discover_latest_next_rocm_version() -> String {
    let url = format!("{DEFAULT_NEXT_RELEASE_PIP_BASE}/rocm/");
    let html = reqwest::get(&url)
        .await
        .unwrap_or_else(|error| {
            panic!("failed to fetch the ROCm 10 preview pip index at {url}: {error}")
        })
        .text()
        .await
        .unwrap_or_else(|error| {
            panic!("failed to read the ROCm 10 preview pip index body from {url}: {error}")
        });
    let mut versions = Vec::new();
    let marker = "rocm-";
    let mut rest = html.as_str();
    while let Some(start) = rest.find(marker) {
        let after = &rest[start + marker.len()..];
        // The `rocm` aggregate meta-package publishes as an sdist (`.tar.gz`),
        // not a wheel (confirmed live) — check both suffixes, whichever comes
        // first, same as the CLI's own `parse_simple_index_version_candidate`.
        let end = match (after.find(".tar.gz"), after.find(".whl")) {
            (Some(tar), Some(whl)) => Some(tar.min(whl)),
            (Some(tar), None) => Some(tar),
            (None, Some(whl)) => Some(whl),
            (None, None) => None,
        };
        let Some(end) = end else {
            // No recognized suffix after this "rocm-": advance past just the
            // marker itself (not the whole rest of the page) so the next
            // search still finds a later real "rocm-" occurrence instead of
            // skipping the page outright.
            rest = &after[1.min(after.len())..];
            continue;
        };
        // A wheel's stem is `rocm-<version>-<python tag>-...`; only the sdist
        // form's `end` names the version directly, so drop anything past the
        // first remaining `-` for the wheel case.
        let candidate = &after[..end];
        let version = candidate.split('-').next().unwrap_or(candidate);
        versions.push(version.to_owned());
        rest = &after[end..];
    }
    versions.sort_by(|left, right| compare_dotted_versions(left, right));
    versions
        .into_iter()
        .next_back()
        .unwrap_or_else(|| panic!("no `rocm-*` package versions were found at {url}:\n{html}"))
}

/// Loose dotted-version comparison good enough to pick "the newest" out of a
/// live index: numeric components first, falling back to plain string order
/// for anything a simple `x.y.z` split doesn't cover (e.g. a `+local` suffix).
fn compare_dotted_versions(left: &str, right: &str) -> std::cmp::Ordering {
    fn numeric_prefix(value: &str) -> Vec<u64> {
        value
            .split(['.', '+'])
            .map_while(|part| part.parse().ok())
            .collect()
    }
    numeric_prefix(left)
        .cmp(&numeric_prefix(right))
        .then_with(|| left.cmp(right))
}

#[when("the user installs the SDK from the ROCm 10 preview source with no family override")]
async fn user_installs_sdk_from_next_source_auto_detected(world: &mut E2eWorld) {
    let version = discover_latest_next_rocm_version().await;
    // No `--family`: this is the whole point of the scenario. `resolve_family`
    // falls back to `detect_host_gfx_target()` when nothing overrides it, so
    // the runner's real GPU is what picks the exact arch the next layout needs.
    let args = [
        "install",
        "sdk",
        "--channel",
        "release",
        "--format",
        "wheel",
        "--version",
        &version,
        // The Thens read what the install resolved (the source's layout generation,
        // the device target, the interpreter), which only `--verbose` prints.
        "--verbose",
    ];
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(world, &args).await;
    assert!(
        rc == 0,
        "{}",
        cli_failure_report(&args, rc, &stdout, &stderr)
    );
    world.cli_output = Some(stdout);
}

#[then("the install used the ROCm 10 preview source")]
async fn assert_install_used_next_source(world: &mut E2eWorld) {
    assert_contains(
        world,
        "source_layout_generation: next-v1",
        "next layout generation",
    );
    assert_contains(
        world,
        &format!("canonical_source: {DEFAULT_NEXT_RELEASE_PIP_BASE}"),
        "live next source",
    );
}

#[then("the install requested the device extras for this host's detected GPU")]
async fn assert_install_used_detected_device_target(world: &mut E2eWorld) {
    let (examine_stdout, _, _) = crate::run_rocm(world, &["examine", "--verbose"]);
    let detected = examine_stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("detected_gfx_target: "))
        .unwrap_or_else(|| {
            panic!("host reported no detected_gfx_target, so auto-detection had nothing to sniff:\n{examine_stdout}")
        });
    assert_contains(
        world,
        &format!("device_target: {detected}"),
        "install did not target this host's auto-detected GPU",
    );
}

#[then("the ROCm 10 runtime passes SDK and Torch GPU probes")]
async fn assert_next_runtime_passes_sdk_and_gpu_probes(world: &mut E2eWorld) {
    let install_output = stdout(world);
    for field in ["rocm_sdk_version:", "rocm_sdk_root:", "rocm_sdk_bin:"] {
        assert!(
            install_output
                .lines()
                .any(|line| line.trim().starts_with(field)),
            "live install did not report {field}\n{install_output}"
        );
    }
    let python = install_output
        .lines()
        .find_map(|line| line.trim().strip_prefix("python_executable: "))
        .expect("live install did not report its managed Python executable");
    let script = r#"
import json
import rocm_sdk
rocm_sdk.initialize_process()
import torch
assert torch.cuda.is_available(), "torch reports no usable AMD GPU"
assert torch.cuda.device_count() > 0, "torch reports zero AMD GPUs"
probe = torch.ones(1, device="cuda")
probe.add_(1)
torch.cuda.synchronize()
print(json.dumps({"rocm_sdk": rocm_sdk.__version__, "torch": torch.__version__, "hip": torch.version.hip, "devices": torch.cuda.device_count()}))
"#;
    let result = std::process::Command::new(python)
        .args(["-c", script])
        .output()
        .unwrap_or_else(|error| {
            panic!("failed to launch managed ROCm 10 and newer Python {python}: {error}")
        });
    assert!(
        result.status.success(),
        "managed ROCm 10 and newer SDK/Torch GPU probe failed (status {}):\nstdout:\n{}\nstderr:\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[then("the ROCm 10 runtime provisioned a cp314 Python interpreter")]
async fn assert_next_runtime_provisioned_cp314(world: &mut E2eWorld) {
    let install_output = stdout(world);
    let python = install_output
        .lines()
        .find_map(|line| line.trim().strip_prefix("python_executable: "))
        .expect("live install did not report its managed Python executable");
    let result = std::process::Command::new(python)
        .args([
            "-c",
            "import sys; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')",
        ])
        .output()
        .unwrap_or_else(|error| panic!("failed to launch managed Python {python}: {error}"));
    assert!(result.status.success(), "failed to read {python}'s tag");
    let tag = String::from_utf8_lossy(&result.stdout).trim().to_owned();
    assert_eq!(
        tag, "cp314",
        "ROCm 10.x's vLLM/flash-attn/amd-aiter wheels are cp314-only, but the runtime \
         provisioned {python} as {tag}"
    );
}

#[when("the user reinstalls vllm")]
async fn user_reinstalls_vllm(world: &mut E2eWorld) {
    // `--reinstall` so the adapter's ROCm 10.x discovery route (dry-run
    // resolve, then reinstall pinned to what that reported) runs even though
    // the SDK install above may already have installed vLLM once.
    let args = ["engines", "install", "vllm", "--reinstall", "--yes"];
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(world, &args).await;
    assert!(
        rc == 0,
        "{}",
        cli_failure_report(&args, rc, &stdout, &stderr)
    );
    world.cli_output = Some(stdout);
}

#[then("the install reports the vLLM ROCm 10.x discovery pins")]
async fn assert_vllm_rocm10_discovery_pins(world: &mut E2eWorld) {
    let install_output = stdout(world);
    assert!(
        install_output.contains("vLLM ROCm 10.x discovery pinned:"),
        "vLLM install against a live ROCm 10.x runtime did not report discovery pins:\n{install_output}"
    );
}

#[given("a release tarball catalog whose newest ROCm is older than the host's")]
async fn release_tarball_catalog_only(world: &mut E2eWorld) {
    let served = root(world).join("therock-release-tarball-fixture");
    write_fixture(
        &served.join("tarball").join("next").join("index.html"),
        &tarball_index_html(&[(NEXT_REAL_TARBALL, 1_787_000_000.0)]),
    );
    world.artifact_server = Some(LoopbackServer::start(&served));
    allow_base_overrides(world);
    let base = server_base(world);
    world.command_env.push((
        "ROCM_CLI_THEROCK_NEXT_TARBALL_BASE",
        format!("{base}/tarball/next/").into(),
    ));
}

#[given("a machine whose own ROCm install reports a newer version with a packaging build number")]
async fn host_rocm_newer_with_build_number(world: &mut E2eWorld) {
    world.plant_unmanaged_rocm_reporting(HOST_ROCM_NEWER_WITH_BUILD_NUMBER);
}

#[given("a machine whose own ROCm install reports a version with an unreadable build suffix")]
async fn host_rocm_with_unreadable_suffix(world: &mut E2eWorld) {
    world.plant_unmanaged_rocm_reporting(HOST_ROCM_WITH_UNREADABLE_SUFFIX);
}

#[when("the user previews a tarball SDK install")]
async fn preview_unpinned_tarball_install(world: &mut E2eWorld) {
    // No `--version`: an unpinned release install reaches the newest layout's
    // catalog, which the given-step populated with `NEXT_REAL_TARBALL` alone.
    // `--family` keeps the preview off host GPU detection.
    preview_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "tarball",
            "--family",
            RAW_ARCH,
            "--dry-run",
        ],
    )
    .await;
}

#[then("the preview selects the newest SDK in the catalog")]
async fn preview_selects_catalog_newest(world: &mut E2eWorld) {
    assert_contains(
        world,
        &format!("tarball: {NEXT_REAL_TARBALL}"),
        "selected artifact",
    );
    assert_contains(
        world,
        &format!("latest_version: {NEXT_TARBALL_VERSION}"),
        "selected artifact version",
    );
}

#[then("the preview explains that the host's newer ROCm is passed over for the selected SDK")]
async fn preview_explains_host_newer(world: &mut E2eWorld) {
    // The note claims the catalog's version "is selected", so assert the
    // selection beside it: the claim and the state it describes, together.
    preview_selects_catalog_newest(world).await;
    assert_contains(
        world,
        &format!(
            "version_note: this host reports ROCm {HOST_ROCM_NEWER_WITH_BUILD_NUMBER}, but \
             {NEXT_TARBALL_VERSION} is the newest TheRock ROCm tarball for this GPU family, \
             so it is selected"
        ),
        "host-newer version note",
    );
}

#[then("the preview does not claim the host's ROCm is newer")]
async fn preview_does_not_claim_host_newer(world: &mut E2eWorld) {
    // Absence is only evidence because the sibling scenario shows the same
    // preview printing the note when the host version is readable and newer.
    let preview = stdout(world);
    assert!(
        !preview.contains("version_note:") && !preview.contains("this host reports ROCm"),
        "the preview claimed an unreadable host ROCm version is newer:\n{preview}"
    );
}

/// Both nightly streams on one loopback server: the earlier (canonical) one with
/// its last build, and the newest layout's with a build that has its PyTorch
/// wheels and a newer `rocm` build that does not yet.
#[given(
    "an earlier nightly pip index fixture and a newest-layout nightly pip index fixture whose newest build has no PyTorch wheels yet"
)]
async fn nightly_pip_index_fixtures(world: &mut E2eWorld) {
    let served = root(world).join("therock-pip-fixtures");
    write_pip_index(
        &served.join("nightly-earlier"),
        [
            ("rocm", EARLIER_NIGHTLY_ROCM_VERSION),
            ("torch", EARLIER_NIGHTLY_TORCH_VERSION),
            ("torchvision", EARLIER_NIGHTLY_TORCHVISION_VERSION),
            ("torchaudio", EARLIER_NIGHTLY_TORCHAUDIO_VERSION),
        ],
    );
    let next = served.join("nightly-next");
    write_fixture(&next.join("index.html"), &aggregate_root_html());
    let rocm = [
        (NEXT_NIGHTLY_ROCM_VERSION, ANY_WHEEL_TAG, Vec::new()),
        (NEXT_NIGHTLY_UNBUILT_ROCM_VERSION, ANY_WHEEL_TAG, Vec::new()),
    ];
    let torch = [(
        NEXT_NIGHTLY_TORCH_VERSION,
        ANY_WHEEL_TAG,
        vec![format!("rocm=={NEXT_NIGHTLY_ROCM_VERSION}")],
    )];
    let torchvision = [(
        NEXT_NIGHTLY_TORCHVISION_VERSION,
        ANY_WHEEL_TAG,
        vec![format!("torch=={NEXT_NIGHTLY_TORCH_VERSION}")],
    )];
    let torchaudio = [(NEXT_NIGHTLY_TORCHAUDIO_VERSION, ANY_WHEEL_TAG, Vec::new())];
    write_wheel_index_builds(&next.join("rocm"), "rocm", &rocm);
    write_wheel_index_builds(&next.join("torch"), "torch", &torch);
    write_wheel_index_builds(&next.join("torchvision"), "torchvision", &torchvision);
    write_wheel_index_builds(&next.join("torchaudio"), "torchaudio", &torchaudio);
    world.artifact_server = Some(LoopbackServer::start(&served));
    arm_nightly_fixture_env(world);
}

/// Points the next CLI call at the running nightly fixtures; see
/// [`arm_pip_fixture_env`] for why a second call has to arm it again.
fn arm_nightly_fixture_env(world: &mut E2eWorld) {
    allow_base_overrides(world);
    let base = server_base(world);
    world.command_env.push((
        "ROCM_CLI_THEROCK_NIGHTLY_PIP_BASE",
        format!("{base}/nightly-earlier").into(),
    ));
    world.command_env.push((
        "ROCM_CLI_THEROCK_NEXT_NIGHTLY_PIP_BASE",
        format!("{base}/nightly-next").into(),
    ));
}

/// A tarball catalog can be pinned only in the newest layout, so a nightly pin
/// into the earlier stream is refused. The refusal names the wheel install as
/// the way to still get it, so that command is run.
#[when(
    "the user tries to preview a nightly tarball SDK install for arch gfx1200 pinned to the earlier stream's last build date"
)]
async fn try_preview_earlier_nightly_tarball_install(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "nightly",
            "--format",
            "tarball",
            "--family",
            RAW_ARCH,
            "--build-date",
            "2026-08-22",
            "--dry-run",
        ],
    )
    .await;
}

#[then(
    "the failure names the first build date of the newer layout and points to a wheel install that resolves that earlier nightly"
)]
async fn failure_points_to_a_wheel_install_for_the_earlier_nightly(world: &mut E2eWorld) {
    let reported = format!(
        "{}\n{}",
        stdout(world),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    assert!(
        reported.contains("use `--format wheel`"),
        "the refusal did not point to a wheel install:\n{reported}"
    );
    assert!(
        reported.contains("on or after 2026-08-23"),
        "the refusal did not name the first build date of the newer layout:\n{reported}"
    );
    arm_nightly_fixture_env(world);
    preview_plan(
        world,
        &nightly_wheel_preview_args(&["--build-date", "2026-08-22"]),
    )
    .await;
    assert_contains(
        world,
        &format!("selected_rocm_version: {EARLIER_NIGHTLY_ROCM_VERSION}"),
        "the earlier nightly the refusal points to",
    );
}

fn nightly_wheel_preview_args<'a>(pin: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "install",
        "sdk",
        "--channel",
        "nightly",
        "--format",
        "wheel",
        "--family",
        RAW_ARCH,
    ];
    args.extend_from_slice(pin);
    args.push("--dry-run");
    args
}

#[when("the user previews a nightly wheel SDK install for arch gfx1200 with no version pin")]
async fn preview_unpinned_nightly_wheel_install(world: &mut E2eWorld) {
    preview_ok(world, &nightly_wheel_preview_args(&[])).await;
}

#[when(
    "the user previews a nightly wheel SDK install for arch gfx1200 pinned to the earlier stream's last build date"
)]
async fn preview_earlier_nightly_wheel_install(world: &mut E2eWorld) {
    preview_plan(
        world,
        &nightly_wheel_preview_args(&["--build-date", "2026-08-22"]),
    )
    .await;
}

#[when(
    "the user previews a nightly wheel SDK install for arch gfx1200 pinned to a build date from the newest layout"
)]
async fn preview_next_nightly_wheel_install(world: &mut E2eWorld) {
    preview_ok(
        world,
        &nightly_wheel_preview_args(&["--build-date", "2026-11-10"]),
    )
    .await;
}

fn assert_nightly_preview(world: &E2eWorld, base: &str, version: &str, generation: &str) {
    assert_contains(
        world,
        &format!("canonical_source: {base}"),
        "nightly source",
    );
    assert_contains(
        world,
        &format!("index_url: {base}"),
        "resolved nightly index",
    );
    assert_contains(
        world,
        &format!("selected_rocm_version: {version}"),
        "resolved nightly version",
    );
    assert_contains(
        world,
        &format!("source_layout_generation: {generation}"),
        "nightly layout generation",
    );
}

#[then(
    "the preview resolves the newest layout's nightly pip index at its newest installable build"
)]
async fn preview_resolves_next_nightly_index(world: &mut E2eWorld) {
    let base = format!("{}/nightly-next", server_base(world));
    assert_nightly_preview(world, &base, NEXT_NIGHTLY_ROCM_VERSION, "next-v1");
    // The plan is built from the chosen build, not the newer one that has no
    // PyTorch wheels, so it never names the build it could not install.
    assert!(
        !stdout(world).contains(&format!("=={NEXT_NIGHTLY_UNBUILT_ROCM_VERSION}")),
        "the plan pins the build that has no PyTorch wheels:\n{}",
        stdout(world)
    );
}

#[then(
    "the preview warns that the newest nightly build has no PyTorch wheels and installs the build before it"
)]
async fn preview_warns_newest_nightly_has_no_wheels(world: &mut E2eWorld) {
    assert_contains(
        world,
        &format!(
            "warning: ROCm {NEXT_NIGHTLY_UNBUILT_ROCM_VERSION} is the newest version in this repository but has no installable PyTorch wheels"
        ),
        "no-wheels warning",
    );
}

#[then("the preview resolves the earlier stream's nightly pip index")]
async fn preview_resolves_earlier_nightly_index(world: &mut E2eWorld) {
    let base = format!("{}/nightly-earlier", server_base(world));
    assert_nightly_preview(world, &base, EARLIER_NIGHTLY_ROCM_VERSION, "multi-arch-v2");
    // Both fixtures are served; the pin must not reach the newest layout's.
    let next = format!("{}/nightly-next", server_base(world));
    assert!(
        !stdout(world).contains(&next) && !stdout(world).contains("next-v1"),
        "a pin to the earlier stream's last build date reached the newest layout:\n{}",
        stdout(world)
    );
}

#[then("the preview resolves the newest layout's nightly pip index for that build date")]
async fn preview_resolves_next_nightly_index_for_the_build_date(world: &mut E2eWorld) {
    let base = format!("{}/nightly-next", server_base(world));
    assert_nightly_preview(world, &base, NEXT_NIGHTLY_ROCM_VERSION, "next-v1");
    // Both fixtures are served; the pin must not fall back to the earlier one.
    let earlier = format!("{}/nightly-earlier", server_base(world));
    assert!(
        !stdout(world).contains(&earlier) && !stdout(world).contains("multi-arch-v2"),
        "a pin to a newest-layout build date reached the earlier stream:\n{}",
        stdout(world)
    );
}

/// A `uv` that exits 1 whatever it is asked. It reads standard input to the end first:
/// the CLI writes the requirements to `uv pip compile -` before it reads anything
/// back, so a stand-in that exited early could break that write instead of failing
/// the way a real `uv` does. runtime-40 reuses the step where `uv python install`
/// runs with null standard input (`ensure_managed_python` spawns it that way), so the
/// drain meets the end of input at once and changes nothing there.
#[given("the recording uv fails every command")]
async fn recording_uv_fails_every_command(world: &mut E2eWorld) {
    world.command_env.push(("FAKE_UV_EXIT_CODE", "1".into()));
    world.command_env.push(("FAKE_UV_DRAIN_STDIN", "1".into()));
}

/// The outermost message of the error the CLI printed: `rocm` writes a failure as
/// `Error: <message>` followed by a `Caused by:` section for what is beneath it.
fn error_headline(world: &E2eWorld) -> String {
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    stderr
        .lines()
        .find_map(|line| line.strip_prefix("Error: "))
        .unwrap_or_else(|| panic!("the CLI printed no `Error:` line:\n{stderr}"))
        .to_owned()
}

#[then(
    "the failure opens by saying the Python the SDK runs on could not be prepared, with the uv command beneath it"
)]
async fn failure_opens_with_the_python_step(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let headline = error_headline(world);
    assert!(
        headline.starts_with("Preparing Python ")
            && headline.ends_with(", which the SDK runs on, failed"),
        "the error should open with the step that failed, not the command: {headline:?}\n{stderr}"
    );
    // The command line stays, as the cause under the sentence, for anyone searching for it.
    let command = stderr
        .find("uv python install ")
        .unwrap_or_else(|| panic!("the uv command line is gone from the error:\n{stderr}"));
    let headline_at = stderr
        .find(&headline)
        .unwrap_or_else(|| panic!("the headline {headline:?} is not in the error:\n{stderr}"));
    assert!(
        headline_at < command,
        "the command line should come after the sentence:\n{stderr}"
    );
    assert!(
        stderr[command..].contains("failed with exit status: 1"),
        "the command line should still say how uv failed:\n{stderr}"
    );
}

/// What the headline claims by saying the step failed: no record of a managed
/// Python (the registry entry a successful step writes) and nothing in the runtimes
/// folder.
#[then("no managed Python was recorded and no runtime was installed")]
async fn no_python_recorded_and_no_runtime_installed(world: &mut E2eWorld) {
    let data = crate::e2e::uninstall_steps::data_dir(world);
    let records: Vec<_> = e2e_cucumber::tree_files::files_under(&data)
        .into_iter()
        .filter(|path| path.file_name().is_some_and(|name| name == "python.json"))
        .collect();
    assert!(
        records.is_empty(),
        "a managed Python was recorded although the step failed: {records:?}"
    );
    let runtimes = e2e_cucumber::tree_files::files_under(&data.join("runtimes"));
    assert!(
        runtimes.is_empty(),
        "a runtime was installed although the step failed: {runtimes:?}"
    );
}

/// The first line of the `Caused by:` section, the nearest cause beneath the
/// headline, without its `0: ` index (a lone cause has none).
fn first_cause(world: &E2eWorld) -> String {
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    let mut lines = stderr.lines().skip_while(|line| *line != "Caused by:");
    let cause = lines
        .nth(1)
        .unwrap_or_else(|| panic!("the CLI printed no `Caused by:` section:\n{stderr}"))
        .trim();
    cause.strip_prefix("0: ").unwrap_or(cause).to_owned()
}

#[then(
    "the first cause the failure lists says the package versions for ROCm 10 and newer could not be looked up"
)]
async fn failure_lists_the_lookup_first(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        first_cause(world),
        "Looking up the package versions for ROCm 10 and newer failed",
        "{stderr}"
    );
    assert!(
        stderr.contains("is not jointly installable"),
        "the cause should stay under the sentence:\n{stderr}"
    );
    // "ROCm X" was the code's word for ROCm 10 and newer; no user would type it.
    let reported = format!("{}\n{stderr}", stdout(world));
    assert!(!reported.contains("ROCm X "), "{reported}");
}

#[then("the recording uv was asked to compile the package versions")]
async fn recording_uv_was_asked_to_compile(world: &mut E2eWorld) {
    let log = std::fs::read_to_string(root(world).join(UV_INVOCATION_LOG)).unwrap_or_default();
    assert!(
        log.lines().any(|line| line.starts_with("pip compile ")),
        "uv never ran the compile, so it is not what failed:\nuv log:\n{log}\nstderr:\n{}",
        world.cli_stderr.as_deref().unwrap_or_default()
    );
}

/// A `uv` the network gives no way to trust: the recording `uv` fails every
/// request it makes the way a real one does behind a TLS-inspecting proxy. The
/// three variables that would let it trust the proxy are cleared from the CLI's
/// environment so a runner that sets one cannot change the outcome.
#[given("the network re-signs HTTPS with a certificate uv does not trust")]
async fn network_re_signs_https(world: &mut E2eWorld) {
    world
        .command_env
        .push(("FAKE_UV_UNTRUSTED_CERTIFICATE", "1".into()));
    world
        .command_env_remove
        .extend(["SSL_CERT_FILE", "UV_SYSTEM_CERTS", "UV_NATIVE_TLS"]);
}

const ROCM_10_PREVIEW: [&str; 11] = [
    "install",
    "sdk",
    "--channel",
    "release",
    "--format",
    "wheel",
    "--family",
    RAW_ARCH,
    "--version",
    NEXT_ROCM_VERSION,
    "--dry-run",
];

/// Runs `args` and leaves the scenario's environment in place, which a run
/// otherwise consumes, so the same command can be tried again.
async fn run_keeping_scenario_env(world: &mut E2eWorld, args: &[&str]) -> i32 {
    let saved = world.save_scenario_env();
    let rc = preview(world, args).await;
    world.restore_scenario_env(saved);
    rc
}

fn uv_log(world: &E2eWorld) -> String {
    std::fs::read_to_string(root(world).join(UV_INVOCATION_LOG)).unwrap_or_default()
}

/// The real install runtime-51 and runtime-53 run: the command line of
/// `uninstall_managed_python_steps.rs`'s install step, which keeps no environment.
const EARLIER_RELEASE_INSTALL: [&str; 11] = [
    "install",
    "sdk",
    "--channel",
    "release",
    "--format",
    "wheel",
    "--family",
    RAW_ARCH,
    "--version",
    CURRENT_ROCM_VERSION,
    "--yes",
];

/// The first line of the advice for a `uv` step whose output the CLI did not
/// read, from its owner in `rocm-core`, so the scenarios follow its wording.
fn conditional_hint_opening() -> String {
    rocm_core::conditional_uv_certificate_guidance(false)
        .lines()
        .next()
        .expect("the hint has a first line")
        .to_owned()
}

fn certificate_bundle(world: &E2eWorld) -> std::ffi::OsString {
    let bundle = root(world).join("organization-root.pem");
    write_fixture(
        &bundle,
        "# a bundle uv is told to trust; the recording uv never reads it\n",
    );
    bundle.into_os_string()
}

#[when(
    "the user tries to install a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release, keeping the environment for a second try"
)]
async fn try_install_earlier_release_keeping_env(world: &mut E2eWorld) {
    run_keeping_scenario_env(world, &EARLIER_RELEASE_INSTALL).await;
}

#[when("the user installs again with SSL_CERT_FILE naming a certificate bundle")]
async fn install_again_with_ssl_cert_file(world: &mut E2eWorld) {
    let bundle = certificate_bundle(world);
    world.command_env.push(("SSL_CERT_FILE", bundle));
    run_keeping_scenario_env(world, &EARLIER_RELEASE_INSTALL).await;
}

#[then(
    "the failure says the advice applies if uv's output reports an untrusted certificate, and names SSL_CERT_FILE and UV_SYSTEM_CERTS after what uv failed to do"
)]
async fn failure_names_the_certificate_variables_conditionally(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    let failed = out
        .find("uv python install")
        .unwrap_or_else(|| panic!("the failure does not name the uv step that failed:\n{out}"));
    let opening = conditional_hint_opening();
    let hint = out
        .rfind(&opening)
        .unwrap_or_else(|| panic!("the failure does not carry the conditional advice:\n{out}"));
    assert!(
        hint > failed,
        "the advice is shown before the failure it answers:\n{out}"
    );
    for variable in ["SSL_CERT_FILE", "UV_SYSTEM_CERTS"] {
        let named = out
            .rfind(variable)
            .unwrap_or_else(|| panic!("the failure does not name {variable}:\n{out}"));
        assert!(
            named > hint,
            "{variable} is named before the advice that introduces it:\n{out}"
        );
    }
}

#[then("the failure does not state that uv could not verify a certificate")]
async fn failure_does_not_state_a_certificate_failure(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    let stated = rocm_core::untrusted_certificate_guidance(rocm_core::CertificateClient::Uv, false)
        .lines()
        .next()
        .expect("the guidance has a first line")
        .to_owned();
    let stated = stated
        .split(" A proxy")
        .next()
        .expect("the guidance opening ends before its first sentence break")
        .to_owned();
    assert!(
        !out.contains(&stated),
        "a failure the CLI did not read was reported as a certificate failure:\n{out}"
    );
}

#[then("the failure words its certificate advice as applying only if uv's output reports one")]
async fn failure_words_its_advice_as_conditional(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    assert!(
        out.contains(&conditional_hint_opening()),
        "the failure does not carry the conditional advice:\n{out}"
    );
}

#[then("the install went no further than uv's request for a managed Python")]
async fn install_stopped_at_the_python_request(world: &mut E2eWorld) {
    let log = uv_log(world);
    assert!(
        matches!(
            log.lines().collect::<Vec<_>>().as_slice(),
            [run] if run.starts_with("python install ")
        ),
        "uv should have been asked for a managed Python once and for nothing after it:\n{log}"
    );
}

/// The same state claim as `the preview installed no runtime`, for a real install
/// that failed before it finished: the install only writes into the runtimes
/// folder once its steps have succeeded, so a failure at the first one leaves it
/// empty.
#[then("no runtime was installed")]
async fn no_runtime_was_installed(world: &mut E2eWorld) {
    assert_no_runtime_files(world);
}

#[then("the second install got past the certificate check and asked uv for the next step")]
async fn second_install_got_past_the_certificate_check(world: &mut E2eWorld) {
    let log = uv_log(world);
    let asked_for_python = log
        .lines()
        .filter(|run| run.starts_with("python install "))
        .count();
    assert_eq!(
        asked_for_python, 2,
        "each try should ask uv for the managed Python once:\n{log}"
    );
    assert!(
        log.lines().any(|run| run.starts_with("python find ")),
        "the second install never got past `uv python install`:\n{log}\n{}",
        world.stdout_and_stderr()
    );
    let out = world.stdout_and_stderr();
    assert!(
        !out.contains("UnknownIssuer"),
        "the second install still reports the certificate failure:\n{out}"
    );
}

#[given("the recording uv says whether its stderr is a terminal")]
async fn recording_uv_reports_its_stderr(world: &mut E2eWorld) {
    world
        .command_env
        .push(("FAKE_UV_REPORT_STDERR_TERMINAL", "1".into()));
}

/// The PTY spawn does not apply `command_env_remove`, so the variables the Given
/// clears are set empty here, which the recording `uv` reads as not set.
#[when(
    "the user installs a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release under a real terminal"
)]
async fn install_earlier_release_under_pty(world: &mut E2eWorld) {
    for variable in ["SSL_CERT_FILE", "UV_SYSTEM_CERTS", "UV_NATIVE_TLS"] {
        world.command_env.push((variable, "".into()));
    }
    let mut session = TuiSession::spawn(world, &EARLIER_RELEASE_INSTALL)
        .unwrap_or_else(|e| panic!("failed to spawn `rocm install sdk` under a pty: {e}"));
    session
        .grow_rows(60)
        .unwrap_or_else(|e| panic!("failed to grow the pty's row count: {e}"));
    world.tui = Some(session);
}

#[then("the terminal shows that uv was given the terminal for its progress output")]
async fn terminal_shows_uv_was_given_the_terminal(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_mut()
        .expect("no pty session for the SDK install");
    session
        .wait_for_screen("fake-uv: stderr is a terminal", PTY_SCREEN_TIMEOUT)
        .await
        .unwrap_or_else(|e| panic!("uv was not given the terminal: {e}"));
    let screen = session.screen_text();
    assert!(
        !screen.contains("stderr is not a terminal"),
        "a uv step was run with its stderr piped, which hides its progress bars:\n{screen}"
    );
}

#[then("the install under the terminal then fails")]
async fn install_under_the_terminal_fails(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_mut()
        .expect("no pty session for the SDK install");
    let code = session
        .wait_for_exit_code(PTY_SCREEN_TIMEOUT)
        .await
        .unwrap_or_else(|e| panic!("the install never ended: {e}"));
    assert_ne!(
        code,
        0,
        "the install should have failed:\n{}",
        session.screen_text()
    );
}

#[when(
    "the user tries to preview a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0, keeping the environment for a second try"
)]
async fn try_preview_pinned_keeping_env(world: &mut E2eWorld) {
    run_keeping_scenario_env(world, &ROCM_10_PREVIEW).await;
}

async fn preview_again_with(world: &mut E2eWorld, variable: &'static str) {
    world.command_env.push((variable, "true".into()));
    let rc = run_keeping_scenario_env(world, &ROCM_10_PREVIEW).await;
    assert!(rc == 0, "{}", world.stdout_and_stderr());
}

#[when("the user previews again with UV_SYSTEM_CERTS set to true")]
async fn preview_again_with_uv_system_certs(world: &mut E2eWorld) {
    preview_again_with(world, "UV_SYSTEM_CERTS").await;
}

#[when("the user previews again with UV_NATIVE_TLS set to true")]
async fn preview_again_with_uv_native_tls(world: &mut E2eWorld) {
    preview_again_with(world, "UV_NATIVE_TLS").await;
}

#[then("the failure names UV_NATIVE_TLS as the variable for an older uv")]
async fn failure_names_the_older_uv_variable(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    assert!(
        out.contains("older than 0.11: UV_NATIVE_TLS=true"),
        "the failure does not name UV_NATIVE_TLS for an older uv:\n{out}"
    );
}

#[then(
    "the failure says the package metadata could not be read and names SSL_CERT_FILE, and does not call it a version conflict"
)]
async fn failure_is_a_certificate_failure_not_a_conflict(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    assert!(
        out.contains("could not read the package metadata"),
        "the failure does not say the metadata could not be read:\n{out}"
    );
    assert!(out.contains("SSL_CERT_FILE"), "{out}");
    assert!(
        !out.contains("jointly installable"),
        "a certificate failure was reported as a version conflict:\n{out}"
    );
}

#[then("the failure does not suggest another channel or format")]
async fn failure_does_not_suggest_another_channel_or_format(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    assert!(
        !out.contains("No complete compatible package stack") && !out.contains("--channel"),
        "a certificate failure was answered with channel or format advice:\n{out}"
    );
}

#[then("uv was asked to resolve the versions twice and the second try completed the preview")]
async fn uv_resolved_on_the_second_try(world: &mut E2eWorld) {
    let log = uv_log(world);
    assert!(
        matches!(
            log.lines().collect::<Vec<_>>().as_slice(),
            [first, second]
                if first.starts_with("pip compile ") && second.starts_with("pip compile ")
        ),
        "uv should have been asked to compile twice and for nothing else:\n{log}"
    );
    assert!(
        !world.stdout_and_stderr().contains("UnknownIssuer"),
        "the second preview still reports the certificate failure:\n{}",
        world.stdout_and_stderr()
    );
}

const EARLIER_RELEASE_PREVIEW: [&str; 11] = [
    "install",
    "sdk",
    "--channel",
    "release",
    "--format",
    "wheel",
    "--family",
    RAW_ARCH,
    "--version",
    CURRENT_ROCM_VERSION,
    "--dry-run",
];

/// The canonical release index over HTTPS, from a server whose certificate
/// authority the machine does not know. The variables that name extra
/// certificates are cleared from the CLI's environment so a runner that sets
/// one cannot make the first preview pass.
#[given(
    "the canonical release pip index served over HTTPS by a certificate authority the CLI does not trust"
)]
async fn canonical_index_over_untrusted_https(world: &mut E2eWorld) {
    let served = write_canonical_release_index(world);
    let tls_dir = root(world).join("tls-fixture");
    // Subprocesses and a readiness poll belong off the executor, which the default
    // lane shares between many concurrent scenarios. The loops carry their own
    // deadlines (`READY_TIMEOUT` in `tls_fixture.rs`), so no `timeout` wraps this
    // and leaks the thread.
    let server = tokio::task::spawn_blocking(move || {
        let mut last_error = String::new();
        for _ in 0..3 {
            let port = rocm_core::net::free_loopback_port()
                .unwrap_or_else(|e| panic!("no free loopback port for the HTTPS server: {e}"));
            match TlsFixtureServer::start(&tls_dir, &served, port) {
                Ok(server) => return Ok(server),
                Err(error) => last_error = error,
            }
        }
        Err(last_error)
    })
    .await
    .unwrap_or_else(|error| panic!("the HTTPS test server task panicked: {error}"))
    .unwrap_or_else(|last_error| panic!("the HTTPS test server did not start: {last_error}"));
    let base = server.base_url();
    world.tls_fixture = Some(server);
    allow_base_overrides(world);
    world.command_env.push((
        "ROCM_CLI_THEROCK_RELEASE_PIP_BASE",
        format!("{base}/current").into(),
    ));
    world
        .command_env_remove
        .extend(["SSL_CERT_FILE", "SSL_CERT_DIR"]);
}

#[when(
    "the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release, keeping the environment for the next try"
)]
async fn try_preview_earlier_release_keeping_env(world: &mut E2eWorld) {
    run_keeping_scenario_env(world, &EARLIER_RELEASE_PREVIEW).await;
}

#[when("the user previews again with SSL_CERT_FILE naming the certificate authority's file")]
async fn preview_again_with_the_authority_file(world: &mut E2eWorld) {
    let ca = world
        .tls_fixture
        .as_ref()
        .expect("scenario started no HTTPS fixture server")
        .ca_pem()
        .as_os_str()
        .to_owned();
    world.command_env.push(("SSL_CERT_FILE", ca));
    run_keeping_scenario_env(world, &EARLIER_RELEASE_PREVIEW).await;
}

/// The CLI's own download is what failed, so the guidance is the one for it: it
/// follows the client's own error text, names `SSL_CERT_FILE` and the operating
/// system's certificate store, and leaves out the `uv` variables.
#[then("the failure ends with the CLI's guidance for a certificate authority it does not trust")]
async fn failure_ends_with_the_cli_guidance(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    let client_error = out
        .find("invalid peer certificate: UnknownIssuer")
        .unwrap_or_else(|| panic!("the HTTP client's certificate error is not shown:\n{out}"));
    let named = out
        .rfind("SSL_CERT_FILE")
        .unwrap_or_else(|| panic!("the failure does not name SSL_CERT_FILE:\n{out}"));
    assert!(
        named > client_error,
        "SSL_CERT_FILE is named before the failure it answers:\n{out}"
    );
    assert!(
        out.contains("operating system's certificate store"),
        "the failure does not name the operating system's certificate store:\n{out}"
    );
    for uv_only in ["UV_SYSTEM_CERTS", "UV_NATIVE_TLS"] {
        assert!(
            !out.contains(uv_only),
            "a failure of the CLI's own download names a variable only uv reads:\n{out}"
        );
    }
}

#[then("the server logged the CLI refusing its certificate")]
async fn server_logged_the_refusal(world: &mut E2eWorld) {
    let rejections = world
        .tls_fixture
        .as_ref()
        .expect("scenario started no HTTPS fixture server")
        .wait_for_certificate_rejections(1, REJECTION_LOG_TIMEOUT)
        .await;
    assert_eq!(
        rejections, 1,
        "the CLI's failure was not the CLI refusing the server's certificate"
    );
}

/// The test server answers a folder URL with a line saying it is a folder, not
/// with the folder's `index.html`, so a preview that got a response ends on the
/// index's layout. That failure, with the server's record that the CLI refused
/// its certificate only once, shows the second preview connected and was served.
#[then("the second preview got past the certificate check and read the package index")]
async fn second_preview_read_the_index(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    assert!(
        !out.contains("UnknownIssuer"),
        "the second preview still reports the certificate failure:\n{out}"
    );
    assert!(
        out.contains("aggregate index layout"),
        "the second preview did not read the package index:\n{out}"
    );
    let rejections = world
        .tls_fixture
        .as_ref()
        .expect("scenario started no HTTPS fixture server")
        .certificate_rejections();
    assert_eq!(
        rejections, 1,
        "the second preview was logged refusing the server's certificate again"
    );
}

/// The index base is served by a real loopback server that holds no listing at
/// all, so every request for the index gets a 404 from the server itself.
#[given("a release package index that has no listing for any package")]
async fn release_pip_index_with_no_listing(world: &mut E2eWorld) {
    let served = root(world).join("therock-pip-fixtures");
    std::fs::create_dir_all(&served).expect("failed to create the empty index folder");
    world.artifact_server = Some(LoopbackServer::start(&served));
    arm_pip_fixture_env(world);
}

/// Port 1 is one nothing listens on, so the catalog read fails at the connect
/// and not with an HTTP status. Both layouts' bases are set: an unpinned request
/// for an exact arch resolves to the newer layout, and a base left unset would
/// reach the live catalog.
#[given("a release tarball catalog at an address nothing listens on")]
async fn release_tarball_catalog_nothing_listens_on(world: &mut E2eWorld) {
    allow_base_overrides(world);
    world.command_env.push((
        "ROCM_CLI_THEROCK_RELEASE_TARBALL_BASE",
        "http://127.0.0.1:1/tarball/current/".into(),
    ));
    world.command_env.push((
        "ROCM_CLI_THEROCK_NEXT_TARBALL_BASE",
        "http://127.0.0.1:1/tarball/next/".into(),
    ));
}

#[when("the user tries to preview a wheel SDK install for arch gfx1200 with no version pin")]
async fn try_preview_unpinned_wheel_install_for_arch(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--dry-run",
        ],
    )
    .await;
}

#[when("the user tries to preview a tarball SDK install for arch gfx1200 with no version pin")]
async fn try_preview_unpinned_tarball_install_for_arch(world: &mut E2eWorld) {
    preview(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "tarball",
            "--family",
            RAW_ARCH,
            "--dry-run",
        ],
    )
    .await;
}

#[then(
    "the failure names the step that read the package index and says the index answered not found"
)]
async fn failure_names_the_index_read_and_the_404(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    let headline =
        out.find("failed to resolve TheRock release wheel runtime from canonical source");
    let cause = out.find("HTTP 404");
    assert!(
        headline.is_some(),
        "the failure does not name the step that read the index:\n{out}"
    );
    assert!(
        cause.is_some(),
        "the failure does not say the index answered not found:\n{out}"
    );
    assert!(
        headline < cause,
        "the cause comes before the step it belongs to:\n{out}"
    );
    assert!(
        !out.contains("SSL_CERT_FILE") && !out.contains("UV_SYSTEM_CERTS"),
        "a failure that is not a certificate one was given certificate advice:\n{out}"
    );
}

#[then("the failure names the step that read the tarball catalog and the catalog's address")]
async fn failure_names_the_catalog_read_and_its_address(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    assert!(
        out.contains(
            "failed to read the TheRock release tarball catalog at http://127.0.0.1:1/tarball/"
        ),
        "the failure does not name the step that read the catalog and its address:\n{out}"
    );
    assert!(
        !out.contains("SSL_CERT_FILE") && !out.contains("UV_SYSTEM_CERTS"),
        "a failure that is not a certificate one was given certificate advice:\n{out}"
    );
}
