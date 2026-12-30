// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `runtime_lifecycle.feature`, the runtime state machine.
//! Black-box against the isolated runtimes registry. A real SDK runtime
//! needs a multi-GiB download and a GPU family, so instead these plant READ-ONLY
//! `tarball` runtime manifests: the CLI validates a read-only tarball runtime by
//! requiring its `install_root` to be a directory holding a non-dot payload
//! entry (`validate_runtime_manifest_for_activation` in
//! `apps/rocm/src/runtime_registry.rs`) — no python, no GPU, no download. That makes the whole state machine
//! exercisable on the mock lane. Contracts verified against the running Linux
//! binary (EAI-8072). Related EAI-7404.

use e2e_cucumber::command_words as cmd;
use std::path::{Path, PathBuf};

use cucumber::{given, then, when};
use e2e_cucumber::mock_server::{ServiceRecordOptions, write_service_record_with};

use crate::E2eWorld;

// Runtime KEYS double as registry filenames (`<key>.json`), exactly as production
// does. Production derives the key by slugifying, so a real key is filename-safe on
// every OS; the fixtures must use the same shape. A raw `therock-release:gfx942`
// (the runtime_ID form) contains a `:`, which on Windows names an NTFS alternate
// data stream instead of a normal file — the planted runtime is then undiscoverable
// and activate/rollback/uninstall fail with "installed runtime not found". Keep the
// `:` form only in `runtime_id`, which is a manifest field value, never a filename.
const FIRST_KEY: &str = "release-tarball-gfx942";
const SECOND_KEY: &str = "release-tarball-gfx1100";
/// The GPU families `FIRST_KEY` and `SECOND_KEY` are planted with; each family
/// also names the runtime's install folder (see [`planted_install_root`]).
const FIRST_FAMILY: &str = "gfx942";
/// The version a planted runtime records unless a scenario passes its own: a dated nightly-style version, so
/// the JSON (which carries the version as recorded) and the text (which adds
/// the build date) can be told apart.
const PLANTED_VERSION: &str = "7.14.0a20260601";
const SECOND_FAMILY: &str = "gfx1100";
/// Two keys that differ only in letter case. Each is its own `<key>.json` in the
/// registry, so the pair can only coexist on a case-sensitive filesystem — which
/// is why the scenario using them carries `@requires-case-sensitive-fs`.
const LOWER_TWIN_KEY: &str = "release-tarball-gfx942";
const UPPER_TWIN_KEY: &str = "RELEASE-TARBALL-GFX942";
/// Matches neither twin exactly and both case-insensitively — the shape the
/// resolver used to settle silently by picking one.
const CASE_ONLY_SELECTOR: &str = "Release-Tarball-Gfx942";
const IMPORT_KEY: &str = "release-tarball-gfx1151";

/// Service id of the planted local server. Fixed by `write_service_record_with`,
/// which names both the record and its `service_id` `e2e-mock`; the activation
/// report prints it, so the assertion has to use the same literal.
/// The GPU scenario's server is launched by the CLI and has a generated id
/// instead, which is why its steps read ids back from the records.
const SERVICE_ID: &str = "e2e-mock";
/// Engine of the planted record, also fixed by `write_service_record_with`.
/// Deliberately NOT `lemonade`: an engine that manages its own runtime records
/// an engine-private key and is never counted as left behind, so planting one
/// would assert nothing.
const SERVICE_ENGINE: &str = "vllm";
/// Model the planted record claims to serve. Never loaded — no engine runs — it
/// only has to be a plausible id, since the record is read, not served.
const SERVICE_MODEL: &str = "TestModel/E2E-1B";
/// Port recorded for the planted local server. Nothing ever listens on it and
/// nothing ever connects to it: the record is planted as `starting`, and the
/// CLI only probes the endpoint of a `ready`/`running` record. Keeping the
/// scenario off the network is why no mock HTTP server is needed here at all.
const SERVICE_PORT: u16 = 58_921;

/// Write a read-only `tarball` runtime manifest into the isolated registry and
/// create its `install_root` (a dir with a payload file) so it validates as usable.
/// `version` is the SDK version the manifest records (`PLANTED_VERSION` unless a
/// scenario is about one version). Returns the install_root so a scenario can
/// assert the folder's fate.
pub(crate) fn plant_runtime(world: &E2eWorld, key: &str, family: &str, version: &str) -> PathBuf {
    assert!(
        key.chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-'),
        "runtime key must be production-style and safe as a registry filename: {key}"
    );
    let install_root = planted_install_root(world, family);
    std::fs::create_dir_all(&install_root).expect("failed to create install root");
    std::fs::write(install_root.join("payload.txt"), "payload")
        .expect("failed to write runtime payload");

    let registry = registry_dir(world);
    std::fs::create_dir_all(&registry).expect("failed to create registry dir");
    let manifest = runtime_manifest_json(key, family, version, &install_root);
    std::fs::write(registry.join(format!("{key}.json")), manifest)
        .expect("failed to write runtime manifest");
    install_root
}

/// Where [`plant_runtime`] puts the install root of a runtime of `family`.
fn planted_install_root(world: &E2eWorld, family: &str) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join(format!("runtime-{family}"))
}

/// The runtime registry under the scenario's isolated data dir — where the CLI
/// reads `<key>.json` manifests from. One definition, so a layout change cannot
/// leave the planting and the counting looking in different places; the
/// side-by-side steps read it from here too.
pub(crate) fn registry_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("runtimes")
        .join("registry")
}

/// The managed-service record folder (`<data>/services/`) under the scenario's
/// isolated data dir.
fn services_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("services")
}

/// A minimal valid read-only tarball runtime manifest (matches the CLI's on-disk
/// schema). Written as plain JSON — black-box, not a typed import from the crates.
fn runtime_manifest_json(key: &str, family: &str, version: &str, install_root: &Path) -> String {
    serde_json::to_string_pretty(&serde_json::json!({
        "runtime_key": key,
        // The human-facing identifier keeps the `therock-release:<family>` form (the
        // `:` is safe here — this is a field value, never a filename, unlike `key`).
        "runtime_id": format!("therock-release:{family}"),
        "channel": "release",
        "format": "tarball",
        "family": family,
        "family_source": "manual",
        "version": version,
        "install_root": install_root,
        "selected_artifact_url": format!("https://example.invalid/{key}.tar.gz"),
        "read_only": true,
        "installed_at_unix_ms": 1_700_000_000_000u64,
    }))
    .expect("failed to serialize runtime manifest")
}

/// A nightly ROCm 10 wheel runtime installed for one exact GPU. Its family is the
/// family-wide `gfx120X-all` while its exact target is `gfx1201`, so a listing
/// that guessed the target from the family would show a different value.
pub(crate) const NIGHTLY_EXACT_TARGET_KEY: &str = "nightly-wheel-gfx1201-10-1-0a20260822";
/// The package index the nightly runtime records. `.invalid` never resolves;
/// nothing here is fetched, the value is only read back.
pub(crate) const NIGHTLY_SOURCE: &str = "https://example.invalid/whl-multi-arch";
/// The artifact URL the nightly runtime records beside its index. Deliberately
/// different from [`NIGHTLY_SOURCE`], so a listing that showed the artifact URL
/// instead of the package index would be caught. (`rocm install sdk` writes the
/// index into both; an imported manifest can carry two different values.)
const NIGHTLY_ARTIFACT_URL: &str = "https://example.invalid/artifacts/rocm-10.1.0a20260822";
/// The source layout generation a ROCm 10 nightly is published under.
pub(crate) const NIGHTLY_SOURCE_LAYOUT: &str = "next-v1";
/// The exact GPU target the nightly runtime's packages were installed for.
pub(crate) const NIGHTLY_DEVICE_TARGET: &str = "gfx1201";

/// Write a read-only nightly `wheel` runtime manifest recording every provenance
/// fact the way `rocm install sdk` records it: channel, package index, source
/// layout generation, and the exact GPU target in its wheel composition. Its
/// version embeds a build date. Read-only and with no Python, it lists as
/// unusable — which does not matter to what these scenarios read from it.
pub(crate) fn plant_nightly_exact_target_runtime(world: &E2eWorld) {
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let install_root = root.path().join("runtime-nightly-gfx1201");
    std::fs::create_dir_all(&install_root).expect("failed to create install root");
    let registry = registry_dir(world);
    std::fs::create_dir_all(&registry).expect("failed to create registry dir");
    let manifest = serde_json::json!({
        "runtime_key": NIGHTLY_EXACT_TARGET_KEY,
        "runtime_id": "therock-nightly:gfx120X-all",
        "channel": "nightly",
        "format": "wheel",
        "family": "gfx120X-all",
        "family_source": "detected",
        "version": "10.1.0a20260822",
        "install_root": install_root,
        "selected_artifact_url": NIGHTLY_ARTIFACT_URL,
        "source_layout_generation": NIGHTLY_SOURCE_LAYOUT,
        "index_url": NIGHTLY_SOURCE,
        "wheel_composition": {
            "source_layout_generation": NIGHTLY_SOURCE_LAYOUT,
            "package_specs": [format!("rocm[libraries,device-{NIGHTLY_DEVICE_TARGET}]==10.1.0a20260822")],
            "rocm_sdk_target": NIGHTLY_DEVICE_TARGET,
        },
        "read_only": true,
        "devel": false,
        "installed_at_unix_ms": 1_700_000_000_000u64,
    });
    std::fs::write(
        registry.join(format!("{NIGHTLY_EXACT_TARGET_KEY}.json")),
        serde_json::to_string_pretty(&manifest).expect("failed to serialize runtime manifest"),
    )
    .expect("failed to write runtime manifest");
}

/// Key of the planted adopted runtime, in the shape `rocm runtimes adopt`
/// derives when no key is given: `adopted-{channel}-pip-{family}-{version}`.
const ADOPTED_KEY: &str = "adopted-release-pip-gfx1100-7-13-0";
/// Version matching [`ADOPTED_KEY`].
const ADOPTED_VERSION: &str = "7.13.0";

/// Write a runtime manifest carrying the fields the listing reads, as adoption
/// writes them for an environment ROCm CLI did not install: read-only,
/// `imported_from` its own folder, no package index or source layout, and the
/// adoption marker where an artifact URL would be. It is not everything
/// `rocm runtimes adopt` writes (there is no SDK probe or Python), and it is
/// planted rather than adopted because adopting needs a real ROCm SDK
/// environment to probe.
fn plant_adopted_runtime(world: &E2eWorld) {
    let install_root = plant_runtime(world, ADOPTED_KEY, "gfx1100", PLANTED_VERSION);
    let manifest_path = registry_dir(world).join(format!("{ADOPTED_KEY}.json"));
    let mut manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&manifest_path).expect("failed to read planted manifest"),
    )
    .expect("planted manifest is not JSON");
    let fields = manifest
        .as_object_mut()
        .expect("planted manifest is not an object");
    fields.insert("version".into(), ADOPTED_VERSION.into());
    fields.insert("format".into(), "wheel".into());
    fields.insert("family_source".into(), "runtime_id".into());
    fields.insert("imported_from".into(), serde_json::json!(install_root));
    // The literal adoption has always written here, NOT the CLI's constant:
    // runtimes adopted by earlier releases hold exactly this on disk, so the
    // listing must keep recognising it. If the CLI changes the marker without
    // a migration, this scenario goes red, as does the unit test
    // `adoption_marker_keeps_its_persisted_value` in runtime_registry.rs,
    // which pins the same literal against the constant.
    fields.insert("selected_artifact_url".into(), "adopted-read-only".into());
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).expect("failed to serialize runtime manifest"),
    )
    .expect("failed to write runtime manifest");
}

/// The `provenance:` line the listing prints under `runtime_key`'s row: the
/// first one after the row that names the key.
fn listed_provenance<'a>(out: &'a str, runtime_key: &str) -> &'a str {
    let row = format!(" {runtime_key} runtime_id=");
    out.lines()
        .skip_while(|line| !line.contains(&row))
        .skip(1)
        .find_map(|line| line.trim().strip_prefix("provenance: "))
        .unwrap_or_else(|| panic!("no provenance line listed for {runtime_key}:\n{out}"))
}

/// Plant a managed-service record the CLI reads as a LIVE local server that was
/// launched against `recorded_runtime_key`, so activation has something real to
/// report on. Uses the shared record schema (`write_service_record_with`) rather
/// than a second hand-written JSON shape, so this cannot drift from what `rocm
/// serve --managed` writes.
///
/// Three details make it count, and all three are load-bearing. `host` is the
/// one other thing a caller varies: `None` is loopback, as for any local server.
///
/// - `runtime_id` holds a runtime KEY, not the `therock-release:<family>`
///   runtime_id form the manifest carries. The on-disk field is named
///   `runtime_id` for historical reasons, but every launch path resolves its
///   selector to an exact key before recording it, and the CLI compares it
///   against the key being activated — so a record holding the `:` form would
///   simply never match and every activation would report it stale.
/// - `supervisor_pid` is this test process, which is guaranteed alive. The CLI
///   overlays real process liveness on every record it loads and demotes one
///   with no live pid to `stopped`, which is not live and so is never reported.
///   (Teardown is unaffected: `stop_managed_services` skips the `e2e-mock`
///   record precisely because it has no real process behind it.)
/// - `starting` rather than `ready`: both are live as far as the report is
///   concerned, but only `ready`/`running` records get an HTTP readiness probe,
///   which here would reach for a port nothing serves. Planting mid-startup
///   keeps the scenario hermetic and off the network.
fn plant_live_service_on_runtime(
    world: &E2eWorld,
    recorded_runtime_key: &'static str,
    host: Option<&'static str>,
) {
    write_service_record_with(
        &services_dir(world),
        SERVICE_MODEL,
        SERVICE_PORT,
        ServiceRecordOptions {
            status: "starting",
            startup_phase: Some("loading"),
            supervisor_pid: std::process::id(),
            runtime_id: Some(recorded_runtime_key),
            host,
            ..ServiceRecordOptions::default()
        },
    );
}

/// The `service_id` of every service record in the isolated services folder.
///
/// For the GPU scenario, whose server is launched by the CLI under a generated
/// id the feature cannot name. Files that are not service records (logs, key
/// files, anything unparseable) are skipped.
fn recorded_service_ids(world: &E2eWorld) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(services_dir(world)) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.path().extension().and_then(|ext| ext.to_str()) == Some("json"))
        .filter_map(|entry| std::fs::read_to_string(entry.path()).ok())
        .filter_map(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .filter_map(|value| {
            value
                .get("service_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .collect()
}

/// A planted service record read back as JSON, to see what the CLI left on disk.
fn read_service_record(world: &E2eWorld, service_id: &str) -> serde_json::Value {
    let path = services_dir(world).join(format!("{service_id}.json"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("{} is not valid JSON: {error}", path.display()))
}

/// The service ids named under one section of the activation report, in order.
///
/// `section` is the header without its leading indent or colon
/// (`services_restarted`). The entries are the `    - <id>` lines directly
/// beneath the header; the id is the first word of each, minus the `:` the
/// failure section puts after it. The header is matched with its colon, so
/// `services_restarted` does not pick up `services_restarted_not_yet_serving`.
fn ids_listed_under<'a>(report: &'a str, section: &str) -> Vec<&'a str> {
    let header = format!("  {section}:");
    report
        .lines()
        .skip_while(|line| !line.starts_with(&header))
        .skip(1)
        .map_while(|line| line.strip_prefix("    - "))
        .filter_map(|entry| entry.split_whitespace().next())
        .map(|id| id.trim_end_matches(':'))
        .collect()
}

/// The isolated `config.json`, where the CLI records the active runtime.
pub(crate) fn config_path(world: &E2eWorld) -> PathBuf {
    world.app_paths().config_dir.join("config.json")
}

/// The isolated active-runtime marker (`<data>/runtimes/active.json`) — what
/// the next serve would actually use.
pub(crate) fn active_marker_path(world: &E2eWorld) -> PathBuf {
    world
        .app_paths()
        .data_dir
        .join("runtimes")
        .join("active.json")
}

/// A JSON file the CLI writes, parsed, or `None` when there is no such file —
/// which is how the CLI leaves the config and the marker before anything was
/// activated, and the marker after the runtime in use was uninstalled. Any
/// other read failure, and a file that is not JSON, fail the step.
pub(crate) fn read_json_if_present(path: &Path) -> Option<serde_json::Value> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => panic!("failed to read {}: {error}", path.display()),
    };
    Some(
        serde_json::from_str(&text).unwrap_or_else(|error| {
            panic!("{} is not valid JSON: {error}\n{text}", path.display())
        }),
    )
}

/// The runtime key recorded in the isolated `config.json`.
///
/// The marker (see [`active_runtime_key`]) cannot be used by the scenario that
/// breaks the marker on purpose. The config is the right file to read there
/// anyway: it is written first, so it is the half that would be left naming the
/// new runtime if the restore did not run.
fn config_active_runtime_key(world: &E2eWorld) -> Option<String> {
    read_config(world)
        .get("active_runtime_key")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

/// The isolated `config.json`, parsed; a missing file fails the step.
fn read_config(world: &E2eWorld) -> serde_json::Value {
    let config = config_path(world);
    read_json_if_present(&config)
        .unwrap_or_else(|| panic!("failed to read {}: it does not exist", config.display()))
}

/// Edit the config the way a person editing the file by hand would: set
/// `active_runtime_key` and leave every other value as the CLI wrote it.
fn set_config_active_runtime_key(world: &E2eWorld, runtime_key: &str) {
    let mut config = read_config(world);
    config["active_runtime_key"] = serde_json::Value::from(runtime_key);
    let path = config_path(world);
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&config).expect("config serializes"),
    )
    .unwrap_or_else(|error| panic!("failed to write {}: {error}", path.display()));
}

/// The runtime key recorded in the isolated active-runtime marker.
///
/// Parsed as JSON rather than substring-matched on the file: once a second
/// runtime has been activated the marker also carries `previous_runtime_key`,
/// so a `contains` check would be satisfied by either key and could not tell a
/// refused switch from a completed one.
fn active_runtime_key(world: &E2eWorld) -> String {
    let marker = active_marker_path(world);
    read_json_if_present(&marker)
        .unwrap_or_else(|| panic!("failed to read {}: it does not exist", marker.display()))
        .get("runtime_key")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("no runtime_key in {}", marker.display()))
        .to_owned()
}

/// Path to an importable manifest file (not yet in the registry) for the import
/// scenario, with its install_root created so the import validates.
/// The folder the manifest to import points at: a runtime somebody else owns.
fn import_install_root(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("runtime-import")
}

fn write_import_manifest(world: &E2eWorld) -> PathBuf {
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let install_root = import_install_root(world);
    std::fs::create_dir_all(&install_root).expect("failed to create import install root");
    std::fs::write(install_root.join("payload.txt"), "payload")
        .expect("failed to write import payload");
    let manifest_path = root.path().join("import-manifest.json");
    std::fs::write(
        &manifest_path,
        runtime_manifest_json(IMPORT_KEY, "gfx1151", PLANTED_VERSION, &install_root),
    )
    .expect("failed to write import manifest");
    manifest_path
}

// ── Given ──────────────────────────────────────────────────────────

#[given("two registered runtimes and none active")]
async fn two_runtimes(world: &mut E2eWorld) {
    plant_runtime(world, FIRST_KEY, FIRST_FAMILY, PLANTED_VERSION);
    plant_runtime(world, SECOND_KEY, SECOND_FAMILY, PLANTED_VERSION);
}

#[given("two registered runtimes with the second active after the first")]
async fn two_runtimes_second_active(world: &mut E2eWorld) {
    plant_runtime(world, FIRST_KEY, FIRST_FAMILY, PLANTED_VERSION);
    plant_runtime(world, SECOND_KEY, SECOND_FAMILY, PLANTED_VERSION);
    // Activate first, then second, so `previous_runtime_key` records the first —
    // the state rollback must return to.
    crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, FIRST_KEY]);
    crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, SECOND_KEY]);
}

/// Nothing to plant: each scenario starts from an empty isolated root. Asserted
/// rather than assumed, so a fixture that starts seeding runtimes cannot turn
/// the empty-registry scenario into one that lists something.
#[given("no ROCm runtime is registered")]
async fn no_runtime_registered(world: &mut E2eWorld) {
    let registry = registry_dir(world);
    let registered = std::fs::read_dir(&registry).map_or(0, Iterator::count);
    assert_eq!(
        registered,
        0,
        "the isolated registry {} must start empty",
        registry.display()
    );
}

#[given("the first runtime's folder has been deleted")]
async fn first_runtime_folder_deleted(world: &mut E2eWorld) {
    std::fs::remove_dir_all(planted_install_root(world, FIRST_FAMILY))
        .expect("failed to delete the first runtime's install root");
}

#[given("the second runtime's registry entry has been deleted")]
async fn second_runtime_manifest_deleted(world: &mut E2eWorld) {
    std::fs::remove_file(registry_dir(world).join(format!("{SECOND_KEY}.json")))
        .expect("failed to delete the second runtime's manifest");
}

/// The registry entry is replaced by a folder of the same name: the listing
/// finds it among the entries and fails reading it, on every platform and
/// whoever runs the suite, where a file with its permissions removed is still
/// read by root and cannot be made unreadable the same way on Windows. An entry
/// that reads but does not parse would not do: the listing skips those.
#[given("the first runtime's registry entry cannot be read")]
async fn first_runtime_manifest_unreadable(world: &mut E2eWorld) {
    let entry = registry_dir(world).join(format!("{FIRST_KEY}.json"));
    std::fs::remove_file(&entry)
        .unwrap_or_else(|error| panic!("failed to delete {}: {error}", entry.display()));
    std::fs::create_dir(&entry)
        .unwrap_or_else(|error| panic!("failed to create {}: {error}", entry.display()));
}

/// A key no runtime is registered under: what the config holds after the
/// active runtime's registry entry goes without the CLI noticing.
const UNREGISTERED_KEY: &str = "release-tarball-gfx90a";

#[given("the configuration names the first runtime as active in other letter case")]
async fn config_names_first_in_other_case(world: &mut E2eWorld) {
    let other_case = FIRST_KEY.to_ascii_uppercase();
    assert_ne!(
        other_case, FIRST_KEY,
        "the edit must change the letter case"
    );
    set_config_active_runtime_key(world, &other_case);
}

#[given("the configuration names an unregistered runtime as active")]
async fn config_names_unregistered_runtime(world: &mut E2eWorld) {
    set_config_active_runtime_key(world, UNREGISTERED_KEY);
}

#[given("two registered runtimes whose keys differ only in letter case")]
async fn two_case_twin_runtimes(world: &mut E2eWorld) {
    // Distinct families only so each twin gets its own install root.
    plant_runtime(world, LOWER_TWIN_KEY, "gfx942", PLANTED_VERSION);
    plant_runtime(world, UPPER_TWIN_KEY, "gfx1100", PLANTED_VERSION);

    // The two keys are two registry files only on a case-sensitive filesystem.
    // `@requires-case-sensitive-fs` skips hosts whose temp root folds case, so
    // this guard should never fire — except that cucumber's own `-n`/`--tags`
    // selection replaces the suite's filter and with it every gate. Should the
    // twins collapse anyway, the second write overwrote the first, activation
    // would succeed on a single case-insensitive match, and the refusal step
    // would blame the resolver for a fixture that never existed. Counting the
    // entries proves the premise; testing for the lower-case file would not,
    // because on such a filesystem that path resolves to the upper-case one.
    let registry = registry_dir(world);
    let planted = std::fs::read_dir(&registry)
        .unwrap_or_else(|err| panic!("cannot read the registry at {}: {err}", registry.display()))
        .count();
    assert_eq!(
        planted,
        2,
        "the case twins collapsed into one registry entry in {}: this filesystem is \
         case-insensitive, so the @requires-case-sensitive-fs gate should have skipped \
         this scenario on this host (cucumber's -n/--tags selection bypasses the gates)",
        registry.display()
    );
}

#[given("two registered runtimes and a local server recorded on the first")]
async fn two_runtimes_and_service_on_first(world: &mut E2eWorld) {
    plant_runtime(world, FIRST_KEY, FIRST_FAMILY, PLANTED_VERSION);
    plant_runtime(world, SECOND_KEY, SECOND_FAMILY, PLANTED_VERSION);
    // Planted BEFORE either activation, so the same record covers both halves of
    // the scenario: while the first runtime is the one being activated the
    // server is on it (nothing left behind), and activating the second leaves it
    // behind without anything about the server itself having changed.
    plant_live_service_on_runtime(world, FIRST_KEY, None);
}

#[given("two registered runtimes and a publicly bound local server recorded on the first")]
async fn two_runtimes_and_public_service_on_first(world: &mut E2eWorld) {
    plant_runtime(world, FIRST_KEY, FIRST_FAMILY, PLANTED_VERSION);
    plant_runtime(world, SECOND_KEY, SECOND_FAMILY, PLANTED_VERSION);
    // `0.0.0.0` with no endpoint key file planted is the whole setup. Restarting
    // a public bind that has no key is refused before the stop, so the
    // activation's restart fails while the server is left up on the first
    // runtime — a failed restart that needs no engine to produce.
    plant_live_service_on_runtime(world, FIRST_KEY, Some("0.0.0.0"));
}

#[given("two registered runtimes and a local server recording no runtime")]
async fn two_runtimes_and_service_without_runtime(world: &mut E2eWorld) {
    plant_runtime(world, FIRST_KEY, FIRST_FAMILY, PLANTED_VERSION);
    plant_runtime(world, SECOND_KEY, SECOND_FAMILY, PLANTED_VERSION);
    // `runtime_id: None` is the whole setup — a record that predates runtime
    // pinning and so says nothing about which runtime its server loaded.
    write_service_record_with(
        &services_dir(world),
        SERVICE_MODEL,
        SERVICE_PORT,
        ServiceRecordOptions {
            status: "starting",
            startup_phase: Some("loading"),
            supervisor_pid: std::process::id(),
            ..ServiceRecordOptions::default()
        },
    );
}

/// Make the forward marker write fail, by planting a DIRECTORY at the marker
/// path.
///
/// Same reasoning as [`services_cannot_be_read`]: permissions are no obstacle
/// to a root CI lane. The marker is written to a temp file and then published by
/// renaming it onto the marker path; the temp file is created without trouble,
/// but a rename onto a path occupied by a directory is refused on both supported
/// platforms. Planted AFTER the first activation, so the marker it replaces was
/// written normally.
#[given("the active runtime marker cannot be written")]
async fn marker_cannot_be_written(world: &mut E2eWorld) {
    let marker = active_marker_path(world);
    std::fs::remove_file(&marker)
        .unwrap_or_else(|error| panic!("failed to remove {}: {error}", marker.display()));
    std::fs::create_dir_all(&marker)
        .unwrap_or_else(|error| panic!("failed to create {}: {error}", marker.display()));
}

#[given("the first runtime is active")]
async fn first_runtime_active(world: &mut E2eWorld) {
    crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, FIRST_KEY]);
}

/// Make `load_managed_services` fail, by planting a DIRECTORY where it expects a
/// service record.
///
/// It skips a services folder that is not a directory and treats a record it
/// cannot parse as absent, so neither of those reaches the error path. A `.json`
/// entry it must read and cannot is the one input that does: the extension gets
/// it past the filter, and `fs::read` on a directory fails on both supported
/// platforms without needing permissions this test cannot rely on having (CI
/// lanes run as root, where a read-only directory is no obstacle at all).
#[given("the local service records cannot be read")]
async fn services_cannot_be_read(world: &mut E2eWorld) {
    let unreadable = services_dir(world).join("unreadable.json");
    std::fs::create_dir_all(&unreadable)
        .unwrap_or_else(|error| panic!("failed to create {}: {error}", unreadable.display()));
}

#[given("a registered read-only runtime")]
async fn one_readonly_runtime(world: &mut E2eWorld) {
    let install_root = plant_runtime(world, FIRST_KEY, FIRST_FAMILY, PLANTED_VERSION);
    // Stash the install_root path so the uninstall scenario can assert it survives.
    world.model_name = Some(install_root.to_string_lossy().into_owned());
}

#[given("a registered nightly runtime installed for one exact GPU")]
async fn registered_nightly_exact_target_runtime(world: &mut E2eWorld) {
    plant_nightly_exact_target_runtime(world);
}

/// The planted tarball manifest records its archive URL and nothing about a
/// source layout or an exact GPU target, as manifests written before those
/// fields did. Its family is the exact `gfx942`, so a target guessed from the
/// family would be indistinguishable from a recorded one — which is the guess
/// the listing must not make.
#[given("a registered runtime installed before its source layout and GPU target were recorded")]
async fn registered_runtime_without_recorded_provenance(world: &mut E2eWorld) {
    plant_runtime(world, FIRST_KEY, "gfx942", PLANTED_VERSION);
}

#[given("a registered runtime adopted from an environment ROCm CLI did not install")]
async fn registered_adopted_runtime(world: &mut E2eWorld) {
    plant_adopted_runtime(world);
}

/// A registered wheel runtime makes `rocm` start with the startup update check,
/// which looks for a usable Python on `PATH` and asks the package index (the
/// examine steps turn it off for the same reason). The scenarios that set this
/// are about the listing, not updates, and the lookups would make their outcome
/// depend on the runner. Like every scenario env it is consumed by one run, so a
/// step that runs `rocm` again sets it again.
fn disable_startup_update_check(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1".into()));
}

#[given("ROCm CLI does not check for runtime updates when it starts")]
async fn no_startup_update_check(world: &mut E2eWorld) {
    disable_startup_update_check(world);
}

#[given("a runtime manifest to import")]
async fn manifest_to_import(world: &mut E2eWorld) {
    let path = write_import_manifest(world);
    world.model_name = Some(path.to_string_lossy().into_owned());
}

#[given("the running service is recorded on a different runtime")]
async fn mark_service_on_other_runtime(world: &mut E2eWorld) {
    // Rewrite the service record and the engine state file so that the CLI's
    // `load_managed_services` (which refreshes the record from the state file via
    // `refresh_from_engine_state`) sees the service as stale when the current
    // runtime is activated with `--restart-services --yes`.
    mark_services_on_other_runtime(world);
}

// ── When ───────────────────────────────────────────────────────────

// ── Slow-copy SDK advisory (issue #1143) ───────────────────────────

/// A planted ROCm SDK 10.2.0 runtime: the version with the slow pageable copies on
/// WSL2. The key and family are distinct from [`GOOD_SDK_KEY`]'s because the install
/// root is named after the family.
const SLOW_SDK_KEY: &str = "release-wheel-multi-arch-10-2-0-aaaaaaaaaaaaaaaa";
const SLOW_SDK_FAMILY: &str = "gfx1151";
const SLOW_SDK_VERSION: &str = "10.2.0";
/// The runtime the advisory sends users to: ROCm SDK 10.1.0.
const GOOD_SDK_KEY: &str = "release-wheel-multi-arch-10-1-0-bbbbbbbbbbbbbbbb";
const GOOD_SDK_FAMILY: &str = "gfx942";
const GOOD_SDK_VERSION: &str = "10.1.0";

/// The phrase that identifies the advisory in `rocm` output. Its full text is
/// pinned by the unit tests in `apps/rocm/src/runtime_advisory.rs`; the scenarios
/// here are about when it appears.
const SLOW_SDK_ADVISORY: &str = "warning: ROCm SDK 10.2.0 on WSL2";

/// Where the simulated host root of this scenario lives.
fn simulated_host_root(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root")
}

/// Hand the simulated host root to the next `rocm` run: `run_rocm_with_scenario_env`
/// consumes the scenario env, so each run asks for it again.
fn push_simulated_host_root(world: &mut E2eWorld) {
    let root = simulated_host_root(world).into_os_string();
    world.command_env.push(("ROCM_CLI_TEST_HOST_ROOT", root));
}

#[given("a WSL2 host")]
async fn wsl2_host(world: &mut E2eWorld) {
    // `/dev/dxg` alone makes the product read the host as WSL2 (`is_wsl_host`).
    let host = simulated_host_root(world);
    std::fs::create_dir_all(host.join("dev")).expect("failed to create planted /dev");
    std::fs::write(host.join("dev/dxg"), "").expect("failed to plant /dev/dxg");
}

#[given("a host that is not WSL2")]
async fn host_that_is_not_wsl2(world: &mut E2eWorld) {
    // An empty simulated root, so the machine the suite happens to run on (which
    // may be WSL2) cannot decide the scenario.
    std::fs::create_dir_all(simulated_host_root(world)).expect("failed to create the host root");
}

#[given("a registered ROCm SDK 10.2.0 runtime and a registered ROCm SDK 10.1.0 runtime")]
async fn slow_and_good_sdk_runtimes(world: &mut E2eWorld) {
    plant_runtime(world, SLOW_SDK_KEY, SLOW_SDK_FAMILY, SLOW_SDK_VERSION);
    plant_runtime(world, GOOD_SDK_KEY, GOOD_SDK_FAMILY, GOOD_SDK_VERSION);
}

#[when("the user activates the ROCm SDK 10.2.0 runtime")]
async fn activate_slow_sdk(world: &mut E2eWorld) {
    push_simulated_host_root(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, SLOW_SDK_KEY],
    );
    record(world, stdout, stderr, rc);
}

/// The activation the advisory itself names (`rocm runtimes activate <runtime_key>`
/// for a 10.1.0 runtime that `rocm runtimes list` shows).
#[when("the user activates the ROCm SDK 10.1.0 runtime")]
async fn activate_good_sdk(world: &mut E2eWorld) {
    push_simulated_host_root(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, GOOD_SDK_KEY],
    );
    record(world, stdout, stderr, rc);
}

#[then(
    "the activation succeeds and warns that model loading can be slow on WSL2 and names ROCm SDK 10.1.0"
)]
async fn activation_warns_about_slow_sdk(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains(&format!("runtime_key: {SLOW_SDK_KEY}")),
        "expected {SLOW_SDK_KEY} activated, got:\n{out}"
    );
    let warning = out
        .lines()
        .find(|line| line.starts_with(SLOW_SDK_ADVISORY))
        .unwrap_or_else(|| panic!("no slow-SDK warning in:\n{out}"));
    assert!(
        warning.contains("rocm install sdk --version 10.1.0")
            && warning.contains("rocm runtimes activate <runtime_key>"),
        "the warning names the way out: {warning}"
    );
}

/// Following the warning's advice has to leave the 10.1.0 runtime the active one,
/// not merely silence the warning.
#[then("the ROCm SDK 10.1.0 runtime is the active runtime")]
async fn good_sdk_is_active(world: &mut E2eWorld) {
    assert_eq!(active_runtime_key(world), GOOD_SDK_KEY);
}

/// The state `runtimes rollback` returns from: 10.1.0 active, 10.2.0 recorded as the
/// previous runtime. Run without the simulated host root: only the rollback that
/// follows is about the host.
#[given("the ROCm SDK 10.1.0 runtime is active after the ROCm SDK 10.2.0 runtime")]
async fn good_sdk_active_after_slow_sdk(world: &mut E2eWorld) {
    crate::run_rocm_ok(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, SLOW_SDK_KEY],
    );
    crate::run_rocm_ok(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, GOOD_SDK_KEY],
    );
}

#[when("the user rolls back on that host")]
async fn rollback_on_simulated_host(world: &mut E2eWorld) {
    push_simulated_host_root(world);
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::RUNTIMES, cmd::runtimes::ROLLBACK]);
    record(world, stdout, stderr, rc);
}

#[then(
    "the rollback succeeds and warns that model loading can be slow on WSL2 and names ROCm SDK 10.1.0"
)]
async fn rollback_warns_about_slow_sdk(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime rolled back")
            && out.contains(&format!("runtime_key: {SLOW_SDK_KEY}")),
        "expected a rollback to {SLOW_SDK_KEY}, got:\n{out}"
    );
    let warning = out
        .lines()
        .find(|line| line.starts_with(SLOW_SDK_ADVISORY))
        .unwrap_or_else(|| panic!("no slow-SDK warning in:\n{out}"));
    assert!(
        warning.contains("rocm install sdk --version 10.1.0")
            && warning.contains("rocm runtimes activate <runtime_key>"),
        "the warning names the way out: {warning}"
    );
}

#[then("the ROCm SDK 10.2.0 runtime is the active runtime")]
async fn slow_sdk_is_active(world: &mut E2eWorld) {
    assert_eq!(active_runtime_key(world), SLOW_SDK_KEY);
}

#[given("the ROCm SDK 10.2.0 runtime is active")]
async fn slow_sdk_is_made_active(world: &mut E2eWorld) {
    crate::run_rocm_ok(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, SLOW_SDK_KEY],
    );
}

/// `serving_steps.rs`'s "the user serves a model with Lemonade", on the simulated
/// host: the same command, with the host root the advisory reads WSL2 from.
#[when("the user serves a model with Lemonade on that host")]
async fn serve_with_lemonade_on_simulated_host(world: &mut E2eWorld) {
    push_simulated_host_root(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::SERVE,
            "Qwen3-0.6B-GGUF",
            "--engine",
            "lemonade",
            "--managed",
        ],
    );
    record(world, stdout, stderr, rc);
}

#[then(
    "the serve plan names the ROCm SDK 10.2.0 runtime and stderr warns that model loading can be slow on WSL2"
)]
async fn serve_warns_about_slow_sdk(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    // The scripted engine death is the way the serve ends; a serve that stopped
    // earlier (no hooks build, a pre-flight) never reached the warning either.
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the scripted engine death must fail the serve:\n{}",
        world.stdout_and_stderr()
    );
    assert!(
        stdout.contains(&format!("runtime_id: {SLOW_SDK_KEY}")),
        "the serve must have resolved the 10.2.0 runtime, got:\n{}",
        world.stdout_and_stderr()
    );
    let warning = stderr
        .lines()
        .find(|line| line.starts_with(SLOW_SDK_ADVISORY))
        .unwrap_or_else(|| {
            panic!(
                "no slow-SDK warning on stderr:\n{}",
                world.stdout_and_stderr()
            )
        });
    assert!(
        warning.contains("rocm install sdk --version 10.1.0")
            && warning.contains("rocm runtimes activate <runtime_key>"),
        "the warning names the way out: {warning}"
    );
    assert!(
        !stdout.contains(SLOW_SDK_ADVISORY),
        "the warning belongs on stderr, not in the plan:\n{stdout}"
    );
}

#[then("the activation succeeds without that warning")]
async fn activation_has_no_slow_sdk_warning(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(out.contains("runtime activated"), "{out}");
    assert!(
        !world.stdout_and_stderr().contains(SLOW_SDK_ADVISORY),
        "unexpected slow-SDK warning:\n{}",
        world.stdout_and_stderr()
    );
}

#[when("the user activates the first runtime")]
async fn activate_first(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, FIRST_KEY]);
    record(world, stdout, stderr, rc);
}

#[when("the user activates the second runtime")]
async fn activate_second(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, SECOND_KEY]);
    record(world, stdout, stderr, rc);
}

#[when("the user activates the second runtime again")]
async fn activate_second_again(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, SECOND_KEY]);
    record(world, stdout, stderr, rc);
}

/// Same command as [`activate_second`], under the name a refusal scenario needs:
/// "activates" claims an outcome the scenario is there to deny.
#[when("the user tries to activate the second runtime")]
async fn try_activate_second(world: &mut E2eWorld) {
    activate_second(world).await;
}

/// A runtime name that is not registered, with a window-title sequence and an
/// erase-line sequence inside it. The report quotes it, so it is printed with
/// the sequences removed: [`ESCAPED_RUNTIME_NAME_SHOWN`].
const ESCAPED_RUNTIME_NAME: &str = "release-tarball\u{1b}]0;rocm\u{7}-gfx9\u{1b}[2K42-copy";
/// [`ESCAPED_RUNTIME_NAME`] with its sequences, and only them, removed.
const ESCAPED_RUNTIME_NAME_SHOWN: &str = "release-tarball-gfx942-copy";

#[when("the user tries to activate a runtime whose name carries terminal escape sequences")]
async fn activate_escaped_name(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, ESCAPED_RUNTIME_NAME],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user tries to activate the first runtime restarting services without confirming")]
async fn activate_restart_services_without_yes(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::RUNTIMES,
            cmd::runtimes::ACTIVATE,
            FIRST_KEY,
            "--restart-services",
        ],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user activates the current runtime restarting services with confirmation")]
async fn activate_current_restart_services(world: &mut E2eWorld) {
    let key = active_runtime_key(world);
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::RUNTIMES,
            cmd::runtimes::ACTIVATE,
            &key,
            "--restart-services",
            "--yes",
        ],
    );
    // A restart that fails on the port its server just released leaves the
    // reason in the CLI's output but not what held the port: read that now, for
    // `ok_output` to quote.
    if rc != 0 {
        world.serve_host_state = Some(
            e2e_cucumber::host_state::capture_async()
                .await
                .render("after the failed restart"),
        );
    } else {
        world.serve_host_state = None;
    }
    record(world, stdout, stderr, rc);
}

#[when("the user activates the second runtime restarting services with confirmation")]
async fn activate_second_restart_services(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::RUNTIMES,
            cmd::runtimes::ACTIVATE,
            SECOND_KEY,
            "--restart-services",
            "--yes",
        ],
    );
    record(world, stdout, stderr, rc);
}

/// `--yes` approves a restart, so on its own it has nothing to approve; clap
/// refuses it at parse time (`requires = "restart_services"`).
#[when("the user tries to activate the first runtime with only --yes")]
async fn activate_first_with_only_yes(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, FIRST_KEY, "--yes"],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user tries to roll back with only --yes")]
async fn rollback_with_only_yes(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::ROLLBACK, "--yes"]);
    record(world, stdout, stderr, rc);
}

/// Re-runs the plain activation of whichever runtime is active now: the one
/// invocation that reads every server's record back without moving the runtime.
///
/// The endpoint check in the GPU scenario proves a server is serving; it cannot
/// prove WHICH runtime that server loaded. The reconciler refreshes every record
/// from the engine state before classifying it, and `refresh_from_engine_state`
/// adopts the runtime the ENGINE actually launched with, overwriting the pin the
/// restart wrote. So a respawn that came back on a runtime that does not resolve
/// to the activated one is named as left behind by this report, and one that came
/// back recording no runtime is named under `services_with_unrecorded_runtime` —
/// neither of which the restart's own `services_restarted: 1` line, written
/// before the record is re-read, can tell apart from a clean move. The
/// pin-before-restart order is not proven here; see the scenario's comment.
///
/// Not vacuous through a dead service: a service that is not live is skipped by
/// the reconciler and would also read as zero, but the scenario's endpoint check
/// fails first if the server is not serving.
#[when("the user re-activates that runtime")]
async fn reactivate_current_runtime(world: &mut E2eWorld) {
    let key = active_runtime_key(world);
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, &key]);
    record(world, stdout, stderr, rc);
}

#[when("the user tries to roll back restarting services without confirming")]
async fn rollback_restart_services_without_yes(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ROLLBACK, "--restart-services"],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user rolls back")]
async fn rollback(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::ROLLBACK]);
    record(world, stdout, stderr, rc);
}

#[when("the user activates a runtime with a selector that matches both only by letter case")]
async fn activate_by_case_only_selector(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, CASE_ONLY_SELECTOR],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user activates one of them by its exact key")]
async fn activate_upper_twin_exactly(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::ACTIVATE, UPPER_TWIN_KEY],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user lists the registered runtimes")]
async fn list_runtimes(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    record(world, stdout, stderr, rc);
}

/// The first runtime's id in upper case, which differs from the registered
/// `therock-release:gfx942` only in letter case.
fn first_runtime_id_in_other_case() -> String {
    format!("therock-release:{FIRST_FAMILY}").to_ascii_uppercase()
}

#[when("the user sets the default runtime to the first runtime's id in other letter case")]
async fn set_default_runtime_in_other_case(world: &mut E2eWorld) {
    let runtime_id = first_runtime_id_in_other_case();
    crate::run_rocm_ok(
        world,
        &[cmd::CONFIG, cmd::config::SET_DEFAULT_RUNTIME, &runtime_id],
    );
}

/// Runs with the scenario's command environment (none unless a Given step set
/// one), which this run consumes.
#[when("the user lists the registered runtimes as JSON")]
async fn list_runtimes_json(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::RUNTIMES, cmd::runtimes::LIST, "--json"]);
    record(world, stdout, stderr, rc);
}

#[when("the user uninstalls that runtime")]
async fn uninstall(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::UNINSTALL, FIRST_KEY, "--yes"],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user tries to uninstall that runtime without confirming")]
async fn uninstall_without_yes(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::UNINSTALL, FIRST_KEY]);
    record(world, stdout, stderr, rc);
}

/// Run `rocm runtimes uninstall` under a real terminal, wait for the
/// confirmation prompt and answer no. The piped runs here never reach the prompt
/// (no terminal, so the command is refused first: runtime-lifecycle-04).
#[when("the user is asked to confirm uninstalling that runtime on a real terminal and types no")]
async fn uninstall_declined_at_a_terminal(world: &mut E2eWorld) {
    use crate::e2e::tui_driver::{TuiSession, default_timeout};
    let mut session =
        TuiSession::spawn(world, &[cmd::RUNTIMES, cmd::runtimes::UNINSTALL, FIRST_KEY])
            .unwrap_or_else(|e| panic!("failed to run runtimes uninstall at a terminal: {e}"));
    session
        .wait_for_screen("Proceed with uninstall? [y/N]:", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the confirmation prompt never appeared: {e}"));
    session
        .send("no\r")
        .unwrap_or_else(|e| panic!("failed to answer the prompt: {e}"));
    let rc = session
        .wait_for_exit_code(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the CLI never exited after the answer: {e}"));
    world.cli_output = Some(session.screen_text());
    world.cli_rc = Some(rc);
    world.tui = Some(session);
}

#[when("the user dry-runs an uninstall of that runtime")]
async fn uninstall_dry_run(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::RUNTIMES,
            cmd::runtimes::UNINSTALL,
            FIRST_KEY,
            "--dry-run",
        ],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user imports the runtime")]
async fn import(world: &mut E2eWorld) {
    let path = world.model_name.clone().expect("no import manifest path");
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::IMPORT, &path]);
    record(world, stdout, stderr, rc);
}

#[when("the user imports the same runtime again")]
async fn import_again(world: &mut E2eWorld) {
    let path = world.model_name.clone().expect("no import manifest path");
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::IMPORT, &path]);
    record(world, stdout, stderr, rc);
}

#[when("the user imports it again allowing replacement")]
async fn import_replace(world: &mut E2eWorld) {
    let path = world.model_name.clone().expect("no import manifest path");
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::RUNTIMES, cmd::runtimes::IMPORT, &path, "--replace"],
    );
    record(world, stdout, stderr, rc);
}

// ── Then ───────────────────────────────────────────────────────────

#[then("the activation fails naming that runtime without its escape sequences")]
async fn activation_fails_naming_escaped_runtime(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "activating an unknown runtime must fail:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "installed runtime not found: {ESCAPED_RUNTIME_NAME_SHOWN}"
        )),
        "the report must name the runtime, its sequences removed:\n{stderr:?}"
    );
}

#[then("the error report carries no terminal control character")]
async fn error_report_has_no_control(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    let controls = stderr
        .chars()
        .filter(|character| character.is_control() && !matches!(character, '\n' | '\t'))
        .collect::<Vec<_>>();
    assert!(
        controls.is_empty(),
        "control characters {controls:?} in:\n{stderr:?}"
    );
    // The title the sequence carried goes with it rather than being printed.
    assert!(!stderr.contains("0;rocm"), "{stderr:?}");
}

#[then("that runtime becomes active having changed from nothing")]
async fn active_changed_from_nothing(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime activated") && out.contains(&format!("runtime_key: {FIRST_KEY}")),
        "expected {FIRST_KEY} activated, got:\n{out}"
    );
    assert!(
        out.contains("changed_from_runtime_key: <unset>"),
        "expected no previous runtime, got:\n{out}"
    );
    assert!(
        !out.contains("rocm runtimes rollback"),
        "no previous runtime is recorded, so rollback would hard-error; \
         must not hint at a command that immediately fails:\n{out}"
    );
}

#[then("that runtime becomes active having changed from the first")]
async fn active_changed_from_first(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime activated") && out.contains(&format!("runtime_key: {SECOND_KEY}")),
        "expected {SECOND_KEY} activated, got:\n{out}"
    );
    assert!(
        out.contains(&format!("changed_from_runtime_key: {FIRST_KEY}")),
        "expected previous runtime {FIRST_KEY}, got:\n{out}"
    );
    assert!(
        out.contains("next step: if this causes problems, run `rocm runtimes rollback`"),
        "a previous runtime is recorded, so the built binary should hint at rollback as a \
         recovery path, got:\n{out}"
    );
}

#[then("the first runtime is active again")]
async fn first_active_again(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime rolled back") && out.contains(&format!("runtime_key: {FIRST_KEY}")),
        "expected rollback to {FIRST_KEY}, got:\n{out}"
    );
}

#[then("the report says the runtime did not change")]
async fn report_says_runtime_unchanged(world: &mut E2eWorld) {
    let out = ok_output(world);
    // The rollback target is retained, so the report could be tempted to name it
    // here; it must not, because the user has not left the runtime they are on.
    assert!(
        out.contains("  changed_from_runtime_key: <unchanged>"),
        "re-selecting the runtime already in use changed nothing, and the report \
         must say so, got:\n{out}"
    );
    assert!(
        !out.contains(&format!("changed_from_runtime_key: {FIRST_KEY}")),
        "the report must not claim the user came from {FIRST_KEY}, got:\n{out}"
    );
}

#[then("the second runtime is still the one in use")]
async fn second_still_active(world: &mut E2eWorld) {
    let listing = crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    assert!(
        listing.contains(&format!("* {SECOND_KEY}")),
        "expected {SECOND_KEY} to still be the runtime in use, got:\n{listing}"
    );
}

#[then("the first runtime is still the rollback target")]
async fn first_still_rollback_target(world: &mut E2eWorld) {
    let listing = crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    assert!(
        listing.contains(&format!("- {FIRST_KEY}")),
        "re-selecting the runtime already in use is a no-op for the user, so it must not \
         discard the rollback target the previous activation promised; expected {FIRST_KEY} \
         still marked as the rollback target, got:\n{listing}"
    );
}

#[then("its registry entry is removed")]
async fn registry_removed(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime removed") && out.contains("registry_removed:"),
        "expected the registry entry removed, got:\n{out}"
    );
    let entry = registry_dir(world).join(format!("{FIRST_KEY}.json"));
    assert!(
        !entry.exists(),
        "registry entry still present: {}",
        entry.display()
    );
}

#[then("its external folder is left in place")]
async fn folder_left(world: &mut E2eWorld) {
    let out = world.cli_output.clone().unwrap_or_default();
    assert!(
        out.contains("folder_removed: no")
            && out.contains("existing external runtime folder was left untouched"),
        "expected the external folder to be left, got:\n{out}"
    );
    let install_root = world
        .model_name
        .as_deref()
        .expect("no install root recorded");
    assert!(
        Path::new(install_root).is_dir(),
        "external runtime folder was removed: {install_root}"
    );
}

#[then("the runtime is registered as read-only")]
async fn imported_readonly(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime imported") && out.contains("mode: read-only"),
        "expected a read-only import, got:\n{out}"
    );
}

/// What an import creates on disk: the registry entry, and nothing in the
/// folder it points at. The manifest ROCm CLI keeps in an install root is its
/// proof that it owns the folder, and an imported runtime is somebody else's.
/// Unit tests cover the same file set for adopt and setup recovery, which no
/// scenario reaches without a Python environment to probe.
#[then("the registry records the import and its folder gains no manifest file")]
async fn import_writes_registry_entry_only(world: &mut E2eWorld) {
    let entry = registry_dir(world).join(format!("{IMPORT_KEY}.json"));
    assert!(
        entry.is_file(),
        "expected a registry entry at {}",
        entry.display()
    );
    let sidecar = import_install_root(world).join(".rocm-cli-runtime.json");
    assert!(
        !sidecar.exists(),
        "an import must not write into the folder it registers: {}",
        sidecar.display()
    );
}

#[then("the CLI refuses because it already exists")]
async fn import_duplicate_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert!(
        rc != 0,
        "expected refusal, got rc=0:\n{}",
        world.stdout_and_stderr()
    );
    assert!(
        world.stdout_and_stderr().contains("already exists")
            && world.stdout_and_stderr().contains("--replace"),
        "expected a duplicate-registry error mentioning --replace, got:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the import succeeds")]
async fn import_succeeds(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime imported"),
        "expected the replace import to succeed, got:\n{out}"
    );
}

#[then("the listing explains the active and rollback markers")]
async fn listing_explains_markers(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("legend: * = active, - = rollback target"),
        "expected the marker legend, got:\n{out}"
    );
}

#[then("the CLI refuses and names both runtimes")]
async fn refuses_naming_both_twins(world: &mut E2eWorld) {
    let out = world.stdout_and_stderr();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "a selector matching two runtimes only by letter case must not succeed:\n{out}"
    );
    assert!(
        out.contains("differ only in letter case"),
        "expected the case-ambiguity refusal, got:\n{out}"
    );
    // The advice is "name one of them exactly", so both exact keys must be on
    // screen for the user to follow it.
    for key in [LOWER_TWIN_KEY, UPPER_TWIN_KEY] {
        assert!(
            out.contains(key),
            "the refusal must name `{key}` so the user can pick it exactly:\n{out}"
        );
    }
}

/// The refusal has to leave the registry as it was. Read back through
/// `runtimes list` rather than trusting the error alone: a refusal printed after
/// a partial activation would still read as a refusal.
#[then("no runtime is active")]
async fn no_runtime_active(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    assert_eq!(rc, 0, "runtimes list failed:\n{stdout}\n{stderr}");
    assert!(
        !stdout
            .lines()
            .any(|line| line.trim_start().starts_with("* ")),
        "the refused activation must not have activated anything:\n{stdout}"
    );
}

/// The remediation the refusal names actually works: the exact key activates
/// that runtime, and only that one.
#[then("that exact runtime becomes active")]
async fn exact_twin_active(world: &mut E2eWorld) {
    let _ = ok_output(world);
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    assert_eq!(rc, 0, "runtimes list failed:\n{stdout}\n{stderr}");
    assert!(
        stdout.contains(&format!("* {UPPER_TWIN_KEY}")),
        "expected {UPPER_TWIN_KEY} active after naming it exactly:\n{stdout}"
    );
    assert!(
        !stdout.contains(&format!("* {LOWER_TWIN_KEY}")),
        "its case twin must not be the active one:\n{stdout}"
    );
}

#[then("the first runtime is marked active")]
async fn first_marked_active(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains(&format!("* {FIRST_KEY}")),
        "expected {FIRST_KEY} marked active, got:\n{out}"
    );
}

#[then("the second runtime is marked as the rollback target")]
async fn second_marked_rollback(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains(&format!("- {SECOND_KEY}")),
        "expected {SECOND_KEY} marked as rollback target, got:\n{out}"
    );
}

/// The whole of stdout parsed as one JSON value: `serde_json::from_str` refuses
/// anything but whitespace after the value, so a stray line before or after the
/// document fails here rather than in a script that pipes it.
fn listing_json(world: &E2eWorld) -> serde_json::Value {
    let out = ok_output(world);
    serde_json::from_str(&out).unwrap_or_else(|error| {
        panic!(
            "stdout is not one JSON document ({error}):\n{}",
            world.stdout_and_stderr()
        )
    })
}

/// The `runtime_key` of every listed runtime whose boolean `flag` is set.
/// Every runtime must carry `flag` as a boolean: read through `runtime[flag]`
/// alone, a missing or renamed field would count as `false` and an assertion
/// that nothing is flagged would still pass.
fn listed_keys_with(listing: &serde_json::Value, flag: &str) -> Vec<String> {
    listing["runtimes"]
        .as_array()
        .unwrap_or_else(|| panic!("`runtimes` is not an array:\n{listing:#}"))
        .iter()
        .filter(|runtime| {
            runtime
                .get(flag)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or_else(|| panic!("a runtime has no boolean `{flag}`:\n{listing:#}"))
        })
        .map(|runtime| {
            runtime["runtime_key"]
                .as_str()
                .unwrap_or_else(|| panic!("a runtime has no runtime_key:\n{listing:#}"))
                .to_owned()
        })
        .collect()
}

/// The `runtime_key`s of the runtime rows the text form of `runtimes list`
/// marks with `glyph`, in listing order. A row is exactly what the CLI's
/// `write_marked_row` prints under `installed:`: two spaces, the marker, a
/// space, then `<runtime_key> runtime_id=...`. Anchoring on that layout keeps a
/// legend, status or path line that happens to start with `- ` from counting.
fn text_rows_marked(text: &str, glyph: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.strip_prefix(&format!("  {glyph} ")))
        .filter_map(|row| {
            let (key, rest) = row.split_once(' ')?;
            rest.starts_with("runtime_id=").then(|| key.to_owned())
        })
        .collect()
}

#[then("the output is a single JSON document and nothing else")]
async fn output_is_one_json_document(world: &mut E2eWorld) {
    let listing = listing_json(world);
    assert!(
        listing.is_object(),
        "expected a JSON object, got:\n{listing:#}"
    );
    let out = world.cli_output.as_deref().unwrap_or_default();
    assert!(
        out.starts_with('{'),
        "stdout must start with the document itself, got {out:?}"
    );
    assert!(
        out.ends_with('\n') && !out.ends_with("\n\n"),
        "the document must end with exactly one newline, got {out:?}"
    );
}

/// `key` is present in `value` and `null`. `value[key]` alone reads a missing
/// key as `null` too, so it would not notice the key being dropped.
fn assert_null_field(value: &serde_json::Value, key: &str) {
    assert_eq!(
        value.as_object().and_then(|object| object.get(key)),
        Some(&serde_json::Value::Null),
        "`{key}` must be present and null:\n{value:#}"
    );
}

/// The listed runtime whose `runtime_key` is `key`.
fn listed_runtime<'a>(listing: &'a serde_json::Value, key: &str) -> &'a serde_json::Value {
    listing["runtimes"]
        .as_array()
        .unwrap_or_else(|| panic!("`runtimes` is not an array:\n{listing:#}"))
        .iter()
        .find(|runtime| runtime["runtime_key"] == key)
        .unwrap_or_else(|| panic!("{key} is not listed:\n{listing:#}"))
}

/// Both planted runtimes, each with the values `plant_runtime` recorded in its
/// manifest, and nothing else. The listing's order is not checked here: both
/// share one install time, so the order rests on the `runtime_key` tie-break,
/// which the unit tests
/// `runtimes_list_json_has_exactly_the_documented_fields_newest_install_first`
/// and `registry_sort_is_newest_install_first_then_by_key` pin.
#[then("the JSON lists both runtimes with their recorded values")]
async fn json_lists_both_runtimes(world: &mut E2eWorld) {
    let listing = listing_json(world);
    let mut listed: Vec<&str> = listing["runtimes"]
        .as_array()
        .expect("`runtimes` is an array")
        .iter()
        .map(|runtime| runtime["runtime_key"].as_str().unwrap_or_default())
        .collect();
    listed.sort_unstable();
    let mut expected = [FIRST_KEY, SECOND_KEY];
    expected.sort_unstable();
    assert_eq!(listed, expected, "{listing:#}");
    for (key, family) in [(FIRST_KEY, FIRST_FAMILY), (SECOND_KEY, SECOND_FAMILY)] {
        let runtime = listed_runtime(&listing, key);
        assert_eq!(
            runtime["runtime_id"],
            format!("therock-release:{family}"),
            "{key}"
        );
        assert_eq!(runtime["family"], family, "{key}");
        assert_eq!(runtime["format"], "tarball", "{key}");
        // As recorded, not the text's display form with the build date.
        assert_eq!(runtime["version"], PLANTED_VERSION, "{key}");
        assert_eq!(runtime["mode"], "read-only", "{key}");
        assert_eq!(runtime["status"], "ready", "{key}");
        assert_null_field(runtime, "unusable_reason");
        // The planted manifest has no `devel` field, which the CLI reads as
        // a legacy install that included the toolchain.
        assert_eq!(runtime["toolchain"], "included", "{key}");
        let install_root = runtime["install_root"]
            .as_str()
            .unwrap_or_else(|| panic!("{key} has no install_root:\n{listing:#}"));
        assert_eq!(
            Path::new(install_root),
            planted_install_root(world, family),
            "{key}"
        );
    }
}

#[then("the JSON marks the second runtime active and the first as the rollback target")]
async fn json_marks_active_and_rollback(world: &mut E2eWorld) {
    let listing = listing_json(world);
    assert_eq!(
        listed_keys_with(&listing, "active"),
        [SECOND_KEY],
        "{listing:#}"
    );
    assert_eq!(
        listed_keys_with(&listing, "rollback_target"),
        [FIRST_KEY],
        "{listing:#}"
    );
    assert_eq!(listing["active_runtime_key"], SECOND_KEY, "{listing:#}");
    assert_eq!(listing["previous_runtime_key"], FIRST_KEY, "{listing:#}");
    // A healthy state reports no problem, in either form.
    assert_null_field(&listing, "active_problem");
    let text = crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    assert!(
        !text.contains("active_status:"),
        "a healthy listing must print no active_status line:\n{text}"
    );
}

#[then("the JSON lists no runtimes and no active runtime")]
async fn json_lists_nothing(world: &mut E2eWorld) {
    let listing = listing_json(world);
    assert_eq!(listing["runtimes"], serde_json::json!([]), "{listing:#}");
    for unset in [
        "default_runtime_id",
        "active_runtime_key",
        "previous_runtime_key",
        "active_problem",
    ] {
        assert_null_field(&listing, unset);
    }
    // The paths are reported even with nothing registered, and each is the
    // isolated data dir's own: swapping the two would fail here.
    let runtimes_dir = registry_dir(world)
        .parent()
        .expect("the registry has a parent")
        .to_path_buf();
    for (field, expected) in [
        ("registry", registry_dir(world)),
        ("marker", runtimes_dir.join("active.json")),
    ] {
        let reported = listing
            .get(field)
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("`{field}` is not a path:\n{listing:#}"));
        assert_eq!(Path::new(reported), expected, "`{field}`:\n{listing:#}");
    }
}

/// Lists the same state as text and compares its `*`/`-` rows with the JSON
/// flags just read, so the two forms are shown to agree, not assumed to.
#[then("the text listing marks the same runtimes as the JSON")]
async fn text_marks_match_json(world: &mut E2eWorld) {
    let listing = listing_json(world);
    let text = crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    let active = listed_keys_with(&listing, "active");
    // Two empty lists agree too; this step is only evidence where something is
    // active.
    assert!(
        !active.is_empty(),
        "the JSON marks no runtime active, so there is nothing to compare:\n{listing:#}"
    );
    // The text has one marker column and gives it to `*` when a runtime is
    // both active and the rollback target, so `-` shows only the others.
    let rollback_only: Vec<String> = listed_keys_with(&listing, "rollback_target")
        .into_iter()
        .filter(|key| !active.contains(key))
        .collect();
    assert_eq!(text_rows_marked(&text, "*"), active, "{text}");
    assert_eq!(text_rows_marked(&text, "-"), rollback_only, "{text}");
}

#[then("the JSON shows the default runtime as typed and no active runtime key")]
async fn json_shows_default_as_typed(world: &mut E2eWorld) {
    let listing = listing_json(world);
    assert_eq!(
        listing["default_runtime_id"],
        first_runtime_id_in_other_case(),
        "{listing:#}"
    );
    assert_null_field(&listing, "active_runtime_key");
}

#[then("the JSON marks only the first runtime active and reports no problem")]
async fn json_marks_first_active_without_problem(world: &mut E2eWorld) {
    let listing = listing_json(world);
    assert_eq!(
        listed_keys_with(&listing, "active"),
        [FIRST_KEY],
        "{listing:#}"
    );
    assert_null_field(&listing, "active_problem");
}

#[then("the JSON marks only the second runtime active")]
async fn json_marks_only_second_active(world: &mut E2eWorld) {
    let listing = listing_json(world);
    assert_eq!(
        listed_keys_with(&listing, "active"),
        [SECOND_KEY],
        "{listing:#}"
    );
}

/// The install root `rocm examine --json` reports (`summary.active_runtime_root`)
/// for the active runtime, which comes from the resolver the commands use.
fn examined_active_runtime_root(world: &E2eWorld) -> PathBuf {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::EXAMINE, "--framework", "skip", "--json"]);
    assert_eq!(rc, 0, "examine failed:\n{stdout}\n{stderr}");
    let examined: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|error| panic!("examine --json is not JSON ({error}):\n{stdout}"));
    let root = examined["summary"]["active_runtime_root"]
        .as_str()
        .unwrap_or_else(|| panic!("examine reports no active runtime root:\n{examined:#}"));
    PathBuf::from(root)
}

#[then("examine reports the first runtime as the active one")]
async fn examine_reports_first_active(world: &mut E2eWorld) {
    assert_eq!(
        examined_active_runtime_root(world),
        planted_install_root(world, FIRST_FAMILY)
    );
}

#[then("examine reports the second runtime as the active one")]
async fn examine_reports_second_active(world: &mut E2eWorld) {
    assert_eq!(
        examined_active_runtime_root(world),
        planted_install_root(world, SECOND_FAMILY)
    );
}

#[then("the text listing says the active runtime key has no registered runtime")]
async fn text_reports_missing_active_key(world: &mut E2eWorld) {
    let key = config_active_runtime_key(world).expect("the config names an active runtime key");
    let text = crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    let status: Vec<&str> = text
        .lines()
        .map(str::trim_start)
        .filter(|line| line.starts_with("active_status:"))
        .collect();
    assert_eq!(
        status,
        [format!(
            "active_status: missing manifest for active_runtime_key={key}"
        )],
        "{text}"
    );
}

#[then("the text listing marks the first runtime active with no active_status line")]
async fn text_marks_first_active_without_status(world: &mut E2eWorld) {
    let text = crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    assert_eq!(text_rows_marked(&text, "*"), [FIRST_KEY], "{text}");
    assert!(
        !text.contains("active_status:"),
        "the runtime it marks active must not also be reported missing:\n{text}"
    );
}

#[then("the JSON reports the first runtime unusable because its folder is missing")]
async fn json_reports_first_unusable(world: &mut E2eWorld) {
    let listing = listing_json(world);
    let runtime = listed_runtime(&listing, FIRST_KEY);
    assert_eq!(runtime["status"], "unusable", "{listing:#}");
    // The reason is prose for a person, not a code; it is the message
    // activation refuses with, naming the folder that is gone.
    let folder = planted_install_root(world, FIRST_FAMILY);
    assert_eq!(
        runtime["unusable_reason"],
        format!("install root is missing: {}", folder.display()),
        "{listing:#}"
    );
}

#[then("the JSON reports the second runtime ready")]
async fn json_reports_second_ready(world: &mut E2eWorld) {
    let listing = listing_json(world);
    let runtime = listed_runtime(&listing, SECOND_KEY);
    assert_eq!(runtime["status"], "ready", "{listing:#}");
    assert_null_field(runtime, "unusable_reason");
}

/// Names the key the config holds, read back from the config file, and checks
/// that no listed runtime has it in any letter case.
#[then("the JSON reports that the active runtime key has no registered runtime")]
async fn json_reports_missing_active_manifest(world: &mut E2eWorld) {
    let listing = listing_json(world);
    let key = config_active_runtime_key(world).expect("the config names an active runtime key");
    assert_eq!(
        listing["active_problem"],
        serde_json::json!({"kind": "missing_manifest_for_key", "runtime_key": key}),
        "{listing:#}"
    );
    assert_eq!(listing["active_runtime_key"], key.as_str(), "{listing:#}");
    let listed: Vec<&str> = listing["runtimes"]
        .as_array()
        .expect("`runtimes` is an array")
        .iter()
        .filter_map(|runtime| runtime["runtime_key"].as_str())
        .collect();
    assert!(
        !listed
            .iter()
            .any(|listed| listed.eq_ignore_ascii_case(&key)),
        "`{key}` is registered after all:\n{listing:#}"
    );
}

/// The failure half of the JSON rules in docs/json-output.md: exit 1 and an
/// empty stdout, so a script that reads stdout cannot mistake the failure for a
/// listing.
#[then("the list fails with nothing printed on stdout")]
async fn list_fails_with_empty_stdout(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert_eq!(world.cli_rc, Some(1), "stderr:\n{stderr}");
    assert_eq!(
        world.cli_output.as_deref(),
        Some(""),
        "stdout must be empty when the list fails; stderr:\n{stderr}"
    );
}

/// The error is the plain text a person reads, not a JSON error document, and
/// it names the entry that could not be read so the user knows what to repair.
#[then("the error on stderr is plain text naming the unreadable registry entry")]
async fn stderr_names_unreadable_entry(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        serde_json::from_str::<serde_json::Value>(stderr.trim()).is_err(),
        "the error must not be a JSON document:\n{stderr}"
    );
    let entry = registry_dir(world).join(format!("{FIRST_KEY}.json"));
    assert!(
        stderr.contains(&format!("failed to read {}", entry.display())),
        "stderr must name {}:\n{stderr}",
        entry.display()
    );
}

#[then("the JSON marks no runtime active")]
async fn json_marks_none_active(world: &mut E2eWorld) {
    let listing = listing_json(world);
    assert!(
        listed_keys_with(&listing, "active").is_empty(),
        "{listing:#}"
    );
}

#[then("the CLI refuses and requires --yes")]
async fn uninstall_refused_without_yes(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    // `rocm runtimes uninstall --help` promises exit 1 for this refusal.
    assert_eq!(
        rc,
        1,
        "expected a refusal with exit 1:\n{}",
        world.stdout_and_stderr()
    );
    assert!(
        world.stdout_and_stderr().contains("requires --yes"),
        "expected a --yes-required error, got:\n{}",
        world.stdout_and_stderr()
    );
    let entry = registry_dir(world).join(format!("{FIRST_KEY}.json"));
    assert!(
        entry.exists(),
        "registry entry must survive a refused uninstall: {}",
        entry.display()
    );
}

#[then("the runtime uninstall is reported as cancelled")]
async fn runtime_uninstall_reported_cancelled(world: &mut E2eWorld) {
    let screen = world.cli_output.clone().unwrap_or_default();
    assert!(
        screen
            .lines()
            .any(|line| line.trim_end() == "runtime uninstall cancelled"),
        "expected a `runtime uninstall cancelled` line on its own:\n{screen}"
    );
}

#[then("the runtime's registry entry is still there")]
async fn runtime_registry_entry_still_there(world: &mut E2eWorld) {
    let entry = registry_dir(world).join(format!("{FIRST_KEY}.json"));
    assert!(
        entry.exists(),
        "a declined uninstall removed the registry entry: {}",
        entry.display()
    );
}

#[then("the dry run reports the plan without confirming or changing anything")]
async fn uninstall_dry_run_reports_plan(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("runtime uninstall plan") && out.contains("dry run: no changes made"),
        "expected a dry-run plan with no changes made, got:\n{out}"
    );
    let entry = registry_dir(world).join(format!("{FIRST_KEY}.json"));
    assert!(
        entry.exists(),
        "registry entry must survive a dry-run uninstall: {}",
        entry.display()
    );
}

#[then("the activation reports no local server left on a previous runtime")]
async fn activation_reports_no_stale_services(world: &mut E2eWorld) {
    let out = ok_output(world);
    // The count is printed even at zero, which is the whole point: "looked, and
    // there is nothing on the previous runtime" has to be distinguishable from a
    // report that never looked.
    assert!(
        out.contains("  services_on_previous_runtime: 0"),
        "every live server is on the runtime being activated, so nothing is \
         left behind and the count must be 0, got:\n{out}"
    );
    assert!(
        ids_listed_under(&out, "services_on_previous_runtime").is_empty(),
        "a server already on the activated runtime must not be listed as left \
         behind, got:\n{out}"
    );
}

#[then("the activation reports no local server with an unrecorded runtime")]
async fn activation_reports_no_unrecorded_services(world: &mut E2eWorld) {
    let out = ok_output(world);
    // The line is only printed when a live server's record names no runtime, so
    // its absence is the claim.
    assert!(
        !out.contains("services_with_unrecorded_runtime"),
        "a restart re-pins the record, so the runtime it names must be readable \
         back — an unrecorded runtime here means the respawn lost it:\n{out}"
    );
}

#[then("the activation names the local server left on the first runtime")]
async fn activation_names_stale_service(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        out.contains("  services_on_previous_runtime: 1"),
        "one live server still records {FIRST_KEY}, got:\n{out}"
    );
    // Not just a count, but WHICH server, on WHICH engine, still serving on
    // WHICH runtime — none of which a fixed note could say.
    assert!(
        out.contains(&format!(
            "    - {SERVICE_ID} engine={SERVICE_ENGINE} recorded_runtime={FIRST_KEY}"
        )),
        "expected the left-behind server to be named with its engine and \
         recorded runtime, got:\n{out}"
    );
    assert!(
        out.contains("note: those keep serving on their recorded runtime until they are restarted"),
        "expected the note to follow the named server, got:\n{out}"
    );
}

#[then("the activation does not print a fixed note about running services")]
async fn activation_drops_the_old_fixed_note(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert!(
        !out.contains("running services keep their recorded runtime"),
        "a fixed note is printed whether or not any server exists and says \
         nothing about real state; the report must come from the service \
         records alone, got:\n{out}"
    );
}

#[then("the activation exits 0 and reports the service as restarted")]
async fn activation_names_restarted_service(world: &mut E2eWorld) {
    let out = ok_output(world);
    // The respawn is what this step asserts. Whether the server had already
    // answered an inference request when the restart stopped waiting depends on
    // how long the model takes to load, so a server still loading is listed under
    // `services_restarted_not_yet_serving` rather than `services_restarted`; the
    // next steps are what wait for it to serve.
    let confirmed = ids_listed_under(&out, "services_restarted");
    let loading = ids_listed_under(&out, "services_restarted_not_yet_serving");
    let listed: Vec<&str> = confirmed.into_iter().chain(loading).collect();
    // The count alone would be satisfied by any id. The CLI generated this
    // server's id, so it is read back from the service records and the one entry
    // listed has to be that one.
    let recorded = recorded_service_ids(world);
    assert!(
        matches!(listed.as_slice(), [id] if recorded.iter().any(|known| known.as_str() == *id)),
        "expected the one restarted entry to be the recorded service \
         (recorded: {recorded:?}, listed: {listed:?}), got:\n{out}"
    );
}

#[then("the model endpoint responds after the restart")]
async fn model_endpoint_responds_after_restart(world: &mut E2eWorld) {
    let model = world
        .model_name
        .as_deref()
        .expect("no model name recorded by setup_gpu_model")
        .to_owned();
    let endpoint = world
        .endpoint
        .as_deref()
        .expect("no endpoint recorded by setup_gpu_model")
        .to_owned();
    // The endpoint itself, not `rocm services list`: the list prints the record
    // whatever state the process is in, so it stays green for a server the
    // restart took down — which is the one outcome this scenario exists to rule
    // out. Waiting on the same `/v1/models` signal every serve scenario waits on
    // asserts the respawned engine actually reloaded the model and is serving it.
    let models_url = format!("{endpoint}/models");
    let ready = crate::e2e::serving_steps::model_is_ready(
        &models_url,
        Some(crate::e2e::serving_steps::ready_substr_for(&model)),
        crate::e2e::serving_steps::serve_timeout_for(world),
    )
    .await;
    let (services, _, _) = crate::run_rocm(world, &[cmd::SERVICES, cmd::services::LIST]);
    assert!(
        ready,
        "{models_url} never served {model} after the restart moved it onto the \
         newly active runtime; services list:\n{services}"
    );
}

#[then(
    "the activation is refused, saying the switch was not made, and the first runtime is still active"
)]
async fn activation_refused_leaves_runtime_alone(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert!(
        rc != 0,
        "reading the services is what fails, and it happens before either \
         write, so the activation must be refused outright:\n{}",
        world.stdout_and_stderr()
    );
    // The refusal has to tell the user what did not happen. Without the context
    // the bare read error ("failed to read ...unreadable.json") says nothing about
    // whether the switch was made; the files below are what prove it was not.
    let expected = format!(
        "the local server records could not be read, so the switch to `{SECOND_KEY}` was \
         not made and the previously active runtime is unchanged"
    );
    assert!(
        world.stdout_and_stderr().contains(&expected),
        "expected the refusal to say the switch was not made, got:\n{}",
        world.stdout_and_stderr()
    );
    // Both files, not the printed output. The marker is what the next serve
    // resolves through, but asserting it alone would not notice the failure this
    // ordering exists to prevent: move the services read below the config write
    // and the config names the new runtime while the marker still names the old
    // one, which is precisely the half-applied state — and a marker-only check
    // stays green through it.
    assert_eq!(
        active_runtime_key(world),
        FIRST_KEY,
        "a refused activation must leave the previous runtime fully in place — \
         a marker naming the new runtime while the switch failed is exactly the \
         half-applied state this path exists to prevent:\n{}",
        world.stdout_and_stderr()
    );
    assert_eq!(
        config_active_runtime_key(world).as_deref(),
        Some(FIRST_KEY),
        "the services are read before either write, so a refusal must leave the \
         config untouched too — a config naming the new runtime while the marker \
         names the old one is the pair disagreeing:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the CLI refuses the restart naming rollback and the second runtime stays active")]
async fn rollback_restart_refused_without_yes(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert!(
        rc != 0,
        "expected refusal, got rc=0:\n{}",
        world.stdout_and_stderr()
    );
    // The `rollback` form, not the `activate` one. The hint is built from a
    // per-command string, so naming the wrong command is the one error it can
    // make — and re-running the `activate` form here would switch the runtime
    // rather than restore it.
    assert!(
        world
            .stdout_and_stderr()
            .contains("Try: rocm runtimes rollback --restart-services --yes"),
        "expected the refusal to name the command the user actually ran, got:\n{}",
        world.stdout_and_stderr()
    );
    // Refused before the switch: the guard runs above `rollback_runtime`, and
    // moving it below would roll back and then decline the restarts.
    let active = active_runtime_key(world);
    assert_eq!(
        active,
        SECOND_KEY,
        "a refused --restart-services rollback must leave the active runtime \
         where it was:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the CLI refuses the restart and the second runtime stays active")]
async fn restart_services_refused_without_yes(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert!(
        rc != 0,
        "expected refusal, got rc=0:\n{}",
        world.stdout_and_stderr()
    );
    assert!(
        world.stdout_and_stderr().contains("requires --yes"),
        "expected a --yes-required error, got:\n{}",
        world.stdout_and_stderr()
    );
    // The runtime the user typed, not a literal `<runtime_key>`: the hint is
    // only useful if it can be pasted straight back.
    assert!(
        world.stdout_and_stderr().contains(&format!(
            "Try: rocm runtimes activate {FIRST_KEY} --restart-services --yes"
        )),
        "expected the refusal to spell out the approved command with the \
         runtime the user asked for, got:\n{}",
        world.stdout_and_stderr()
    );
    // The refusal is checked before anything is written, so the switch itself
    // must not have happened: a user who is told "no" must not find the runtime
    // already changed under them, with only the restarts declined.
    let active = active_runtime_key(world);
    assert_eq!(
        active,
        SECOND_KEY,
        "a refused --restart-services activation must leave the previously \
         active runtime in place:\n{}",
        world.stdout_and_stderr()
    );
}

// ── Helpers ────────────────────────────────────────────────────────

/// Rewrite every managed-service record's `runtime_id` (and the matching field
/// in the engine state file) to a placeholder that does not match any installed
/// runtime key.
///
/// Two files carry the runtime key for each service:
///
/// - The service record JSON (`<data>/services/<id>.json`) holds `runtime_id`.
/// - The engine state file (`<data>/engines/<engine>/state/<id>.json`) holds
///   `requested_runtime_id`, which `refresh_from_engine_state` adopts into the
///   record on every `load_managed_services` call, overwriting `runtime_id`.
///
/// Both must be updated so the modification survives the refresh that
/// `reconcile_services_for_runtime` triggers before deciding which services are
/// stale. The service record JSON's `engine_state_path` field names the state
/// file's absolute path, so there is no need to guess it.
fn mark_services_on_other_runtime(world: &E2eWorld) {
    const PLACEHOLDER: &str = "other-runtime";
    let folder = services_dir(world);
    let entries = std::fs::read_dir(&folder)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", folder.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        // Only JSON files can be service records; skip logs and key files. The
        // engine state files live outside this folder, so a `service_id` is what
        // tells a record from any other JSON that happens to be here.
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        let Some(obj) = value.as_object_mut() else {
            continue;
        };
        if !obj.contains_key("service_id") {
            continue;
        }
        // The state file is rewritten from the path the record names, so it is
        // read out of `obj` before the record is rewritten below.
        if let Some(state_path) = obj.get("engine_state_path").and_then(|v| v.as_str()) {
            rewrite_engine_state_runtime(Path::new(state_path), PLACEHOLDER);
        }
        // Rewrite the service record.
        obj.insert(
            "runtime_id".to_owned(),
            serde_json::Value::String(PLACEHOLDER.to_owned()),
        );
        if let Ok(json) = serde_json::to_string_pretty(&value) {
            std::fs::write(&path, json)
                .unwrap_or_else(|error| panic!("failed to write {}: {error}", path.display()));
        }
    }
}

/// Point one engine state file's recorded runtime at `placeholder`.
///
/// Split out of `mark_services_on_other_runtime` rather than nested inside it:
/// the chain of reads is four deep, and `clippy::collapsible_if` rejects it as
/// written. Best effort — a state file that is missing, unparseable, or not a
/// JSON object is left alone, and the caller's record rewrite still stands. The
/// scenario's own assertions report the resulting mismatch with the CLI output
/// attached, which is more useful than a panic here that would hide it.
fn rewrite_engine_state_runtime(state_path: &Path, placeholder: &str) {
    let Ok(state_text) = std::fs::read_to_string(state_path) else {
        return;
    };
    let Ok(mut state_val) = serde_json::from_str::<serde_json::Value>(&state_text) else {
        return;
    };
    let Some(state_obj) = state_val.as_object_mut() else {
        return;
    };
    state_obj.insert(
        "requested_runtime_id".to_owned(),
        serde_json::Value::String(placeholder.to_owned()),
    );
    state_obj.insert(
        "runtime_id".to_owned(),
        serde_json::Value::String(placeholder.to_owned()),
    );
    if let Ok(json) = serde_json::to_string_pretty(&state_val) {
        let _ = std::fs::write(state_path, json);
    }
}

fn record(world: &mut E2eWorld, stdout: String, stderr: String, rc: i32) {
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

fn ok_output(world: &E2eWorld) -> String {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert_eq!(
        rc,
        0,
        "expected success, got rc={rc}:\n{}{}",
        world.stdout_and_stderr(),
        world
            .serve_host_state
            .as_deref()
            .map_or_else(String::new, |state| format!("\n{state}"))
    );
    world.cli_output.clone().unwrap_or_default()
}

#[then("the activation is refused and the config still names the first runtime")]
async fn failed_marker_write_rolls_the_config_back(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert!(
        rc != 0,
        "the marker write failed, so the activation did not complete and must \
         not report success:\n{}",
        world.stdout_and_stderr()
    );
    // The config is written before the marker. If the restore did not run it
    // would still name the second runtime while the marker names neither —
    // the half-applied state the snapshot exists to undo.
    assert_eq!(
        config_active_runtime_key(world).as_deref(),
        Some(FIRST_KEY),
        "a failed marker write must roll the config back to the runtime that \
         was active before it:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the activation counts the server under services_with_unrecorded_runtime")]
async fn activation_counts_unrecorded_runtime_service(world: &mut E2eWorld) {
    // `ok_output`, not `combined`: an unrecorded runtime is reported, never a
    // reason to refuse, so the activation must still succeed.
    let output = ok_output(world);
    assert!(
        output.contains("services_with_unrecorded_runtime: 1"),
        "a live server whose record names no runtime must be counted apart \
         rather than folded into the stale count:\n{output}"
    );
    assert!(
        output.contains("services_on_previous_runtime: 0"),
        "a server with no recorded runtime is not known to be on the previous \
         one, so it must not be counted there:\n{output}"
    );
    assert!(
        output.contains("recorded_runtime=<unset>"),
        "the entry must say the runtime is unset rather than naming one:\n{output}"
    );
}

#[then("the CLI refuses the bare --yes and names --restart-services")]
async fn bare_yes_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert!(
        rc != 0,
        "`--yes` with nothing to approve must be refused, got rc=0:\n{}",
        world.stdout_and_stderr()
    );
    assert!(
        world.stdout_and_stderr().contains("--restart-services"),
        "the refusal must name the flag `--yes` depends on, got:\n{}",
        world.stdout_and_stderr()
    );
    // The state the callers' next steps check is what proves nothing ran: a
    // refusal printed after a switch would read the same.
    assert!(
        !world.stdout_and_stderr().contains("runtime activated")
            && !world.stdout_and_stderr().contains("runtime rolled back"),
        "a refused command must not report a switch:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the activation fails naming the server it could not restart")]
async fn activation_fails_naming_unrestarted_server(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    let out = world.cli_output.clone().unwrap_or_default();
    assert!(
        rc != 0,
        "a requested restart that did not happen must fail the command:\n{}",
        world.stdout_and_stderr()
    );
    assert!(
        out.contains("  services_restart_failed: 1"),
        "expected the report to count one failed restart, got:\n{out}"
    );
    assert_eq!(
        ids_listed_under(&out, "services_restart_failed"),
        [SERVICE_ID],
        "the failed restart must name the server, got:\n{out}"
    );
    // The reason is the one the planted record triggers: a public bind with no
    // endpoint key is refused before anything is stopped.
    assert!(
        out.contains("has no endpoint API key"),
        "expected the report to carry the restart's own refusal, got:\n{out}"
    );
    // The closing error is where the exit code gets its explanation, and it must
    // not tell the user a live server is down.
    assert!(
        world.stdout_and_stderr().contains(&format!(
            "These are still serving from the runtime they recorded, and stay counted under \
             services_on_previous_runtime: {SERVICE_ID}."
        )),
        "expected the error to say the server is still serving from its recorded \
         runtime, got:\n{}",
        world.stdout_and_stderr()
    );
    assert!(
        !out.contains("  services_restarted:"),
        "nothing was restarted, so nothing may be listed as restarted, got:\n{out}"
    );
}

#[then("the server is still counted as left on the first runtime")]
async fn server_still_counted_on_first_runtime(world: &mut E2eWorld) {
    let out = world.cli_output.clone().unwrap_or_default();
    assert!(
        out.contains("  services_on_previous_runtime: 1"),
        "the refused restart left the server up on {FIRST_KEY}, so it is still \
         counted as left behind, got:\n{out}"
    );
    assert!(
        out.contains(&format!(
            "    - {SERVICE_ID} engine={SERVICE_ENGINE} recorded_runtime={FIRST_KEY}"
        )),
        "expected the server named with the runtime it is still on, got:\n{out}"
    );
    // The advice to add `--restart-services` is for a user who has not tried it.
    assert!(
        !out.contains("note: those keep serving on their recorded runtime"),
        "a restart was just attempted, so the report must not tell the user to \
         attempt it, got:\n{out}"
    );
}

#[then("the switch to the second runtime was kept")]
async fn switch_kept_despite_failed_restart(world: &mut E2eWorld) {
    // A restart failure does not undo the switch; both files must agree on it.
    assert_eq!(
        active_runtime_key(world),
        SECOND_KEY,
        "the runtime was switched before the restart was attempted:\n{}",
        world.stdout_and_stderr()
    );
    assert_eq!(
        config_active_runtime_key(world).as_deref(),
        Some(SECOND_KEY),
        "the config and the marker must agree on the switch:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the server record still names the first runtime")]
async fn server_record_still_names_first_runtime(world: &mut E2eWorld) {
    let record = read_service_record(world, SERVICE_ID);
    assert_eq!(
        record.get("runtime_id").and_then(serde_json::Value::as_str),
        Some(FIRST_KEY),
        "a server that did not move must not be described by a runtime it never \
         loaded:\n{record}"
    );
    assert_eq!(
        record.get("status").and_then(serde_json::Value::as_str),
        Some("starting"),
        "the restart was refused before the stop, so the record must still be \
         the live one it was:\n{record}"
    );
}

#[then(
    "the nightly runtime's listing names its channel, package source, source layout and exact GPU target"
)]
async fn nightly_listing_names_provenance(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert_eq!(
        listed_provenance(&out, NIGHTLY_EXACT_TARGET_KEY),
        format!(
            "channel=nightly source={NIGHTLY_SOURCE} \
             source_layout_generation={NIGHTLY_SOURCE_LAYOUT} \
             device_target={NIGHTLY_DEVICE_TARGET}"
        ),
        "the listing must name where the nightly runtime came from:\n{out}"
    );
}

#[then("its version shows its build date")]
async fn nightly_version_shows_build_date(world: &mut E2eWorld) {
    let out = ok_output(world);
    let row = out
        .lines()
        .find(|line| line.contains(&format!(" {NIGHTLY_EXACT_TARGET_KEY} runtime_id=")))
        .unwrap_or_else(|| panic!("no row listed for the nightly runtime:\n{out}"));
    assert!(
        row.contains(" version=10.1.0a20260822 (build 2026-08-22) "),
        "the nightly runtime's version must show its build date:\n{row}"
    );
}

#[then(
    "the older runtime's listing says which of those facts were not recorded instead of guessing"
)]
async fn older_listing_says_unrecorded(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert_eq!(
        listed_provenance(&out, FIRST_KEY),
        format!(
            "channel=release source=https://example.invalid/{FIRST_KEY}.tar.gz \
             source_layout_generation=unrecorded device_target=unrecorded"
        ),
        "an unrecorded fact must say so, not be inferred from the family:\n{out}"
    );
}

#[then("the adopted runtime's listing says it has no recorded package source")]
async fn adopted_listing_says_source_unrecorded(world: &mut E2eWorld) {
    let out = ok_output(world);
    assert_eq!(
        listed_provenance(&out, ADOPTED_KEY),
        "channel=release source=unrecorded \
         source_layout_generation=unrecorded device_target=unrecorded",
        "adoption installed nothing, so the listing must not present the \
         adoption marker as a package source:\n{out}"
    );
}

/// The `provenance` object the JSON listing gives `runtime_key`, compared whole
/// against `expected` by the steps below, so a fact under another name, a
/// missing one, or the text's `unrecorded` in place of `null` fails.
fn assert_json_provenance(world: &E2eWorld, runtime_key: &str, expected: &serde_json::Value) {
    let listing = listing_json(world);
    assert_eq!(
        &listed_runtime(&listing, runtime_key)["provenance"],
        expected,
        "{runtime_key}:\n{listing:#}"
    );
}

#[then(
    "the JSON names the nightly runtime's channel, package source, source layout and exact GPU target"
)]
async fn json_names_nightly_provenance(world: &mut E2eWorld) {
    assert_json_provenance(
        world,
        NIGHTLY_EXACT_TARGET_KEY,
        &serde_json::json!({
            "channel": "nightly",
            "source": NIGHTLY_SOURCE,
            "source_layout_generation": NIGHTLY_SOURCE_LAYOUT,
            "device_target": NIGHTLY_DEVICE_TARGET,
        }),
    );
}

/// The older runtime's family is the exact `gfx942`, so a target guessed from
/// it would be a plausible string here rather than `null`.
#[then(
    "the JSON gives no value for each fact the older runtime did not record instead of guessing"
)]
async fn json_gives_null_for_unrecorded_facts(world: &mut E2eWorld) {
    assert_json_provenance(
        world,
        FIRST_KEY,
        &serde_json::json!({
            "channel": "release",
            "source": format!("https://example.invalid/{FIRST_KEY}.tar.gz"),
            "source_layout_generation": null,
            "device_target": null,
        }),
    );
}

#[then("the JSON gives no package source for the adopted runtime")]
async fn json_gives_adopted_runtime_no_source(world: &mut E2eWorld) {
    assert_json_provenance(
        world,
        ADOPTED_KEY,
        &serde_json::json!({
            "channel": "release",
            "source": null,
            "source_layout_generation": null,
            "device_target": null,
        }),
    );
}

/// Lists the same state as text and compares every runtime's `provenance:` line
/// with the JSON object just read: the same names, the same values, and
/// `unrecorded` exactly where the JSON has `null`.
#[then("the text listing names the same provenance as the JSON for every runtime")]
async fn text_provenance_matches_json(world: &mut E2eWorld) {
    let listing = listing_json(world);
    // The listing run consumed the scenario's setting; this run sets it again.
    disable_startup_update_check(world);
    let (text, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    assert_eq!(rc, 0, "the text listing failed:\n{text}\n{stderr}");
    let runtimes = listing["runtimes"]
        .as_array()
        .unwrap_or_else(|| panic!("`runtimes` is not an array:\n{listing:#}"));
    assert!(
        !runtimes.is_empty(),
        "the JSON lists no runtime, so there is nothing to compare:\n{listing:#}"
    );
    for runtime in runtimes {
        let key = runtime["runtime_key"]
            .as_str()
            .unwrap_or_else(|| panic!("a runtime has no runtime_key:\n{listing:#}"));
        let object = runtime["provenance"]
            .as_object()
            .unwrap_or_else(|| panic!("{key} has no provenance object:\n{listing:#}"));
        let shown: Vec<(&str, &str)> = listed_provenance(&text, key)
            .split(' ')
            .map(|pair| {
                pair.split_once('=')
                    .unwrap_or_else(|| panic!("{key}: {pair:?} is not name=value:\n{text}"))
            })
            .collect();
        assert_eq!(
            shown.len(),
            object.len(),
            "{key}: the text and the JSON name different facts:\n{text}\n{listing:#}"
        );
        for (name, value) in shown {
            let expected = match object.get(name) {
                Some(serde_json::Value::Null) => "unrecorded",
                Some(serde_json::Value::String(recorded)) => recorded.as_str(),
                other => panic!("{key}: the JSON's {name} is {other:?}:\n{listing:#}"),
            };
            assert_eq!(value, expected, "{key}: {name}:\n{text}\n{listing:#}");
        }
    }
}

/// A channel no install path knows, for the two commands that take one.
const UNKNOWN_CHANNEL: &str = "bogus";

#[when("the user previews an SDK install from a channel that does not exist")]
async fn user_previews_sdk_install_from_an_unknown_channel(world: &mut E2eWorld) {
    // `--family` and `--dry-run` keep a regression that lets the value through
    // to a plan: the old failure came from the install path, not the parser, and
    // nothing here may download or write.
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::INSTALL,
            cmd::install::SDK,
            "--channel",
            UNKNOWN_CHANNEL,
            "--family",
            "gfx1100",
            "--dry-run",
        ],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user adopts an interpreter into a channel that does not exist")]
async fn user_adopts_an_interpreter_into_an_unknown_channel(world: &mut E2eWorld) {
    // The interpreter is a path that is not there, so a command that looked at it
    // before the channel would fail on that instead of on the channel.
    let python = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("no-such-python")
        .to_string_lossy()
        .into_owned();
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::RUNTIMES,
            cmd::runtimes::ADOPT,
            "--python",
            &python,
            "--channel",
            UNKNOWN_CHANNEL,
        ],
    );
    record(world, stdout, stderr, rc);
}

#[then("the CLI refuses the channel as a usage error that lists release and nightly")]
async fn assert_unknown_channel_is_a_usage_error(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    // clap's usage-error exit code, the one a bad `--format` already ends with.
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::USAGE),
        "an unknown channel is a usage error:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("invalid value '{UNKNOWN_CHANNEL}' for '--channel"))
            && stderr.contains("For more information, try '--help'"),
        "the refusal must name the flag and the value:\n{stderr}"
    );
    let accepted = stderr
        .lines()
        .find(|line| line.contains("possible values"))
        .unwrap_or_else(|| panic!("the refusal lists no possible values:\n{stderr}"));
    assert!(
        accepted.contains("release") && accepted.contains("nightly"),
        "the refusal must list both channels:\n{stderr}"
    );
}
