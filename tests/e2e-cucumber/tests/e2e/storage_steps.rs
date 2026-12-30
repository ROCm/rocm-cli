// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `rocm storage` — `report`, whose job is to tell a user what ROCm CLI
//! has put on their disk, and the confirmation gate on its removals: the refusal
//! of `remove-downloads` without a terminal, and the question `remove-downloads`
//! and `remove-old-installs` each ask on a pseudo-terminal, with the files left
//! or removed after the answer. One more scenario checks that the CLI says
//! nothing about a uv cache the user keeps at uv's default location.
//!
//! The steps serve `storage.feature` and the report scenario of
//! `local_server_records.feature`.
//!
//! Black-box throughout: the report scenario plants a local server record the
//! same way `rocm serve --managed` would, then reads the real binary's rendered
//! report; the removal scenarios plant a download, or three runtimes ROCm CLI
//! installed itself (as plain manifests in the registry and in each install
//! folder), and run the real binary with no terminal or under one. Every removal
//! run sets `ROCM_CLI_CACHE_DIR` to the scenario's own `cache` folder, which
//! holds the planted download: `isolate_env` would otherwise point it at the
//! shared cache that `cache_dir_for` returns on CI (both in `tests/e2e.rs`), and
//! a removal must not reach that. No GPU and no network.

use e2e_cucumber::command_words as cmd;
use std::path::PathBuf;

use super::runtime_lifecycle_steps::registry_dir;
use crate::E2eWorld;
use crate::e2e::tui_driver::TuiSession;
use cucumber::{given, then, when};

#[when("the user asks what ROCm CLI is keeping on disk")]
async fn run_storage_report(world: &mut E2eWorld) {
    let stdout = crate::run_storage_report(world);
    world.cli_output = Some(stdout);
}

#[when("the assistant asks what ROCm CLI is keeping on disk")]
async fn run_assistant_storage_report(world: &mut E2eWorld) {
    // The report this call runs measures the same shared caches the CLI's own
    // does, so it gets the scenario's own empty copies of them too.
    let (uv, hf) = crate::storage_report_cache_dirs(world);
    let (uv, hf) = (uv.display().to_string(), hf.display().to_string());
    let (printed, said_by_the_call, rc) = crate::run_assistant_rocm_command(
        world,
        &[cmd::STORAGE, cmd::storage::REPORT],
        &[("UV_CACHE_DIR", uv.as_str()), ("HF_HOME", hf.as_str())],
    );
    assert_eq!(
        rc, 0,
        "the assistant's `storage report` call failed:\n{said_by_the_call}"
    );
    world.cli_output = Some(printed);
}

fn report(world: &E2eWorld) -> &str {
    world
        .cli_output
        .as_deref()
        .expect("no CLI output captured - did the When step run?")
}

/// Size of the file planted in each shared cache, and how the report words it.
/// Under 1 KiB on purpose: a size in KiB or above reads the same under every
/// formatter this report has had, so only a sub-KiB size tells the unit the
/// report writes for a small count (`B`, where it once said `bytes`).
const CACHE_FILE_BYTES: usize = 512;
const CACHE_FILE_TEXT: &str = "512 B";

#[given("the caches shared with other tools hold a file each")]
async fn shared_caches_hold_a_file_each(world: &mut E2eWorld) {
    let (uv, hf) = crate::storage_report_cache_dirs(world);
    for folder in [uv, hf.join("hub")] {
        std::fs::create_dir_all(&folder).expect("failed to create a shared cache folder");
        std::fs::write(folder.join("planted.bin"), vec![0_u8; CACHE_FILE_BYTES])
            .expect("failed to plant a file in a shared cache");
    }
}

#[then("the report measures the scenario's own copies of the caches shared with other tools")]
async fn assert_shared_caches_are_the_scenarios_own(world: &mut E2eWorld) {
    let stdout = report(world);
    let (uv, hf) = crate::storage_report_cache_dirs(world);
    // The report prints the path it walked beside each row, so a walk of the
    // host's real caches (`~/.cache/uv`, `~/.cache/huggingface`) shows here.
    for (label, folder) in [
        ("- uv package cache:", uv),
        ("- Hugging Face model cache:", hf.join("hub")),
    ] {
        let row = stdout
            .lines()
            .find(|line| line.trim_start().starts_with(label))
            .unwrap_or_else(|| panic!("the report must have a `{label}` row:\n{stdout}"));
        assert!(
            row.contains(&format!("({})", folder.display())),
            "the `{label}` row must measure {}, not a cache of the host's:\n{row}",
            folder.display()
        );
        // The planted file is what was measured: a row that prints the path of
        // a folder it never walked says `not present` or a size of zero.
        assert!(
            !row.contains("not present") && row.contains(&format!(": {CACHE_FILE_TEXT} ")),
            "the `{label}` row must have measured the {CACHE_FILE_BYTES} planted bytes \
             (`{CACHE_FILE_TEXT}`):\n{row}"
        );
    }
}

#[then("the report names the folder holding local server records")]
async fn assert_local_server_records_row(world: &mut E2eWorld) {
    let stdout = report(world);
    // The row: label, and the real path under the scenario's isolated data dir
    // (so this cannot pass against some other host's services folder).
    let lines: Vec<&str> = stdout.lines().collect();
    let row_at = lines
        .iter()
        .position(|line| line.trim_start().starts_with("- local server records:"))
        .unwrap_or_else(|| {
            panic!("the report must name the local server records folder:\n{stdout}")
        });
    // The label, path and note all render whether or not a record exists - only
    // the size field changes (`not present` for a missing folder). Pin that
    // field, or the scenario's `Given a local server attempt has failed` is
    // inert and every assertion below passes with no record on disk at all.
    assert!(
        !lines[row_at].contains("not present"),
        "the planted record must make the folder present, not `not present`:\n{stdout}"
    );
    let services = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("services");
    assert!(
        stdout.contains(&services.display().to_string()),
        "the report must print the real services path ({}):\n{stdout}",
        services.display()
    );
    // The note has to explain what the size is made of. The engine log lives in
    // this folder too and nothing rotates it, so a note naming only the record
    // would contradict the number printed beside it.
    assert!(
        stdout.contains("one record plus the engine log per local server launch"),
        "the report must say what is in the folder:\n{stdout}"
    );
    // And it must route the user somewhere real: `--all` is the only listing
    // that shows a record which is no longer running.
    assert!(
        stdout.contains("rocm services list --all"),
        "the report must say how to list the records:\n{stdout}"
    );
    // Listing is not reclaiming. No `rocm storage` command removes this folder,
    // so without naming `rocm services prune` the row reports the size of
    // something the user has no way to act on from here.
    assert!(
        stdout.contains("rocm services prune"),
        "the report must say how to reclaim the space:\n{stdout}"
    );
}

#[then("the report says which of its folders can be downloaded again")]
async fn assert_re_downloadable_notes(world: &mut E2eWorld) {
    let stdout = report(world);
    // Printing the note above required the `ROCm CLI folders` loop to render
    // notes at all, which it never did. The two archive rows have always carried
    // this note in the data and in `--json`; now they show it in the text report
    // too. It is the most actionable line in the output - `rocm storage
    // remove-downloads` acts on exactly these - so pin it here rather than leave
    // it as an unwitnessed side effect.
    //
    // Asserted against the row rather than merely somewhere in the output
    // because the note is per-row and both rows carry the *same* string: a
    // `contains` check is satisfied by either one, so dropping the note from
    // `downloaded helper tools` would leave this green. Anchoring also pins
    // the shape the user reads - the `note: ` line directly under its own row
    // - so notes rendered detached from their rows, or beside the wrong
    // label, fail here rather than ship.
    let lines: Vec<&str> = stdout.lines().collect();
    for label in ["downloaded ROCm archives", "downloaded helper tools"] {
        let at = lines
            .iter()
            .position(|line| line.trim_start().starts_with(&format!("- {label}:")))
            .unwrap_or_else(|| panic!("no `{label}` row in the report:\n{stdout}"));
        assert_eq!(
            lines.get(at + 1).map(|line| line.trim()),
            Some("note: can be downloaded again; safe to remove"),
            "`{label}` must be marked as re-downloadable:\n{stdout}"
        );
    }
}

fn download_path(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("cache")
        .join("therock")
        .join("archive.tar.gz")
}

#[given("ROCm CLI has a downloaded file on disk")]
async fn plant_download(world: &mut E2eWorld) {
    let file = download_path(world);
    std::fs::create_dir_all(file.parent().expect("download has a parent"))
        .expect("failed to create the downloads folder");
    std::fs::write(&file, "downloaded").expect("failed to plant a download");
}

#[when("the user removes the downloaded files without confirming")]
async fn remove_downloads_unconfirmed(world: &mut E2eWorld) {
    let cache = download_path(world)
        .parent()
        .and_then(std::path::Path::parent)
        .expect("download sits two folders below the cache")
        .display()
        .to_string();
    // No `--yes`; the harness gives the binary no terminal to answer a prompt.
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &[cmd::STORAGE, cmd::storage::REMOVE_DOWNLOADS],
        &[("ROCM_CLI_CACHE_DIR", &cache)],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the removal is refused and the user is told to confirm explicitly")]
async fn removal_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(
        rc,
        1,
        "a refused removal must exit 1\nstdout:\n{}\nstderr:\n{stderr}",
        report(world)
    );
    assert!(
        stderr.contains("requires --yes outside an interactive terminal"),
        "expected the --yes refusal on stderr:\n{stderr}"
    );
    // The help promises the plan is printed before the refusal, so the person
    // who is refused can see what `--yes` would have removed.
    let folder = download_path(world)
        .parent()
        .expect("download has a parent")
        .display()
        .to_string();
    assert!(
        report(world).contains(&folder),
        "the plan must name the folder it would remove from ({folder}) before refusing:\n{}",
        report(world)
    );
}

#[then("the downloaded file is still there")]
async fn download_still_there(world: &mut E2eWorld) {
    let file = download_path(world);
    assert!(
        file.is_file(),
        "the refused removal deleted {}:\n{}",
        file.display(),
        report(world)
    );
}

// ── The question each removal asks on a terminal ───────────────────

/// The scenario's own cache folder, which holds the planted download.
fn scenario_cache(world: &E2eWorld) -> PathBuf {
    download_path(world)
        .parent()
        .and_then(std::path::Path::parent)
        .expect("download sits two folders below the cache")
        .to_path_buf()
}

/// A file in the cache that is not a download, which `remove-downloads` keeps.
fn kept_cache_file(world: &E2eWorld) -> PathBuf {
    scenario_cache(world)
        .join("not-a-download")
        .join("notes.txt")
}

/// The runtimes `remove-old-installs` is asked about: one kind (what
/// `retention_group` in `storage.rs` groups by: channel, format, GPU family and
/// whether it includes the devel toolchain) installed at three different times,
/// so with the default of keeping the two most recent (`DEFAULT_KEEP`, newest
/// first by `installed_at_unix_ms` in `select_runtimes_to_remove`) only the first
/// is removable.
const INSTALLS: [(&str, &str, u64); 3] = [
    ("release-tarball-gfx942-7-12-0", "7.12.0", 1_700_000_000_000),
    ("release-tarball-gfx942-7-13-0", "7.13.0", 1_700_000_100_000),
    ("release-tarball-gfx942-7-14-0", "7.14.0", 1_700_000_200_000),
];

fn install_root(world: &E2eWorld, key: &str) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join(format!("runtime-{key}"))
}

fn registry_entry(world: &E2eWorld, key: &str) -> PathBuf {
    registry_dir(world).join(format!("{key}.json"))
}

#[given("ROCm CLI also has a file in its cache folder that is not a download")]
async fn plant_kept_cache_file(world: &mut E2eWorld) {
    let file = kept_cache_file(world);
    std::fs::create_dir_all(file.parent().expect("file has a parent"))
        .expect("failed to create the folder");
    std::fs::write(&file, "mine").expect("failed to plant the file");
}

/// Plain JSON, black-box, like the runtime-lifecycle fixtures, but shaped so
/// `should_remove_runtime_install_root` (`runtime_uninstall.rs`) allows removing
/// each install folder: `read_only` false, no `imported_from`, and a copy of the
/// manifest in the folder whose `runtime_key`, `runtime_id` and `install_root`
/// match the registry entry. The folders sit under the scenario's isolated root,
/// which that function's safe-to-remove check accepts.
#[given("three ROCm runtimes of one kind that ROCm CLI installed itself, at different times")]
async fn plant_three_owned_runtimes(world: &mut E2eWorld) {
    std::fs::create_dir_all(registry_dir(world)).expect("failed to create the registry");
    for (key, version, installed_at) in INSTALLS {
        let root = install_root(world, key);
        std::fs::create_dir_all(&root).expect("failed to create the install folder");
        std::fs::write(root.join("payload.txt"), "payload").expect("failed to plant a payload");
        let manifest = serde_json::to_string_pretty(&serde_json::json!({
            "runtime_key": key,
            "runtime_id": "therock-release:gfx942",
            "channel": "release",
            "format": "tarball",
            "family": "gfx942",
            "family_source": "manual",
            "version": version,
            "install_root": root,
            "selected_artifact_url": format!("https://example.invalid/{key}.tar.gz"),
            "read_only": false,
            "installed_at_unix_ms": installed_at,
        }))
        .expect("failed to serialize the manifest");
        std::fs::write(registry_entry(world, key), &manifest)
            .expect("failed to write the registry entry");
        std::fs::write(root.join(".rocm-cli-runtime.json"), manifest)
            .expect("failed to write the install folder's own manifest");
    }
}

/// Run `rocm storage <command>` without `--yes` under a real terminal, wait for
/// `question` and send `keys` as the answer. The screen the user would be
/// looking at is kept as the scenario's output.
async fn answer_storage_question(world: &mut E2eWorld, command: &str, question: &str, keys: &str) {
    let cache = scenario_cache(world).display().to_string();
    let mut session = TuiSession::spawn_with_env(
        world,
        &[cmd::STORAGE, command],
        &[("ROCM_CLI_CACHE_DIR", &cache)],
    )
    .unwrap_or_else(|e| panic!("failed to run `storage {command}` at a terminal: {e}"));
    let rc = session
        .answer(question, keys)
        .await
        .unwrap_or_else(|e| panic!("`storage {command}`: {e}"));
    world.cli_output = Some(session.screen_text());
    world.cli_stderr = None;
    world.cli_rc = Some(rc);
    world.tui = Some(session);
}

const DOWNLOADS_QUESTION: &str = "Proceed with removing downloaded files? [y/N]:";
const INSTALLS_QUESTION: &str = "Proceed with removing old ROCm installs? [y/N]:";

#[when("the user removes the downloaded files at a terminal and answers yes")]
async fn remove_downloads_answering_yes(world: &mut E2eWorld) {
    answer_storage_question(
        world,
        cmd::storage::REMOVE_DOWNLOADS,
        DOWNLOADS_QUESTION,
        "y\r",
    )
    .await;
}

#[when("the user removes the downloaded files at a terminal and accepts the default answer")]
async fn remove_downloads_accepting_default(world: &mut E2eWorld) {
    answer_storage_question(
        world,
        cmd::storage::REMOVE_DOWNLOADS,
        DOWNLOADS_QUESTION,
        "\r",
    )
    .await;
}

#[when("the user removes the old installs at a terminal and answers yes")]
async fn remove_installs_answering_yes(world: &mut E2eWorld) {
    answer_storage_question(world, "remove-old-installs", INSTALLS_QUESTION, "y\r").await;
}

#[when("the user removes the old installs at a terminal and accepts the default answer")]
async fn remove_installs_accepting_default(world: &mut E2eWorld) {
    answer_storage_question(world, "remove-old-installs", INSTALLS_QUESTION, "\r").await;
}

fn assert_asked(world: &E2eWorld, question: &str) {
    let screen = world.cli_output.as_deref().unwrap_or("");
    assert!(
        screen
            .lines()
            .any(|line| line.trim_start().starts_with(question)),
        "expected the question `{question}` on the terminal:\n{screen}"
    );
}

#[then("the CLI asks whether to proceed with removing the downloaded files")]
async fn asks_about_removing_downloads(world: &mut E2eWorld) {
    assert_asked(world, DOWNLOADS_QUESTION);
}

#[then("the CLI asks whether to proceed with removing the old installs")]
async fn asks_about_removing_installs(world: &mut E2eWorld) {
    assert_asked(world, INSTALLS_QUESTION);
}

/// Said with the state it describes, in each scenario that checks it: the files
/// are checked beside it, and so is the status the command ends with (the shared
/// step in `uninstall_steps.rs`: a no is neither success nor a failure).
#[then("the CLI says nothing was removed")]
async fn says_nothing_was_removed(world: &mut E2eWorld) {
    let screen = world.cli_output.as_deref().unwrap_or("");
    assert!(
        screen
            .lines()
            .any(|line| line.trim() == "nothing was removed"),
        "expected a `nothing was removed` line:\n{screen}"
    );
}

#[then("the downloaded file is gone")]
async fn download_gone(world: &mut E2eWorld) {
    let file = download_path(world);
    assert!(
        !file.exists(),
        "the confirmed removal left {}:\n{}",
        file.display(),
        report(world)
    );
}

#[then("the file that is not a download is still there")]
async fn kept_cache_file_still_there(world: &mut E2eWorld) {
    let file = kept_cache_file(world);
    assert!(
        file.is_file(),
        "the removal deleted {}:\n{}",
        file.display(),
        report(world)
    );
}

#[then("the oldest runtime is gone and the two newest are kept")]
async fn oldest_gone_newest_kept(world: &mut E2eWorld) {
    let [(oldest, ..), kept @ ..] = INSTALLS;
    assert!(
        !install_root(world, oldest).exists() && !registry_entry(world, oldest).exists(),
        "the oldest runtime, {oldest}, is still installed:\n{}",
        report(world)
    );
    for (key, ..) in kept {
        assert!(
            install_root(world, key).join("payload.txt").is_file()
                && registry_entry(world, key).is_file(),
            "{key} was removed, but it is one of the two newest:\n{}",
            report(world)
        );
    }
}

#[then("all three runtimes are still installed")]
async fn all_runtimes_kept(world: &mut E2eWorld) {
    for (key, ..) in INSTALLS {
        assert!(
            install_root(world, key).join("payload.txt").is_file()
                && registry_entry(world, key).is_file(),
            "{key} was removed although nothing was confirmed:\n{}",
            report(world)
        );
    }
}

fn users_home(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("home")
}

fn users_own_uv_cache(world: &E2eWorld) -> PathBuf {
    users_home(world).join(".cache").join("uv")
}

#[given("the user already has a uv cache of their own at uv's default location")]
async fn user_has_their_own_uv_cache(world: &mut E2eWorld) {
    let cache = users_own_uv_cache(world);
    std::fs::create_dir_all(&cache).expect("failed to create the user's uv cache");
    std::fs::write(cache.join("planted.bin"), vec![0_u8; CACHE_FILE_BYTES])
        .expect("failed to plant a file in the user's uv cache");
}

#[given("ROCm CLI has already created its own uv cache folder")]
async fn rocm_cli_has_its_own_uv_cache(world: &mut E2eWorld) {
    let cache = rocm_core::managed_uv_cache_dir(&world.app_paths().data_dir);
    std::fs::create_dir_all(&cache).expect("failed to create ROCm CLI's uv cache");
}

#[when("the user runs a ROCm CLI command with no setting that moves the uv cache")]
async fn run_with_no_setting_that_moves_the_uv_cache(world: &mut E2eWorld) {
    let home = users_home(world).display().to_string();
    let (stdout, stderr, rc) = crate::run_rocm_with_env_and_unset(
        world,
        &["--version"],
        &[("HOME", &home), ("USERPROFILE", &home)],
        &[
            rocm_core::uv::UV_CACHE_DIR_ENV,
            rocm_core::uv::UV_CACHE_DIR_OVERRIDE_ENV,
            "XDG_CACHE_HOME",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the CLI says nothing about the user's own uv cache")]
async fn nothing_said_about_the_users_uv_cache(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    let stdout = report(world);
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    // A run that failed or printed no version never reached the point where the
    // notice used to print, so an empty stderr from it would prove nothing.
    assert!(
        rc == 0 && !stdout.trim().is_empty(),
        "the command did not run to completion (exit {rc}):\n{stdout}\n{stderr}"
    );
    // Nothing at all, not just nothing that names the cache: the home here is
    // fresh, so the one other startup message (the legacy dashboard config
    // migration in `maybe_migrate_legacy_dashboard_config`) has no file to act on.
    let cache = users_own_uv_cache(world).display().to_string();
    assert!(
        stderr.trim().is_empty(),
        "expected nothing on stderr; the user's own uv cache is at {cache}:\n{stderr}"
    );
}
