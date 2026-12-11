// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `rocm storage` — `report`, whose job is to tell a user what ROCm CLI
//! has put on their disk, and the confirmation gate on `remove-downloads`.
//!
//! Black-box throughout: the report scenario plants a local server record the
//! same way `rocm serve --managed` would, then reads the real binary's rendered
//! report; the removal scenarios plant a download and run the real binary, with
//! no terminal (refused) and under a pseudo-terminal where the prompt is reached
//! and answered no. No GPU and no network, so these run on the mock lane every PR.

use crate::E2eWorld;
use crate::e2e::tui_driver::{TuiSession, default_timeout};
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
        &["storage", "report"],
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

/// Size of the file planted in each shared cache.
const CACHE_FILE_BYTES: usize = 4096;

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
            !row.contains("not present") && !row.contains(": 0 bytes"),
            "the `{label}` row must have measured the {CACHE_FILE_BYTES} planted bytes:\n{row}"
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
        &["storage", "remove-downloads"],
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

/// Run `rocm storage remove-downloads` under a real terminal, wait for the
/// confirmation prompt and answer no. The piped harness never reaches the
/// prompt (no terminal, so the command is refused first).
#[when(
    "the user is asked to confirm removing the downloaded files on a real terminal and types no"
)]
async fn remove_downloads_declined(world: &mut E2eWorld) {
    let cache = download_path(world)
        .parent()
        .and_then(std::path::Path::parent)
        .expect("download sits two folders below the cache")
        .display()
        .to_string();
    let mut session = TuiSession::spawn_with_env(
        world,
        &["storage", "remove-downloads"],
        &[("ROCM_CLI_CACHE_DIR", &cache)],
    )
    .unwrap_or_else(|e| panic!("failed to run storage remove-downloads at a terminal: {e}"));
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

#[then("the user is told nothing was removed")]
async fn told_nothing_removed(world: &mut E2eWorld) {
    assert!(
        report(world)
            .lines()
            .any(|line| line.trim_end() == "nothing was removed"),
        "expected a `nothing was removed` line on its own:\n{}",
        report(world)
    );
}
