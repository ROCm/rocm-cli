// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `rocm storage` — `report`, whose job is to tell a user what ROCm CLI
//! has put on their disk, the confirmation gate on `remove-downloads`, and
//! which old installs `remove-old-installs` deletes.
//!
//! Black-box throughout: the report scenario plants a local server record the
//! same way `rocm serve --managed` would, then reads the real binary's rendered
//! report; the removal scenario plants a download and runs the real binary with
//! no terminal; the old-installs scenario plants registry entries and install
//! folders as an install leaves them. No GPU and no network, so these run on
//! the mock lane every PR.

use std::path::{Path, PathBuf};

use crate::E2eWorld;
use cucumber::{given, then, when};

#[when("the user asks what ROCm CLI is keeping on disk")]
async fn run_storage_report(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(world, &["storage", "report"]);
    world.cli_output = Some(stdout);
}

fn report(world: &E2eWorld) -> &str {
    world
        .cli_output
        .as_deref()
        .expect("no CLI output captured - did the When step run?")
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

/// One old-installs fixture: three tarball installs of one runtime id (so one
/// retention group), oldest first. Keys are production-shaped, since a key is
/// also the registry file name.
const OLD_INSTALLS: [(&str, &str, u64); 3] = [
    ("release-tarball-gfx1100-7-9-0", "7.9.0", 1_700_000_000_000),
    (
        "release-tarball-gfx1100-7-10-0",
        "7.10.0",
        1_710_000_000_000,
    ),
    (
        "release-tarball-gfx1100-7-11-0",
        "7.11.0",
        1_720_000_000_000,
    ),
];
const OLDEST: usize = 0;
const OLD_MANAGED: usize = 1;
const NEWEST: usize = 2;

fn isolated(world: &E2eWorld) -> &Path {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
}

fn registry_entry(world: &E2eWorld, index: usize) -> PathBuf {
    world
        .app_paths()
        .data_dir
        .join("runtimes")
        .join("registry")
        .join(format!("{}.json", OLD_INSTALLS[index].0))
}

/// Where install `index` lives: the oldest in a folder beside the data folder
/// in the scenario's temp root (not inside the data folder), as an SDK
/// `--prefix` install leaves it; the other two where ROCm CLI installs a
/// tarball runtime in its own data folder.
/// The oldest's folder is the one its Given step recorded in
/// `planted_runtime_folder`.
fn install_folder(world: &E2eWorld, index: usize) -> PathBuf {
    if index == OLDEST {
        world
            .planted_runtime_folder
            .clone()
            .expect("no folder recorded for the oldest install")
    } else {
        world
            .app_paths()
            .data_dir
            .join("runtimes")
            .join("tarball")
            .join(OLD_INSTALLS[index].0)
    }
}

#[given(
    "three installs of one ROCm runtime, the oldest in a folder outside ROCm CLI's data folder that is not marked as ROCm CLI's"
)]
async fn plant_old_installs(world: &mut E2eWorld) {
    world.planted_runtime_folder = Some(isolated(world).join("chosen-prefix"));
    plant_old_install_records(world);
}

/// The scenario's own home folder, which `remove-old-installs` is run with
/// ([`remove_old_installs_keeping_one`]), as `run_rocm_without_data_dir_override`
/// does, so nothing here judges a folder against the runner's real home.
fn sandbox_home(world: &E2eWorld) -> PathBuf {
    isolated(world).join("home")
}

/// The oldest install's record names a link to the user's home folder, as a
/// hand-edited or damaged record can: the folder as written is an ordinary
/// path beside the data folder, and only resolving the link shows it is home.
/// The home folder holds a file of the user's own and a `.rocm-cli-root` file,
/// so the scenario shows that no marker makes home removable.
#[given(
    "three installs of one ROCm runtime, the oldest recorded at a link that leads to the user's home folder"
)]
async fn plant_old_installs_one_at_home(world: &mut E2eWorld) {
    let home = sandbox_home(world);
    std::fs::create_dir_all(&home).expect("failed to create the scenario's home");
    std::fs::write(home.join("notes.txt"), "the user's own file")
        .expect("failed to write the user's file");
    std::fs::write(home.join(".rocm-cli-root"), b"").expect("failed to write marker");
    let link = isolated(world).join("prefix-link");
    // `@requires-os:linux`, so the link is a symlink.
    #[cfg(unix)]
    std::os::unix::fs::symlink(&home, &link).expect("failed to link to the home folder");
    #[cfg(not(unix))]
    panic!("storage-03 is Linux-only; cannot link {}", link.display());
    world.planted_runtime_folder = Some(link);
    plant_old_install_records(world);
}

/// Plants [`OLD_INSTALLS`], each in [`install_folder`].
fn plant_old_install_records(world: &E2eWorld) {
    for (index, &(key, version, installed_at)) in OLD_INSTALLS.iter().enumerate() {
        let root = install_folder(world, index);
        std::fs::create_dir_all(root.join("lib")).expect("failed to create install folder");
        std::fs::write(root.join("lib").join("libpayload.so"), "payload")
            .expect("failed to write install payload");
        // An install ROCm CLI owns (not read-only, not imported), with the same
        // record in its own folder: uninstall checks that copy names this
        // runtime before it considers deleting the folder.
        let manifest = serde_json::to_string_pretty(&serde_json::json!({
            "runtime_key": key,
            "runtime_id": "therock-release:gfx1100",
            "channel": "release",
            "format": "tarball",
            "family": "gfx1100",
            "family_source": "manual",
            "version": version,
            "install_root": root,
            "selected_artifact_url": format!("https://example.invalid/{key}.tar.gz"),
            "read_only": false,
            "installed_at_unix_ms": installed_at,
        }))
        .expect("failed to serialize runtime manifest");
        let entry = registry_entry(world, index);
        std::fs::create_dir_all(entry.parent().expect("registry entry has a parent"))
            .expect("failed to create registry");
        std::fs::write(&entry, &manifest).expect("failed to write registry entry");
        std::fs::write(root.join(".rocm-cli-runtime.json"), &manifest)
            .expect("failed to write in-tree manifest");
    }
}

fn remove_old_installs_keeping_one(world: &mut E2eWorld) {
    // Startup update check off: it would ask the package index about the
    // planted installs, which is network traffic this scenario is not about.
    let home = sandbox_home(world);
    std::fs::create_dir_all(&home).expect("failed to create the scenario's home");
    let home = home.to_str().expect("scenario home is UTF-8").to_owned();
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &["storage", "remove-old-installs", "--keep", "1", "--yes"],
        &[
            ("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1"),
            ("HOME", home.as_str()),
        ],
    );
    assert_eq!(
        rc, 0,
        "remove-old-installs failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user removes old installs, keeping only the newest, and confirms")]
async fn remove_old_installs(world: &mut E2eWorld) {
    remove_old_installs_keeping_one(world);
}

#[then("the old install in ROCm CLI's data folder is removed")]
async fn old_managed_install_removed(world: &mut E2eWorld) {
    let out = report(world);
    let folder = install_folder(world, OLD_MANAGED);
    assert!(
        out.lines().any(|line| line
            .starts_with(&format!("removed {} (", OLD_INSTALLS[OLD_MANAGED].0))
            && line.ends_with(&format!(") from {}", folder.display()))),
        "expected the removal of {} to be reported:\n{out}",
        OLD_INSTALLS[OLD_MANAGED].0
    );
    assert!(
        !folder.exists() && !registry_entry(world, OLD_MANAGED).exists(),
        "the old install in ROCm CLI's data folder must be gone:\n{out}"
    );
}

#[then(
    "the oldest install is left in place and still registered, and the user is told why and which file would let it be removed"
)]
async fn oldest_install_left(world: &mut E2eWorld) {
    let out = report(world).to_owned();
    let folder = install_folder(world, OLDEST);
    // Restated here, not imported, so a change to the rule's wording has to be
    // made in the scenario too.
    let prefix = format!(
        "  - {}: uninstalling it is refused, so it stays registered and its folder {} is left \
         in place (ROCm CLI cannot confirm it created this folder: it removes only the runtime \
         folders it installs in its own data folder and folders holding a .rocm-cli-root \
         file); if ROCm CLI created that folder, create ",
        OLD_INSTALLS[OLDEST].0,
        folder.display()
    );
    let line = out
        .lines()
        .find(|line| line.starts_with(&prefix))
        .unwrap_or_else(|| panic!("expected a `Left alone` line starting\n{prefix}\ngot:\n{out}"));
    let marker = line
        .strip_prefix(&prefix)
        .and_then(|rest| rest.strip_suffix(" and re-run"))
        .unwrap_or_else(|| panic!("the line must end naming the file to create:\n{line}"));
    assert_eq!(
        Path::new(marker).parent(),
        Some(folder.as_path()),
        "the file the line names must be in the install's folder:\n{line}"
    );
    // What the line describes: the folder, its files and its registry entry all
    // stay, so the install is still listed and a re-run can still act on it.
    assert!(
        folder.join("lib").join("libpayload.so").is_file()
            && registry_entry(world, OLDEST).is_file(),
        "the install left alone lost its files or its registry entry:\n{out}"
    );
    assert!(
        !out.contains(&format!("removed {}", OLD_INSTALLS[OLDEST].0)),
        "the install left alone must not be reported as removed:\n{out}"
    );
    world.named_root_marker = Some(PathBuf::from(marker));
}

#[then("the newest install is kept")]
async fn newest_install_kept(world: &mut E2eWorld) {
    let out = report(world);
    assert!(
        install_folder(world, NEWEST)
            .join("lib")
            .join("libpayload.so")
            .is_file()
            && registry_entry(world, NEWEST).is_file(),
        "the newest install must be kept:\n{out}"
    );
}

#[when("the user creates the file that line names and removes old installs again, confirming")]
async fn mark_and_remove_again(world: &mut E2eWorld) {
    let marker = world
        .named_root_marker
        .clone()
        .expect("no marker path read from the output");
    std::fs::write(&marker, b"")
        .unwrap_or_else(|error| panic!("failed to create {}: {error}", marker.display()));
    remove_old_installs_keeping_one(world);
}

#[then("the oldest install is removed as well")]
async fn oldest_install_removed(world: &mut E2eWorld) {
    let out = report(world);
    let folder = install_folder(world, OLDEST);
    assert!(
        out.lines().any(
            |line| line.starts_with(&format!("removed {} (", OLD_INSTALLS[OLDEST].0))
                && line.ends_with(&format!(") from {}", folder.display()))
        ),
        "expected the removal of {} to be reported:\n{out}",
        OLD_INSTALLS[OLDEST].0
    );
    assert!(
        !folder.exists() && !registry_entry(world, OLDEST).exists(),
        "the marked install must be gone:\n{out}"
    );
    assert!(
        registry_entry(world, NEWEST).is_file(),
        "the newest install must still be kept:\n{out}"
    );
}

#[then(
    "the oldest install is left alone and still registered, and the user is told it cannot be removed safely because its folder is their home folder"
)]
async fn oldest_install_at_home_refused(world: &mut E2eWorld) {
    let out = report(world).to_owned();
    let link = install_folder(world, OLDEST);
    let home = sandbox_home(world)
        .canonicalize()
        .expect("failed to resolve the scenario's home");
    // Restated here, not imported, so a change to the wording has to be made in
    // the scenario too.
    let expected = format!(
        "  - {}: cannot be removed safely (refusing to remove runtime folder {} because it \
         resolves to {}, which is your home folder)",
        OLD_INSTALLS[OLDEST].0,
        link.display(),
        home.display()
    );
    assert!(
        out.lines().any(|line| line == expected),
        "expected the `Left alone` line\n{expected}\ngot:\n{out}"
    );
    assert!(
        registry_entry(world, OLDEST).is_file(),
        "the install left alone lost its registry entry:\n{out}"
    );
    assert!(
        !out.contains(&format!("removed {}", OLD_INSTALLS[OLDEST].0)),
        "the install left alone must not be reported as removed:\n{out}"
    );
}

#[then("the user's home folder keeps all its files")]
async fn home_kept_whole(world: &mut E2eWorld) {
    let out = report(world);
    let home = sandbox_home(world);
    for file in [
        "notes.txt",
        ".rocm-cli-root",
        ".rocm-cli-runtime.json",
        "lib/libpayload.so",
    ] {
        assert!(
            home.join(file).is_file(),
            "{} was removed from the user's home folder:\n{out}",
            home.join(file).display()
        );
    }
}
