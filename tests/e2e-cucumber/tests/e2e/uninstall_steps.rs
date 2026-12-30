// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `rocm uninstall` and the folders its plan removes.
//!
//! Black-box against the real binary. Every run is confined to the scenario's
//! isolated root: `--keep-binaries` so the binary under test survives, and
//! HOME, the cache folder, `UV_CACHE_DIR` and `HF_HOME` pointed inside the root
//! so no uninstall can reach a shared cache the runner keeps between
//! scenarios. The one run that leaves `HF_HOME` unset (the default Hugging Face
//! cache) is confined by HOME alone, which lands the default inside the root.
//! The one setting that names a folder outside the root, a data folder of `/`,
//! is only ever used with `--dry-run`.

use e2e_cucumber::command_words as cmd;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use cucumber::{given, then, when};

use crate::E2eWorld;
use crate::e2e::tui_driver::{TuiSession, default_timeout};

const USER_FILE: &str = "keep.txt";

pub(super) fn root(world: &E2eWorld) -> &Path {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
}

/// Where the scenario's cache setting points: a link inside the scenario's own
/// home, like [`isolated_config`]/[`isolated_data`] below, rather than outside
/// it: on Windows the scenario root is itself under `C:\\Users\\<runner>`, so a
/// folder outside the scenario home would count as another user's home there
/// (`homes_parents_on` in rocm-core's `runtime.rs` lists the Windows system
/// drive's `Users` folder, refused by `uninstall_root_verdict_on`'s
/// `OtherUsersHome` branch there).
fn cache_link(world: &E2eWorld) -> PathBuf {
    home(world).join("rocm-cache")
}

/// The folder the link points at, holding a file ROCm CLI never created.
fn link_target(world: &E2eWorld) -> PathBuf {
    home(world).join("relocated-cache")
}

/// A config setting that is a link, to a folder on "another disk" that holds
/// the cache too: the layout of a config folder moved to a bigger disk.
fn linked_config(world: &E2eWorld) -> PathBuf {
    home(world).join("linked-rocm")
}

/// The cache spelled through [`linked_config`] by way of a step back out of
/// the plain folder, a spelling the plan does not match to the link:
/// `leave_entries_behind_planned_links` in `uninstall_plan.rs` compares path
/// components as written and does not fold the `..`.
fn cache_with_step_back(world: &E2eWorld) -> PathBuf {
    let link_name = linked_config(world)
        .file_name()
        .expect("the linked config has a file name")
        .to_owned();
    stepping_stone(world)
        .join("..")
        .join(link_name)
        .join("cache")
}

/// Where [`linked_config`] points; its `cache` folder is the cache setting's
/// real location.
fn linked_config_target(world: &E2eWorld) -> PathBuf {
    home(world).join("bigdisk").join("rocm")
}

/// [`linked_config_target`] as the program prints a real location: resolved
/// from the home folder, so it also works after a run removed the target itself.
fn linked_config_target_real(world: &E2eWorld) -> PathBuf {
    let target = linked_config_target(world);
    let inside_home = target
        .strip_prefix(home(world))
        .expect("the linked config target is inside the home folder");
    crate::e2e::runtime_steps::canonical_without_verbatim(&home(world)).join(inside_home)
}

/// A cache link inside the config folder, which the uninstall removes whole.
fn nested_cache_link(world: &E2eWorld) -> PathBuf {
    config_dir(world).join("rocm-cache")
}

/// What [`nested_cache_link`] points at: a folder inside the config folder.
fn nested_link_target(world: &E2eWorld) -> PathBuf {
    config_dir(world).join("relocated-cache")
}

/// The scenario's config folder (absent until a step or the CLI creates it).
fn config_dir(world: &E2eWorld) -> PathBuf {
    config_dir_at(root(world))
}

/// Inside the scenario's home, where ROCm CLI's folders normally live: on
/// Windows the scenario root is itself under `C:\\Users\\<runner>`, so a folder
/// outside the scenario home would count as another user's home there.
fn config_dir_at(root: &Path) -> PathBuf {
    home_at(root).join(".rocm").join("config")
}

/// The scenario's data folder, where [`isolated_env`] points it: inside the
/// scenario home, like the config folder.
pub(super) fn data_dir(world: &E2eWorld) -> PathBuf {
    home(world).join(".rocm").join("data")
}

/// Run a whole `rocm uninstall` command line with the scenario's folders (see
/// [`isolated_env`]): the config-only uninstall that `uninstall-16` and
/// `uninstall-17` refuse and then run as advised.
fn run_config_only(world: &mut E2eWorld, args: &[&str]) {
    assert_keeps_binaries(args);
    run_command_in(world, args, None);
}

fn home_at(root: &Path) -> PathBuf {
    root.join("users").join("home")
}

/// The scenario's own HOME.
pub(super) fn home(world: &E2eWorld) -> PathBuf {
    // One level down, so the scenario's config/data/cache folders are not
    // siblings of HOME (which `rocm uninstall` treats as other users' homes).
    root(world).join("users").join("home")
}

fn user_file_in_home(world: &E2eWorld) -> PathBuf {
    home(world).join("Documents").join(USER_FILE)
}

/// The scenario's config folder, as ROCm CLI would have left it: created by
/// the CLI and so carrying the marker that lets `rocm uninstall` remove a
/// folder outside the home folder.
fn plant_config_rocm_cli_created(world: &E2eWorld) {
    let config = config_dir(world);
    std::fs::create_dir_all(&config).expect("failed to create config");
    std::fs::write(config.join(".rocm-cli-root"), "created by ROCm CLI\n")
        .expect("failed to mark config");
}

fn set_env(world: &mut E2eWorld, key: &'static str, value: impl Into<OsString>) {
    world.command_env.retain(|(existing, _)| *existing != key);
    world.command_env.push((key, value.into()));
}

/// The environment every run here gets: HOME (and USERPROFILE, which is where
/// Windows finds it), the config, data and cache folders, the uv cache and the
/// Hugging Face cache, all inside the scenario's own folder, so nothing a run
/// resolves can reach the runner's shared caches. A Given step overrides one
/// through `world.command_env`, which is kept (not consumed) so a scenario can
/// re-run the command with different flags.
fn isolated_env(world: &E2eWorld) -> Vec<(&'static str, OsString)> {
    let root = root(world).to_path_buf();
    let home = home(world);
    std::fs::create_dir_all(&home).expect("failed to create isolated HOME");
    let mut env: Vec<(&'static str, OsString)> = vec![
        ("HOME", home.clone().into_os_string()),
        // Windows reads the home folder from USERPROFILE first.
        ("USERPROFILE", home.into_os_string()),
        // Not the world's folders: the harness pre-creates those (so they are
        // not ones ROCm CLI created, and carry no marker), and on CI its cache
        // can be shared across scenarios, while an uninstall removes the cache
        // folder. These start absent, as on a machine before ROCm CLI ran.
        ("ROCM_CLI_CONFIG_DIR", config_dir_at(&root).into_os_string()),
        (
            "ROCM_CLI_DATA_DIR",
            home_at(&root).join(".rocm").join("data").into_os_string(),
        ),
        (
            "ROCM_CLI_CACHE_DIR",
            home_at(&root).join(".rocm").join("cache").into_os_string(),
        ),
        ("UV_CACHE_DIR", root.join("uv-cache").into_os_string()),
        ("HF_HOME", root.join("hf-home").into_os_string()),
    ];
    for (key, value) in &world.command_env {
        env.retain(|(existing, _)| existing != key);
        env.push((key, value.clone()));
    }
    env
}

/// [`isolated_env`] as text, for the pseudo-terminal runner.
fn isolated_env_text(world: &E2eWorld) -> Vec<(&'static str, String)> {
    isolated_env(world)
        .into_iter()
        .map(|(key, value)| (key, value.to_string_lossy().into_owned()))
        .collect()
}

/// Run `rocm uninstall --keep-binaries <flags>` confined to the scenario root.
pub(super) fn run_uninstall(world: &mut E2eWorld, flags: &[&str]) {
    run_uninstall_in(world, flags, None);
}

/// [`run_uninstall`] with the working directory set, for a relative setting.
fn run_uninstall_in(world: &mut E2eWorld, flags: &[&str], cwd: Option<&Path>) {
    let mut args = vec![cmd::UNINSTALL, "--keep-binaries"];
    args.extend_from_slice(flags);
    assert_keeps_binaries(&args);
    run_command_in(world, &args, cwd);
}

/// Run `rocm <args>` confined to the scenario root (see [`isolated_env`]).
pub(super) fn run_command_in(world: &mut E2eWorld, args: &[&str], cwd: Option<&Path>) {
    run_binary_in(world, &crate::rocm_binary(), args, cwd);
}

/// [`run_command_in`] for a `rocm` other than the one under test: a copy of it
/// somewhere else, whose own folder is what `rocm uninstall` judges.
pub(super) fn run_binary_in(world: &mut E2eWorld, binary: &str, args: &[&str], cwd: Option<&Path>) {
    let env = isolated_env(world);
    let mut cmd = std::process::Command::new(binary);
    cmd.args(args);
    if let Some(cwd) = cwd {
        cmd.current_dir(cwd);
    }
    world.isolate_cmd(&mut cmd);
    for (key, value) in env {
        cmd.env(key, value);
    }
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    let rc = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    crate::record_command(world.current_scenario.as_deref(), args, rc, &stdout);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(String::from_utf8_lossy(&output.stderr).to_string());
    world.cli_rc = Some(rc);
}

/// Run `rocm` under a pseudo-terminal, confined to the scenario's folders like
/// every other uninstall here, so the command sees a terminal on both streams as
/// a person typing it would.
fn spawn_at_terminal(world: &E2eWorld, args: &[&str]) -> TuiSession {
    assert_keeps_binaries(args);
    let env = isolated_env_text(world);
    let env = env
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect::<Vec<_>>();
    TuiSession::spawn_with_env(world, args, &env)
        .unwrap_or_else(|e| panic!("failed to run {args:?} at a terminal: {e}"))
}

// ── Given ──────────────────────────────────────────────────────────

#[given("the cache folder is a link to another folder holding the user's files")]
async fn cache_is_live_link(world: &mut E2eWorld) {
    let target = link_target(world);
    std::fs::create_dir_all(&target).expect("failed to create link target");
    std::fs::write(target.join(USER_FILE), "user data").expect("failed to write user file");
    E2eWorld::link_directory(&target, &cache_link(world)).expect("failed to plant cache link");
}

#[given("the config folder is a link to another folder that also holds the cache")]
async fn config_is_link_holding_cache(world: &mut E2eWorld) {
    let cache = linked_config_target(world).join("cache");
    std::fs::create_dir_all(&cache).expect("failed to create the linked folder");
    std::fs::write(cache.join(USER_FILE), "cached").expect("failed to write the cached file");
    E2eWorld::link_directory(&linked_config_target(world), &linked_config(world))
        .expect("failed to plant the config link");
}

#[given("the cache folder is a link to a folder inside the config folder")]
async fn cache_is_link_into_config(world: &mut E2eWorld) {
    let target = nested_link_target(world);
    std::fs::create_dir_all(&target).expect("failed to create link target");
    std::fs::write(target.join(USER_FILE), "user data").expect("failed to write user file");
    E2eWorld::link_directory(&target, &nested_cache_link(world))
        .expect("failed to plant cache link");
}

#[given("the cache folder is a link to a folder that no longer exists")]
async fn cache_is_dangling_link(world: &mut E2eWorld) {
    let gone = root(world).join("gone");
    assert!(
        std::fs::symlink_metadata(&gone).is_err(),
        "the link target must not exist"
    );
    // Unlike `cache_is_live_link`/`cache_is_link_into_config` above, this step
    // plants nothing under `home` as a side effect, so nothing has created it
    // yet; the link itself now lives there.
    std::fs::create_dir_all(home(world)).expect("failed to create isolated HOME");
    E2eWorld::link_directory(&gone, &cache_link(world)).expect("failed to plant cache link");
}

/// A cache setting the kernel cannot check: its parent is a link to itself.
fn looping_cache(world: &E2eWorld) -> PathBuf {
    root(world).join("loop").join("cache")
}

#[given("the config folder holds the user's files")]
async fn config_holds_user_files(world: &mut E2eWorld) {
    let config = config_dir(world);
    std::fs::create_dir_all(&config).expect("failed to create config folder");
    std::fs::write(config.join(USER_FILE), "user data").expect("failed to write user file");
}

#[given("the config folder holds a file of two mebibytes")]
async fn config_holds_two_mebibytes(world: &mut E2eWorld) {
    let config = config_dir(world);
    std::fs::create_dir_all(&config).expect("failed to create config folder");
    std::fs::write(config.join("weights.bin"), vec![0_u8; 2 * 1024 * 1024])
        .expect("failed to write the large file");
}

#[given("the data folder holds the user's files")]
async fn data_holds_user_files(world: &mut E2eWorld) {
    let data = data_dir(world);
    std::fs::create_dir_all(&data).expect("failed to create data folder");
    std::fs::write(data.join(USER_FILE), "user data").expect("failed to write user file");
}

#[given("the cache folder is reached through a link that points at itself")]
async fn cache_behind_looping_link(world: &mut E2eWorld) {
    let looping = root(world).join("loop");
    E2eWorld::link_directory(&looping, &looping).expect("failed to plant looping link");
}

#[given("the data folder is set to the top of the filesystem")]
async fn data_is_filesystem_root(world: &mut E2eWorld) {
    set_env(world, "ROCM_CLI_DATA_DIR", "/");
}

#[given("the data folder is set to the user's home folder, which holds the user's files")]
async fn data_is_home(world: &mut E2eWorld) {
    let file = user_file_in_home(world);
    std::fs::create_dir_all(file.parent().expect("parent")).expect("failed to create home");
    std::fs::write(&file, "user data").expect("failed to write user file");
    // The config folder exists too, so a refusal that still removed the other
    // roots would show.
    plant_config_rocm_cli_created(world);
    let home = home(world);
    set_env(world, "ROCM_CLI_DATA_DIR", home);
}

#[given(
    "the cache folder is set to the user's own cache folder, which holds the uv and model caches"
)]
async fn cache_holds_shared_caches(world: &mut E2eWorld) {
    let dot_cache = home(world).join(".cache");
    let uv = dot_cache.join("uv");
    let hf = dot_cache.join("huggingface");
    std::fs::create_dir_all(&uv).expect("failed to create uv cache");
    std::fs::create_dir_all(hf.join("hub")).expect("failed to create model cache");
    std::fs::write(uv.join("blob"), "wheel").expect("failed to write uv blob");
    set_env(world, "ROCM_CLI_CACHE_DIR", dot_cache);
    set_env(world, "UV_CACHE_DIR", uv);
    set_env(world, "HF_HOME", hf);
}

// ── When ───────────────────────────────────────────────────────────

#[when("the user uninstalls only the cache, writing its folder with a trailing slash")]
async fn uninstall_cache_trailing_slash(world: &mut E2eWorld) {
    let setting = format!("{}/", cache_link(world).display());
    set_env(world, "ROCM_CLI_CACHE_DIR", setting);
    run_uninstall(world, &["--yes", "--keep-config", "--keep-data"]);
}

#[when("the user previews an uninstall of only the cache")]
async fn preview_uninstall_cache(world: &mut E2eWorld) {
    let setting = cache_link(world);
    set_env(world, "ROCM_CLI_CACHE_DIR", setting);
    run_uninstall(world, &["--dry-run", "--keep-config", "--keep-data"]);
}

#[when("the user uninstalls only the cache")]
async fn uninstall_cache(world: &mut E2eWorld) {
    let setting = cache_link(world);
    set_env(world, "ROCM_CLI_CACHE_DIR", setting);
    run_uninstall(world, &["--yes", "--keep-config", "--keep-data"]);
}

#[when("the user uninstalls the linked config and the cache behind it")]
async fn uninstall_linked_config_and_cache(world: &mut E2eWorld) {
    let config = linked_config(world);
    let cache = config.join("cache");
    set_env(world, "ROCM_CLI_CONFIG_DIR", config);
    set_env(world, "ROCM_CLI_CACHE_DIR", cache);
    run_uninstall(world, &["--yes", "--keep-data"]);
}

/// A plain folder in the home folder to step out of, so a cache setting can be
/// written with a `..` that the plan does not fold.
fn stepping_stone(world: &E2eWorld) -> PathBuf {
    home(world).join("stepping-stone")
}

#[given("a plain folder in the home folder")]
async fn plain_folder_in_home(world: &mut E2eWorld) {
    std::fs::create_dir_all(stepping_stone(world)).expect("failed to create the folder");
}

#[when(
    "the user uninstalls the linked config and the cache written with a step back out of that folder"
)]
async fn uninstall_linked_config_and_cache_with_dotdot(world: &mut E2eWorld) {
    let config = linked_config(world);
    let cache = cache_with_step_back(world);
    set_env(world, "ROCM_CLI_CONFIG_DIR", config);
    set_env(world, "ROCM_CLI_CACHE_DIR", cache);
    run_uninstall(world, &["--yes", "--keep-data"]);
}

#[then("the review lists the cache for removal")]
async fn review_lists_cache_for_removal(world: &mut E2eWorld) {
    // The plan does not match this spelling to the link, so unlike uninstall-35
    // the cache is not set aside: it is listed, and only the run finds it cut off.
    let spelled = cache_with_step_back(world);
    let line = format!("  - cache: {}", spelled.display());
    assert!(
        screen_lines(world).contains(&line),
        "expected a `{line}` line:\n{}",
        output(world)
    );
}

#[then("the run says it left the cache in place where it still is")]
async fn run_leaves_cache_in_place(world: &mut E2eWorld) {
    let spelled = cache_with_step_back(world);
    let really = linked_config_target_real(world).join("cache");
    let said = format!(
        "warning: left cache {} in place: it can no longer be reached by that path, and is \
         still at {}",
        spelled.display(),
        really.display()
    );
    assert!(
        screen_lines(world).contains(&said),
        "expected a `{said}` line:\n{}",
        output(world)
    );
}

#[when("the user previews an uninstall of the config and the linked cache")]
async fn preview_uninstall_config_and_linked_cache(world: &mut E2eWorld) {
    let setting = nested_cache_link(world);
    set_env(world, "ROCM_CLI_CACHE_DIR", setting);
    run_uninstall(world, &["--dry-run", "--keep-data"]);
}

#[when("the user uninstalls the config and the linked cache")]
async fn uninstall_config_and_linked_cache(world: &mut E2eWorld) {
    let setting = nested_cache_link(world);
    set_env(world, "ROCM_CLI_CACHE_DIR", setting);
    run_uninstall(world, &["--yes", "--keep-data"]);
}

#[when("the user uninstalls the config and the cache")]
async fn uninstall_config_and_cache(world: &mut E2eWorld) {
    let cache = looping_cache(world);
    set_env(world, "ROCM_CLI_CACHE_DIR", cache);
    run_uninstall(world, &["--yes", "--keep-data"]);
}

#[when("the user previews an uninstall")]
async fn preview_uninstall(world: &mut E2eWorld) {
    run_uninstall(world, &["--dry-run"]);
}

#[when("the user uninstalls")]
async fn uninstall_everything(world: &mut E2eWorld) {
    run_uninstall(world, &["--yes"]);
}

#[when("the user uninstalls again with the flag the refusal advised")]
async fn uninstall_with_advised_flag(world: &mut E2eWorld) {
    // Take the flag from the message rather than restating it, so this proves
    // the advice the user actually reads.
    let message = format!(
        "{}{}",
        world.cli_output.as_deref().unwrap_or(""),
        world.cli_stderr.as_deref().unwrap_or("")
    );
    let flag = message
        .split("e-run with ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .filter(|word| word.starts_with("--keep-"))
        .unwrap_or_else(|| panic!("the refusal named no `re-run with --keep-...`:\n{message}"))
        .to_owned();
    run_uninstall(world, &["--yes", &flag]);
}

/// Without `--yes` the run reaches the confirmation gate; the harness gives the
/// binary no terminal, which is the case the gate has to refuse.
#[when("the user uninstalls the config without confirming")]
async fn uninstall_config_unconfirmed(world: &mut E2eWorld) {
    run_config_only(world, &config_only_args(false));
}

/// Run `rocm uninstall` of the config folder only, without `--yes`, under a real
/// terminal, wait for the confirmation prompt and send `keys` as the answer.
///
/// The piped harness can never reach the prompt (no terminal, so the command is
/// refused first); a pseudo-terminal is the only way to answer it. The screen
/// the user would be looking at is kept as the scenario's output.
async fn answer_uninstall_prompt(world: &mut E2eWorld, keys: &str) {
    let mut session = spawn_at_terminal(world, &config_only_args(false));
    session
        .wait_for_screen("Proceed with uninstall? [y/N]:", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the confirmation prompt never appeared: {e}"));
    session
        .send(keys)
        .unwrap_or_else(|e| panic!("failed to answer the prompt: {e}"));
    let rc = session
        .wait_for_exit_code(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the CLI never exited after the answer: {e}"));
    world.cli_output = Some(session.screen_text());
    world.cli_rc = Some(rc);
    world.tui = Some(session);
}

#[when(
    "the user is asked to confirm an uninstall on a real terminal and types an answer that is neither yes nor no"
)]
async fn uninstall_prompt_unrecognized(world: &mut E2eWorld) {
    answer_uninstall_prompt(world, "maybe\r").await;
}

#[when(
    "the user is asked to confirm an uninstall on a real terminal and ends the input instead of answering"
)]
async fn uninstall_prompt_end_of_input(world: &mut E2eWorld) {
    // Ctrl-D on an empty line: the terminal reports end of input and echoes
    // nothing, which is what left the cursor on the prompt line.
    answer_uninstall_prompt(world, "\x04").await;
}

#[when("the user is asked to confirm an uninstall on a real terminal and types no")]
async fn uninstall_prompt_no(world: &mut E2eWorld) {
    answer_uninstall_prompt(world, "no\r").await;
}

/// Whether `line` lists `path` under `kind` as something to remove, with or
/// without the size the review prints after the path. A refused root's line
/// carries ` is <reason>` after the path instead, so it never matches.
fn lists_for_removal(line: &str, kind: &str, path: &str) -> bool {
    let entry = format!("  - {kind}: {path}");
    line == entry || line.starts_with(&format!("{entry} ("))
}

/// The screen's lines with trailing padding removed.
fn screen_lines(world: &E2eWorld) -> Vec<String> {
    output(world)
        .lines()
        .map(|l| l.trim_end().to_owned())
        .collect()
}

#[then("the user is told the answer was not understood and is treated as no")]
async fn told_answer_not_understood(world: &mut E2eWorld) {
    let lines = screen_lines(world);
    let expected = "\"maybe\" is not yes or no; treating it as no.";
    assert!(
        lines.iter().any(|l| l == expected),
        "expected a `{expected}` line on the terminal:\n{}",
        output(world)
    );
}

#[then("the user is not told the answer was misunderstood")]
async fn not_told_answer_misunderstood(world: &mut E2eWorld) {
    assert!(
        !output(world).contains("is not yes or no"),
        "a plain no must not be commented on:\n{}",
        output(world)
    );
}

#[then("the uninstall is reported as cancelled")]
async fn uninstall_reported_cancelled(world: &mut E2eWorld) {
    assert!(
        screen_lines(world)
            .iter()
            .any(|l| l == "uninstall cancelled"),
        "expected an `uninstall cancelled` line on its own:\n{}",
        output(world)
    );
}

/// What a script sees when a person said no: not success (0), and not a
/// failure (1) either. The number is the literal `rocm fix` publishes as
/// `declined` and the README gives for these commands, asserted here rather
/// than read from the constant production returns, which would follow the
/// constant to whatever it became. The scenarios of the commands that end a no
/// this way reuse this step.
#[then("the command ends with the status for a declined confirmation, not the one for success")]
async fn ends_with_the_declined_status(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    assert_eq!(
        rc,
        5,
        "declining must end with the declined status, got exit {rc}:\n{}",
        output(world)
    );
}

#[then("the review shows the config folder holds 2.0 MiB")]
async fn review_shows_config_size(world: &mut E2eWorld) {
    let line = format!("  - config: {} (2.0 MiB)", config_dir(world).display());
    assert!(
        screen_lines(world).contains(&line),
        "expected a `{line}` line:\n{}",
        output(world)
    );
}

#[then("the review says removal cannot be undone before the question is asked")]
async fn review_says_permanent_before_prompt(world: &mut E2eWorld) {
    let lines = screen_lines(world);
    let said = lines
        .iter()
        .position(|l| {
            l == "Removal is permanent: nothing is moved to a trash, and rocm keeps no copy."
        })
        .unwrap_or_else(|| {
            panic!(
                "the review never said removal is permanent:\n{}",
                output(world)
            )
        });
    let asked = lines
        .iter()
        .position(|l| l.starts_with("Proceed with uninstall? [y/N]:"))
        .unwrap_or_else(|| panic!("the question was never asked:\n{}", output(world)));
    assert!(
        said < asked,
        "removal was said to be permanent only after the question:\n{}",
        output(world)
    );
}

#[then("the review shows the cache as a link that is unlinked and not followed")]
async fn review_says_link_only(world: &mut E2eWorld) {
    // Pins the wording only. That removal really unlinks without following is
    // proved by `uninstall-01`, and that a target inside another listed folder
    // goes with that folder by `uninstall-33`, which is why the wording
    // promises neither that the target is kept nor that it is removed.
    let line = format!(
        "  - cache: {} (a link: this entry unlinks it and does not follow it)",
        cache_link(world).display()
    );
    assert!(
        screen_lines(world).contains(&line),
        "expected a `{line}` line:\n{}",
        output(world)
    );
}

#[then("the review shows the linked cache as a link that is unlinked and not followed")]
async fn review_says_nested_link_only(world: &mut E2eWorld) {
    let line = format!(
        "  - cache: {} (a link: this entry unlinks it and does not follow it)",
        nested_cache_link(world).display()
    );
    assert!(
        screen_lines(world).contains(&line),
        "expected a `{line}` line:\n{}",
        output(world)
    );
}

#[then("the review does not say what the link points to is kept")]
async fn review_does_not_promise_target(world: &mut E2eWorld) {
    // The behavior this guards is `uninstall-33`: removing the config folder
    // takes the target with it, so a review saying "kept" would be false.
    assert!(
        !output(world).contains("is kept"),
        "the review promised the link's target survives:\n{}",
        output(world)
    );
}

#[then("the folder inside the config folder that the link pointed to is gone")]
async fn nested_target_gone(world: &mut E2eWorld) {
    let target = nested_link_target(world);
    assert!(
        std::fs::symlink_metadata(&target).is_err(),
        "{} is inside the config folder, so removing it must take it too:\n{}",
        target.display(),
        output(world)
    );
}

#[then("the cancellation is reported on its own line, not on the prompt line")]
async fn cancellation_on_its_own_line(world: &mut E2eWorld) {
    let lines = screen_lines(world);
    let prompt = lines
        .iter()
        .find(|l| l.starts_with("Proceed with uninstall? [y/N]:"))
        .unwrap_or_else(|| panic!("no prompt line on the terminal:\n{}", output(world)));
    assert_eq!(
        prompt,
        "Proceed with uninstall? [y/N]:",
        "nothing may follow the prompt after the input ended:\n{}",
        output(world)
    );
    assert!(
        lines.iter().any(|l| l == "uninstall cancelled"),
        "expected an `uninstall cancelled` line on its own:\n{}",
        output(world)
    );
}

/// The cache folder a default install in [`home`] uses (`~/.rocm/cache`).
fn default_cache(world: &E2eWorld) -> PathBuf {
    home(world).join(".rocm").join("cache")
}

/// The config folder an install isolated by `ROCM_CLI_CONFIG_DIR` and
/// `ROCM_CLI_DATA_DIR` alone uses. Inside the scenario's home but not under
/// `~/.rocm`: on Windows the scenario root is itself under
/// `C:\\Users\\<runner>`, so a folder outside the scenario home would be
/// another user's home there, and refused.
fn isolated_config(world: &E2eWorld) -> PathBuf {
    home(world).join("rocm-isolated").join("config")
}

/// The data folder of that isolated install; see [`isolated_config`].
fn isolated_data(world: &E2eWorld) -> PathBuf {
    home(world).join("rocm-isolated").join("data")
}

/// Where the cache folder belongs when only the config and data folders are
/// set: inside the isolated install's data folder.
fn data_cache(world: &E2eWorld) -> PathBuf {
    isolated_data(world).join("cache")
}

/// Run `rocm` with the config and data folders set but no cache folder, as an
/// install isolated by `ROCM_CLI_CONFIG_DIR` and `ROCM_CLI_DATA_DIR` alone is.
/// HOME (and USERPROFILE, which is where Windows finds it) is the scenario's
/// own, so a cache resolved to the default lands in [`default_cache`], not the
/// runner's.
fn run_without_cache_setting(world: &mut E2eWorld, args: &[&str]) {
    run_isolated_without_cache_setting(world, args, false);
}

/// [`run_without_cache_setting`], optionally with no Hugging Face setting either:
/// `HF_HOME` and `HUGGINGFACE_HUB_CACHE` are cleared instead of `HF_HOME` being
/// pointed into the root, so the lookup falls back to the default under HOME. The
/// harness may inherit `HUGGINGFACE_HUB_CACHE` from the runner, and it would
/// redirect a lookup this means to leave default.
fn run_isolated_without_cache_setting(
    world: &mut E2eWorld,
    args: &[&str],
    default_hugging_face_cache: bool,
) {
    let root = root(world).to_path_buf();
    let home = home(world);
    std::fs::create_dir_all(&home).expect("failed to create isolated HOME");
    let home = home.display().to_string();
    let config = isolated_config(world).display().to_string();
    let data = isolated_data(world).display().to_string();
    let uv = root.join("uv-cache").display().to_string();
    let hf = root.join("hf-home").display().to_string();
    let mut envs = vec![
        ("HOME", home.as_str()),
        ("USERPROFILE", home.as_str()),
        ("ROCM_CLI_CONFIG_DIR", config.as_str()),
        ("ROCM_CLI_DATA_DIR", data.as_str()),
        ("UV_CACHE_DIR", uv.as_str()),
    ];
    let mut unset = vec!["ROCM_CLI_CACHE_DIR"];
    if default_hugging_face_cache {
        unset.extend(["HF_HOME", "HUGGINGFACE_HUB_CACHE"]);
    } else {
        envs.push(("HF_HOME", hf.as_str()));
    }
    let (stdout, stderr, rc) = crate::run_rocm_with_env_and_unset(world, args, &envs, &unset);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[given("a default install's cache folder in the user's home holds the user's files")]
async fn default_cache_holds_user_files(world: &mut E2eWorld) {
    let cache = default_cache(world);
    std::fs::create_dir_all(&cache).expect("failed to create the default cache folder");
    std::fs::write(cache.join(USER_FILE), "user data").expect("failed to write user file");
}

#[given("the data folder's own cache folder holds a cache file")]
async fn data_cache_holds_file(world: &mut E2eWorld) {
    let cache = data_cache(world);
    std::fs::create_dir_all(&cache).expect("failed to create the data folder's cache folder");
    std::fs::write(cache.join("cached.bin"), "cached").expect("failed to write cache file");
    std::fs::create_dir_all(isolated_config(world)).expect("failed to create the config folder");
}

#[when("the user asks what ROCm CLI keeps on disk with only the config and data folders set")]
async fn storage_without_cache_setting(world: &mut E2eWorld) {
    run_without_cache_setting(world, &[cmd::STORAGE, cmd::storage::REPORT]);
}

#[when("the user uninstalls with only the config and data folders set")]
async fn uninstall_without_cache_setting(world: &mut E2eWorld) {
    run_without_cache_setting(world, &[cmd::UNINSTALL, "--yes", "--keep-binaries"]);
}

#[then("the storage report names the cache folder inside the data folder")]
async fn storage_names_data_cache(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    let stdout = output(world);
    assert_eq!(rc, 0, "storage report must exit 0:\n{stdout}");
    let row = stdout
        .lines()
        .find(|line| line.trim_start().starts_with("- ROCm CLI cache folder:"))
        .unwrap_or_else(|| panic!("the report must name the cache folder:\n{stdout}"));
    let expected = format!("({})", data_cache(world).display());
    assert!(
        row.ends_with(&expected),
        "the cache folder must be the one inside the data folder {expected}, got `{row}`:\n{stdout}"
    );
}

#[then("the uninstall does not name the default install's cache folder")]
async fn uninstall_skips_default_cache(world: &mut E2eWorld) {
    let stdout = output(world);
    let default = default_cache(world).display().to_string();
    assert!(
        !stdout.contains(&default),
        "an uninstall of an isolated install must not touch {default}:\n{stdout}"
    );
    // It removed exactly one cache folder, and that one is the isolated
    // install's own; zero removals must not pass.
    let expected = format!("removed cache {}", data_cache(world).display());
    let removals: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("removed cache "))
        .collect();
    assert_eq!(
        removals,
        vec![expected.as_str()],
        "the uninstall must report removing exactly the data folder's cache:\n{stdout}"
    );
}

#[then("the data folder's own cache folder is gone")]
async fn data_cache_gone(world: &mut E2eWorld) {
    let cache = data_cache(world);
    // `symlink_metadata`, not `exists`: a dangling link left behind is not gone.
    assert!(
        std::fs::symlink_metadata(&cache).is_err(),
        "the uninstall left {} behind:
{}",
        cache.display(),
        output(world)
    );
}

#[then("the default install's cache folder still holds the user's files")]
async fn default_cache_intact(world: &mut E2eWorld) {
    let file = default_cache(world).join(USER_FILE);
    assert!(
        file.is_file(),
        "uninstalling the isolated install deleted {}:\n{}",
        file.display(),
        output(world)
    );
}

/// Every place the CLI keeps state when only the config and data folders are
/// set: those two, the cache folder inside the data folder, and the default
/// `~/.rocm` that a stray write would land in.
fn state_folders(world: &E2eWorld) -> Vec<PathBuf> {
    vec![
        isolated_config(world),
        isolated_data(world),
        data_cache(world),
        home(world).join(".rocm"),
    ]
}

#[given("ROCm CLI has never created its folders in the user's home")]
async fn no_folders_yet(world: &mut E2eWorld) {
    // A machine ROCm CLI never touched has none of the folders it would use.
    for folder in state_folders(world) {
        assert!(
            std::fs::symlink_metadata(&folder).is_err(),
            "the scenario must start without {}",
            folder.display()
        );
    }
}

#[when("the user dry-runs an uninstall")]
async fn dry_run_uninstall(world: &mut E2eWorld) {
    run_without_cache_setting(world, &[cmd::UNINSTALL, "--keep-binaries", "--dry-run"]);
}

#[then("the uninstall reports that nothing would be removed")]
async fn reports_nothing_to_remove(world: &mut E2eWorld) {
    let stdout = output(world);
    assert!(
        stdout.contains("Nothing managed by rocm-cli would be removed."),
        "a machine with no folders has nothing to remove:\n{stdout}"
    );
}

#[then("ROCm CLI has still not created its folders")]
async fn still_no_folders(world: &mut E2eWorld) {
    for folder in state_folders(world) {
        assert!(
            std::fs::symlink_metadata(&folder).is_err(),
            "the dry run created {}:\n{}",
            folder.display(),
            output(world)
        );
    }
}

// ── Then ───────────────────────────────────────────────────────────

pub(super) fn output(world: &E2eWorld) -> &str {
    world
        .cli_output
        .as_deref()
        .expect("no CLI output captured - did the When step run?")
}

pub(super) fn stderr(world: &E2eWorld) -> &str {
    world.cli_stderr.as_deref().unwrap_or("")
}

const fn rc(world: &E2eWorld) -> i32 {
    world.cli_rc.expect("no exit code captured")
}

#[then("the uninstall succeeds")]
async fn uninstall_succeeds(world: &mut E2eWorld) {
    assert!(
        rc(world) == 0,
        "uninstall must exit 0, got {}\nstdout:\n{}\nstderr:\n{}",
        rc(world),
        output(world),
        stderr(world)
    );
}

#[then("the uninstall reports the cache link as removed")]
async fn reports_link_removed(world: &mut E2eWorld) {
    // The line names the link itself, without the trailing slash it was
    // configured with: that is the entry that is removed, so it is what the
    // plan and the confirmation show.
    let line = format!("removed cache {}", cache_link(world).display());
    let stdout = output(world);
    assert!(
        stdout.lines().any(|l| l == line),
        "expected a `{line}` line:\n{stdout}"
    );
}

#[then("the review says the cache behind the link is left in place")]
async fn review_leaves_cache_behind_link(world: &mut E2eWorld) {
    let link = linked_config(world);
    let cache = link.join("cache");
    let left = format!(
        "  - cache {} is behind the link {}, which is removed without being followed, so it is \
         left in place (really at {}); delete it yourself if you no longer need it",
        cache.display(),
        link.display(),
        linked_config_target_real(world).join("cache").display()
    );
    let lines = screen_lines(world);
    assert!(
        lines.contains(&left),
        "expected a `{left}` line:\n{}",
        output(world)
    );
    // Under `Left alone:`, not somewhere a reader would take for a removal.
    let heading = lines
        .iter()
        .rposition(|line| line == "Left alone:")
        .unwrap_or_else(|| panic!("no `Left alone:` section:\n{}", output(world)));
    let at = lines
        .iter()
        .position(|line| *line == left)
        .expect("asserted above");
    assert!(
        at > heading,
        "the line is not under `Left alone:`:\n{}",
        output(world)
    );
    // The listing of what would be removed names the link and not the cache.
    assert!(
        lines.contains(&format!("  - config: {}", link.display())),
        "the config link is not listed for removal:\n{}",
        output(world)
    );
    assert!(
        !lines.contains(&format!("  - cache: {}", cache.display())),
        "the cache is listed for removal:\n{}",
        output(world)
    );
}

#[when("the user uninstalls the linked config with the data folder set to where it points")]
async fn uninstall_linked_config_and_data_at_target(world: &mut E2eWorld) {
    let config = linked_config(world);
    set_env(world, "ROCM_CLI_CONFIG_DIR", config.clone());
    set_env(world, "ROCM_CLI_DATA_DIR", linked_config_target(world));
    set_env(world, "ROCM_CLI_CACHE_DIR", config.join("cache"));
    run_uninstall(world, &["--yes"]);
}

#[then("the review says the cache goes with the data folder that holds it")]
async fn review_says_cache_goes_with_data(world: &mut E2eWorld) {
    let link = linked_config(world);
    let cache = link.join("cache");
    let target = linked_config_target_real(world);
    let said = format!(
        "  - cache {} is behind the link {}, which is removed without being followed, so it is \
         not removed by that path; it goes with the data folder {}, which holds it (really at {})",
        cache.display(),
        link.display(),
        target.display(),
        target.join("cache").display()
    );
    let lines = screen_lines(world);
    let at = lines
        .iter()
        .position(|line| *line == said)
        .unwrap_or_else(|| panic!("expected a `{said}` line:\n{}", output(world)));
    // A removal is under `Please review:`, not filed as something left alone.
    let review = lines
        .iter()
        .position(|line| line == "Please review:")
        .unwrap_or_else(|| panic!("no `Please review:` section:\n{}", output(world)));
    let left_alone = lines.iter().position(|line| line == "Left alone:");
    assert!(
        review < at && left_alone.is_none_or(|left| at < left),
        "the line is not under `Please review:`:\n{}",
        output(world)
    );
    // The cache is not also listed as a removal of its own; the folders that
    // hold it are.
    assert!(
        !lines.contains(&format!("  - cache: {}", cache.display())),
        "the cache is listed for removal as well:\n{}",
        output(world)
    );
    for listed in [
        format!("  - config: {}", link.display()),
        format!("  - data: {}", linked_config_target(world).display()),
    ] {
        assert!(
            lines.contains(&listed),
            "expected a `{listed}` line:\n{}",
            output(world)
        );
    }
    assert!(
        !output(world).contains("left in place"),
        "the review promised the cache stays although the data folder holds it:\n{}",
        output(world)
    );
}

#[then("the folder the linked config points to is gone with the cache in it")]
async fn linked_target_gone(world: &mut E2eWorld) {
    let target = linked_config_target(world);
    assert!(
        std::fs::symlink_metadata(&target).is_err(),
        "{} still exists although the data folder holding it was removed:\n{}",
        target.display(),
        output(world)
    );
}

#[then("the linked config folder is gone")]
async fn linked_config_gone(world: &mut E2eWorld) {
    let link = linked_config(world);
    assert!(
        std::fs::symlink_metadata(&link).is_err(),
        "the config link {} must be removed:\n{}",
        link.display(),
        output(world)
    );
}

#[then("the cache behind the link still holds its files")]
async fn cache_behind_link_intact(world: &mut E2eWorld) {
    let file = linked_config_target(world).join("cache").join(USER_FILE);
    assert!(
        file.is_file(),
        "{} was removed although it was reported as left in place:\n{}",
        file.display(),
        output(world)
    );
}

#[then("the uninstall does not report the cache as removed")]
async fn cache_not_reported_removed(world: &mut E2eWorld) {
    assert!(
        !output(world).contains("removed cache"),
        "the cache was reported as removed:\n{}",
        output(world)
    );
}

#[then("the cache link is gone")]
async fn cache_link_gone(world: &mut E2eWorld) {
    let link = cache_link(world);
    assert!(
        std::fs::symlink_metadata(&link).is_err(),
        "the cache link {} must be removed, not left behind:\n{}",
        link.display(),
        output(world)
    );
}

#[then("the folder the link pointed to still holds the user's files")]
async fn target_intact(world: &mut E2eWorld) {
    let file = link_target(world).join(USER_FILE);
    assert!(
        file.is_file(),
        "uninstall followed the link and deleted {}:\n{}",
        file.display(),
        output(world)
    );
}

#[then(expr = "the uninstall is refused because the data folder {string} is {string}")]
async fn refused_because(world: &mut E2eWorld, folder: String, why: String) {
    let folder = if folder == "<home>" {
        home(world).display().to_string()
    } else {
        folder
    };
    let stdout = output(world);
    assert!(
        rc(world) != 0,
        "a refused uninstall must fail, got exit 0:\n{stdout}"
    );
    // The review lists the root under "Refused", with the reason, and never in
    // the would-be-removed list.
    // Followed by where the folder came from, in parentheses.
    let refused_line = format!("  - data: {folder} is {why} (");
    assert!(
        stdout.lines().any(|line| line.starts_with(&refused_line)),
        "expected `{refused_line}` in the review:\n{stdout}"
    );
    assert!(
        !stdout
            .lines()
            .any(|line| lists_for_removal(line, "data", &folder)),
        "the refused root must not be listed for removal:\n{stdout}"
    );
}

#[then("the refusal advises re-running with --keep-data")]
async fn refusal_advises_keep_data(world: &mut E2eWorld) {
    let message = format!("{}{}", output(world), stderr(world));
    assert!(
        message.contains("e-run with --keep-data to leave it in place."),
        "the refusal must say how to proceed:\n{message}"
    );
}

#[then("the refusal says nothing was removed")]
async fn refusal_says_nothing_removed(world: &mut E2eWorld) {
    // Asserted together with the state in the steps that follow it in the
    // scenario: the home file and the config folder are both still there.
    assert!(
        stderr(world).contains("uninstall refused, nothing was removed"),
        "stderr:\n{}",
        stderr(world)
    );
}

/// The sentence a refusal adds only where nothing can make the folder
/// removable (rocm's `RefusedRoot::advice`).
const NEVER_REMOVES: &str = "ROCm CLI never removes this folder itself";

#[then("the refusal says ROCm CLI never removes that folder itself")]
async fn refusal_says_never_removes(world: &mut E2eWorld) {
    // The scenario's later steps hold the claim to the state: the folder and
    // the files in it are still there after the refusal.
    assert!(
        stderr(world).contains(NEVER_REMOVES),
        "stderr:\n{}",
        stderr(world)
    );
}

#[then("the refusal does not say ROCm CLI never removes that folder")]
async fn refusal_does_not_say_never_removes(world: &mut E2eWorld) {
    // The scenario goes on to mark the folder and remove it, which is why the
    // claim would be false here. Any wording of it, not only today's sentence.
    assert!(
        !stderr(world).contains("never removes") && !output(world).contains("never removes"),
        "an unmarked folder becomes removable once marked:\n{}\n{}",
        output(world),
        stderr(world)
    );
}

#[then("the user's files in the home folder are still there")]
async fn home_files_intact(world: &mut E2eWorld) {
    let file = user_file_in_home(world);
    assert!(
        file.is_file(),
        "uninstall deleted {}:\n{}\n{}",
        file.display(),
        output(world),
        stderr(world)
    );
}

#[then("the config folder is still there")]
async fn config_intact(world: &mut E2eWorld) {
    let config = config_dir(world);
    assert!(
        config.is_dir(),
        "a refused uninstall removed {}:\n{}",
        config.display(),
        output(world)
    );
}

#[then("the config folder is gone")]
async fn config_gone(world: &mut E2eWorld) {
    let config = config_dir(world);
    // `symlink_metadata`, not `exists`: a folder left behind as a dangling
    // link is not gone.
    assert!(
        std::fs::symlink_metadata(&config).is_err(),
        "the uninstall did not remove {}:\n{}",
        config.display(),
        output(world)
    );
}

#[then("the review warns that the uv and model caches will be deleted with the cache folder")]
async fn warns_shared_caches_deleted(world: &mut E2eWorld) {
    let stdout = output(world);
    let dot_cache = home(world).join(".cache");
    let uv = dot_cache.join("uv");
    let hub = dot_cache.join("huggingface").join("hub");
    for (name, path) in [
        ("the uv package cache", uv),
        ("downloaded model files", hub),
    ] {
        let warning = format!(
            "{name} WILL BE DELETED: {} is inside the cache folder being removed ({})",
            path.display(),
            dot_cache.display()
        );
        assert!(
            stdout.contains(&warning),
            "expected `{warning}` in the review:\n{stdout}"
        );
        assert!(
            !stdout.contains(&format!("not removed: {}", path.display())),
            "the review must not also call {} kept:\n{stdout}",
            path.display()
        );
    }
    // Shown in the review, which precedes the confirmation prompt.
    let review_ends = stdout.find("Left alone:").unwrap_or(stdout.len());
    assert!(
        stdout
            .find("WILL BE DELETED")
            .is_some_and(|at| at < review_ends),
        "the warning must be part of the review:\n{stdout}"
    );
    assert!(
        stdout.contains("Re-run with --keep-cache to keep"),
        "the warning must say how to keep the caches:\n{stdout}"
    );
}

#[when("the user uninstalls keeping the cache")]
async fn uninstall_keeping_cache(world: &mut E2eWorld) {
    run_uninstall(world, &["--yes", "--keep-cache"]);
}

#[then("the uv cache is still there")]
async fn uv_cache_kept(world: &mut E2eWorld) {
    let blob = home(world).join(".cache").join("uv").join("blob");
    assert!(
        blob.is_file(),
        "--keep-cache did not keep {}:\n{}",
        blob.display(),
        output(world)
    );
}

#[then("the uv cache is gone")]
async fn uv_cache_gone(world: &mut E2eWorld) {
    let cache = home(world).join(".cache");
    assert!(
        std::fs::symlink_metadata(&cache).is_err(),
        "the review said the uv cache WILL BE DELETED, but {} is still there:\n{}",
        cache.display(),
        output(world)
    );
}

#[then("the uv cache is still there after the preview")]
async fn uv_cache_intact(world: &mut E2eWorld) {
    let blob = home(world).join(".cache").join("uv").join("blob");
    assert!(blob.is_file(), "a dry run deleted {}", blob.display());
    assert!(
        rc(world) == 0,
        "the preview must exit 0:\n{}",
        stderr(world)
    );
}

#[given(
    "the data folder is set to `.`, and the user is in their home folder, which holds their files"
)]
async fn data_is_dot_in_home(world: &mut E2eWorld) {
    let file = user_file_in_home(world);
    std::fs::create_dir_all(file.parent().expect("parent")).expect("failed to create home");
    std::fs::write(&file, "user data").expect("failed to write user file");
    plant_config_rocm_cli_created(world);
    set_env(world, "ROCM_CLI_DATA_DIR", ".");
}

#[when("the user uninstalls from their home folder")]
async fn uninstall_from_home(world: &mut E2eWorld) {
    let home = home(world);
    run_uninstall_in(world, &["--yes"], Some(&home));
}

#[then(expr = "the refusal names {word} as where the data folder came from")]
async fn refusal_names_source(world: &mut E2eWorld, setting: String) {
    let message = format!("{}{}", output(world), stderr(world));
    assert!(
        message.contains(&format!("(set by {setting}"))
            && message.contains(&format!("Point {setting} at a folder of ROCm CLI's own")),
        "the refusal must name {setting} and say to change it:\n{message}"
    );
}

#[then(expr = "the refusal says the data folder {string} resolves to the home folder")]
async fn refusal_says_resolves_to_home(world: &mut E2eWorld, folder: String) {
    let stdout = output(world);
    let home = crate::e2e::runtime_steps::canonical_without_verbatim(&home(world));
    let line = format!(
        "  - data: {folder} is your home folder (set by ROCM_CLI_DATA_DIR; resolves to {})",
        home.display()
    );
    assert!(
        stdout.lines().any(|l| l == line),
        "expected `{line}` in the review:\n{stdout}"
    );
    assert!(rc(world) != 0, "a refused uninstall must fail:\n{stdout}");
}

// ── The marker, and the dashboard's path ───────────────────────────

/// A data folder outside the home folder that ROCm CLI did not mark.
fn unmarked_data(world: &E2eWorld) -> PathBuf {
    root(world).join("srv").join("rocm")
}

#[given("the data folder is a folder outside the home folder without ROCm CLI's marker")]
async fn data_is_unmarked(world: &mut E2eWorld) {
    let data = unmarked_data(world);
    std::fs::create_dir_all(&data).expect("failed to create data folder");
    std::fs::write(data.join("keep.txt"), "user data").expect("failed to write");
    set_env(world, "ROCM_CLI_DATA_DIR", data);
}

#[then("the refusal advises creating the marker if the folder is ROCm CLI's")]
async fn advises_marker(world: &mut E2eWorld) {
    let stdout = output(world);
    let marker = crate::e2e::runtime_steps::canonical_without_verbatim(&unmarked_data(world))
        .join(".rocm-cli-root");
    assert!(rc(world) != 0, "a refused preview must fail:\n{stdout}");
    assert!(
        stdout.contains(&format!(
            "if this folder belongs to ROCm CLI, create {}",
            marker.display()
        )),
        "the refusal must name the marker to create:\n{stdout}"
    );
}

#[when("the user creates the marker the refusal named")]
async fn create_advised_marker(world: &mut E2eWorld) {
    // The marker the refusal names for the data folder, taken from the
    // message itself, so this follows the advice the user reads.
    let stdout = output(world).to_owned();
    let data = crate::e2e::runtime_steps::canonical_without_verbatim(&unmarked_data(world));
    let marker = stdout
        .split("create ")
        .skip(1)
        .filter_map(|rest| rest.split(", or").next())
        .map(str::trim)
        .find(|path| Path::new(path).parent() == Some(data.as_path()))
        .unwrap_or_else(|| panic!("no marker path for {} in:\n{stdout}", data.display()))
        .to_owned();
    std::fs::write(&marker, "").unwrap_or_else(|e| panic!("cannot create {marker}: {e}"));
}

#[then("the preview plans to remove the data folder")]
async fn preview_plans_data(world: &mut E2eWorld) {
    let stdout = output(world);
    assert!(
        rc(world) == 0,
        "the preview must succeed now:\n{stdout}\n{}",
        stderr(world)
    );
    let folder = unmarked_data(world).display().to_string();
    assert!(
        stdout
            .lines()
            .any(|l| lists_for_removal(l, "data", &folder)),
        "expected `  - data: {folder}` in the review:\n{stdout}"
    );
    assert!(!stdout.contains("Refused"), "{stdout}");
}

#[then("the data folder outside the home folder is still there")]
async fn unmarked_data_intact(world: &mut E2eWorld) {
    let file = unmarked_data(world).join("keep.txt");
    assert!(
        file.is_file(),
        "the refused uninstall deleted {}:\n{}\n{}",
        file.display(),
        output(world),
        stderr(world)
    );
}

#[then("the data folder outside the home folder is gone")]
async fn unmarked_data_gone(world: &mut E2eWorld) {
    let data = unmarked_data(world);
    assert!(
        std::fs::symlink_metadata(&data).is_err(),
        "the marked data folder {} was not removed:\n{}",
        data.display(),
        output(world)
    );
}

/// The link in the scenario's home that points at `/proc`.
fn proc_link(world: &E2eWorld) -> PathBuf {
    home(world).join("procfs")
}

#[given("the data folder setting names a file through a link in the home folder to /proc")]
async fn data_is_file_through_proc_link(world: &mut E2eWorld) {
    let link = proc_link(world);
    std::fs::create_dir_all(home(world)).expect("failed to create HOME");
    #[cfg(unix)]
    std::os::unix::fs::symlink("/proc", &link).expect("failed to link /proc");
    set_env(world, "ROCM_CLI_DATA_DIR", link.join("version"));
    // A config folder the uninstall would otherwise remove, so the refusal
    // stopping everything shows in what is left.
    plant_config_rocm_cli_created(world);
}

#[then("the refusal says that file really is in a protected system location")]
async fn refusal_names_real_system_file(world: &mut E2eWorld) {
    let stdout = output(world);
    let line = format!(
        "  - data: {} is a protected system location (set by ROCM_CLI_DATA_DIR; resolves to /proc/version)",
        proc_link(world).join("version").display()
    );
    assert!(rc(world) != 0, "a refused uninstall must fail:\n{stdout}");
    assert!(
        stdout.lines().any(|l| l == line),
        "expected `{line}` in the review:\n{stdout}"
    );
}

#[then("the link in the home folder is still there")]
async fn proc_link_intact(world: &mut E2eWorld) {
    let link = proc_link(world);
    assert!(
        std::fs::symlink_metadata(&link).is_ok_and(|meta| meta.file_type().is_symlink()),
        "the refused uninstall removed {}:\n{}\n{}",
        link.display(),
        output(world),
        stderr(world)
    );
}

#[given("setup.therock_venv points at the user's home folder, which holds their files")]
async fn venv_is_home(world: &mut E2eWorld) {
    let file = user_file_in_home(world);
    std::fs::create_dir_all(file.parent().expect("parent")).expect("failed to create home");
    std::fs::write(&file, "user data").expect("failed to write user file");
    let config = config_dir(world);
    plant_config_rocm_cli_created(world);
    std::fs::write(
        config.join("config.json"),
        serde_json::to_vec(&serde_json::json!({ "setup": { "therock_venv": home(world) } }))
            .expect("json"),
    )
    .expect("failed to write config.json");
    // An empty value is "unset" to ROCm CLI, so discovery falls back to
    // `setup.therock_venv` as it would for a user who never set the variable.
    set_env(world, "ROCM_CLI_DATA_DIR", "");
}

#[when("the dashboard runs an approved uninstall")]
async fn dashboard_uninstall(world: &mut E2eWorld) {
    // The same entry point the dashboard and the assistant use for an approved
    // `rocm_command`: it starts a `rocm` child with the folders pinned.
    let arguments =
        serde_json::json!({ "args": [cmd::UNINSTALL, "--keep-binaries", "--keep-cache"] })
            .to_string();
    run_command_in(
        world,
        &[
            cmd::MCP_CALL,
            "rocm_command",
            "--allow-mutation",
            "--arguments-json",
            &arguments,
        ],
        None,
    );
}

#[then(
    "the refusal names setup.therock_venv and advises --keep-data, not a variable the user never set"
)]
async fn dashboard_refusal_names_venv(world: &mut E2eWorld) {
    let stdout = output(world);
    // `mcp-call` itself succeeds and reports the child's result as JSON; the
    // approved `rocm uninstall` it ran must have failed.
    let reply: serde_json::Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("mcp-call did not print JSON ({e}):\n{stdout}"));
    let child_exit = reply["structuredContent"]["exit_status"].as_i64();
    assert!(
        child_exit.is_some_and(|code| code != 0)
            && reply["isError"] == serde_json::Value::Bool(true),
        "the approved uninstall must exit non-zero, got {child_exit:?}:\n{stdout}"
    );
    assert!(
        stdout.contains("set by setup.therock_venv"),
        "the refusal must name setup.therock_venv:\n{stdout}"
    );
    assert!(
        stdout.contains("Re-run with --keep-data to leave it in place."),
        "the refusal must advise --keep-data:\n{stdout}"
    );
    assert!(
        !stdout.contains("ROCM_CLI_DATA_DIR"),
        "the refusal named a variable the user never set:\n{stdout}"
    );
}

#[then("the uninstall is refused and the user is told to confirm explicitly")]
async fn uninstall_refused_without_yes(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(
        rc,
        1,
        "a refused uninstall must exit 1\nstdout:\n{}\nstderr:\n{stderr}",
        output(world)
    );
    assert!(
        stderr.contains("uninstall requires --yes outside an interactive terminal"),
        "expected the --yes refusal on stderr:\n{stderr}"
    );
    // The help promises the plan is printed before the refusal, so the person
    // who is refused can see what `--yes` would have removed.
    let config = config_dir(world).display().to_string();
    assert!(
        output(world).contains(&config),
        "the plan must name the config folder ({config}) before refusing:\n{}",
        output(world)
    );
}

#[then("the uninstall fails")]
async fn uninstall_fails(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    assert!(
        rc != 0,
        "uninstall must fail, got exit 0\nstdout:\n{}",
        output(world)
    );
}

#[then("the error names the cache folder it could not check")]
async fn error_names_cache(world: &mut E2eWorld) {
    let expected = format!(
        "failed to check the cache folder {}",
        looping_cache(world).display()
    );
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert!(
        stderr.contains(&expected),
        "expected `{expected}` on stderr:\n{stderr}"
    );
}

#[then("the config folder still holds the user's files")]
async fn config_still_holds_user_files(world: &mut E2eWorld) {
    let file = config_dir(world).join(USER_FILE);
    assert!(
        file.is_file(),
        "uninstall removed {} although the plan failed:\n{}",
        file.display(),
        output(world)
    );
}

/// Every run here keeps the binaries: the binary under test must survive, and an
/// uninstall that reached it would delete the program the scenario is running.
/// Checked at the point a run starts, so no step can reach it by accident.
fn assert_keeps_binaries(args: &[&str]) {
    assert!(
        args.contains(&"--keep-binaries"),
        "an uninstall in a scenario must pass --keep-binaries: {args:?}"
    );
}

/// The arguments for uninstalling only the config folder, as a dry run or for real.
fn config_only_args(dry_run: bool) -> Vec<&'static str> {
    let mut args = vec![
        cmd::UNINSTALL,
        "--keep-binaries",
        "--keep-data",
        "--keep-cache",
    ];
    if dry_run {
        args.push("--dry-run");
    }
    args
}

/// Run `rocm` at a terminal (see [`spawn_at_terminal`]), answering its `[y/N]`
/// prompt when `answer` is given.
async fn run_uninstall_at_terminal(world: &mut E2eWorld, args: &[&str], answer: Option<&str>) {
    let mut session = spawn_at_terminal(world, args);
    if let Some(answer) = answer {
        session
            .wait_for_screen("[y/N]:", default_timeout())
            .await
            .unwrap_or_else(|e| panic!("the confirmation prompt never appeared: {e}"));
        session
            .send(&format!("{answer}\r"))
            .unwrap_or_else(|e| panic!("failed to type the answer: {e}"));
    }
    let rc = session
        .wait_for_exit_code(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the uninstall never exited: {e}"));
    world.cli_output = Some(session.screen_text());
    world.cli_stderr = None;
    world.cli_rc = Some(rc);
    world.tui = Some(session);
}

#[when("the user dry-runs an uninstall of only the config")]
async fn dry_run_config_only(world: &mut E2eWorld) {
    run_uninstall(world, &["--keep-data", "--keep-cache", "--dry-run"]);
}

#[when("the user dry-runs an uninstall of only the config at a terminal")]
async fn dry_run_config_only_at_terminal(world: &mut E2eWorld) {
    run_uninstall_at_terminal(world, &config_only_args(true), None).await;
}

#[when("the user runs it again without --dry-run at a terminal and answers yes")]
async fn run_it_again_and_confirm(world: &mut E2eWorld) {
    // The same arguments as the dry run, without `--dry-run`: the step the
    // dry run's last line names.
    run_uninstall_at_terminal(world, &config_only_args(false), Some("y")).await;
}

#[when("the user dry-runs an uninstall that keeps everything at a terminal")]
async fn dry_run_keeping_everything_at_terminal(world: &mut E2eWorld) {
    run_uninstall_at_terminal(
        world,
        &[
            cmd::UNINSTALL,
            "--keep-binaries",
            "--keep-config",
            "--keep-data",
            "--keep-cache",
            "--dry-run",
        ],
        None,
    )
    .await;
}

#[then("the dry run says to run it again without --dry-run")]
async fn dry_run_says_to_run_it_again(world: &mut E2eWorld) {
    let stdout = output(world);
    assert!(
        stdout.contains(
            "Nothing was removed. To remove these items, run it again without --dry-run."
        ),
        "the dry run must say how to remove what it listed:\n{stdout}"
    );
    assert!(
        !stdout.contains("Review uninstall"),
        "the command line has no such control:\n{stdout}"
    );
}

#[then("the dry run lists the config folder")]
async fn dry_run_lists_the_config(world: &mut E2eWorld) {
    let stdout = output(world);
    let config = config_dir(world).display().to_string();
    assert!(
        stdout.contains(&format!("config: {config}")),
        "the plan must list the config folder ({config}):\n{stdout}"
    );
}

#[then("the dry run offers no step to remove anything")]
async fn dry_run_offers_no_step(world: &mut E2eWorld) {
    let stdout = output(world);
    for phrase in [
        "Nothing was removed.",
        "run it again",
        "Review uninstall",
        "approval",
    ] {
        assert!(
            !stdout.contains(phrase),
            "this dry run must not offer {phrase:?}:\n{stdout}"
        );
    }
}

/// The assistant's uninstall preview, called without a model through the hidden
/// `rocm mcp-call` entry point the dashboard and chat use for their tools.
///
/// The one run here made without `--keep-binaries`: called with no flags, the
/// preview plans every folder and the binary under test, and renders the plan.
/// It removes nothing, and it is made without `--allow-mutation`, so the tool
/// refuses a call that would remove something instead of running it.
#[when("the assistant previews an uninstall")]
async fn assistant_previews_uninstall(world: &mut E2eWorld) {
    let arguments = serde_json::json!({ "args": [cmd::UNINSTALL, "--dry-run"] }).to_string();
    run_command_in(
        world,
        &[
            cmd::MCP_CALL,
            "rocm_command",
            "--arguments-json",
            &arguments,
        ],
        None,
    );
}

/// What the preview printed: the command's own text inside the tool result.
fn preview_text(world: &E2eWorld) -> String {
    let result: serde_json::Value = serde_json::from_str(output(world)).unwrap_or_else(|error| {
        panic!("the tool result is not JSON ({error}):\n{}", output(world))
    });
    result["structuredContent"]["stdout"]
        .as_str()
        .unwrap_or_else(|| panic!("the tool result has no command output:\n{}", output(world)))
        .to_owned()
}

#[then("the preview succeeds")]
async fn preview_succeeds(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    assert!(
        rc == 0,
        "the preview must exit 0, got {rc}\nstdout:\n{}\nstderr:\n{}",
        output(world),
        world.cli_stderr.as_deref().unwrap_or("")
    );
    let result: serde_json::Value = serde_json::from_str(output(world)).expect("tool result JSON");
    assert_eq!(
        result["isError"],
        serde_json::Value::Bool(false),
        "the tool reported an error:\n{}",
        output(world)
    );
}

#[then("the preview lists the config folder")]
async fn preview_lists_the_config(world: &mut E2eWorld) {
    let text = preview_text(world);
    let config = config_dir(world).display().to_string();
    assert!(
        text.contains(&format!("config: {config}")),
        "the preview must list the config folder ({config}):\n{text}"
    );
}

#[then("the preview shows how much space the config folder holds")]
async fn preview_shows_config_size(world: &mut E2eWorld) {
    let text = preview_text(world);
    // The `Given` plants one file of this many bytes and nothing else.
    let line = format!(
        "config: {} ({})",
        config_dir(world).display(),
        rocm_core::format_bytes("user data".len() as u64)
    );
    assert!(
        text.contains(&line),
        "the preview must show what the config folder holds (`{line}`):\n{text}"
    );
}

#[then("the preview says removal needs approval")]
async fn preview_says_removal_needs_approval(world: &mut E2eWorld) {
    let text = preview_text(world);
    assert!(
        text.contains("Nothing was removed. Removal needs your approval."),
        "the preview must say removal needs approval:\n{text}"
    );
    // The preview has no command line to offer, so it must not point at one.
    for phrase in ["run it again", "--dry-run.", "Review uninstall"] {
        assert!(
            !text.contains(phrase),
            "the assistant's preview must not offer {phrase:?}:\n{text}"
        );
    }
}

#[when("the user uninstalls the config with --force")]
async fn uninstall_with_force(world: &mut E2eWorld) {
    let mut args = config_only_args(false);
    args.push("--force");
    run_config_only(world, &args);
}

#[when("the user uninstalls the config with a near miss of --force")]
async fn uninstall_with_near_miss_of_force(world: &mut E2eWorld) {
    run_uninstall(world, &["--keep-data", "--keep-cache", "--forc"]);
}

#[then("the uninstall is refused and told to use --yes instead")]
async fn refused_and_told_to_use_yes(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(
        world.cli_rc,
        Some(1),
        "a refused --force exits 1\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("`--force` is not an option of `rocm uninstall`")
            && stderr.contains("use `--yes` to skip the confirmation"),
        "expected the refusal to name --yes:\n{stderr}"
    );
    assert!(
        !stderr.contains("force-dev-binaries"),
        "the refusal must not name the destructive flag:\n{stderr}"
    );
}

/// The refusals in `uninstall-16` and `uninstall-17` both come from the
/// config-only uninstall (`--force` added for the second), and end with the
/// command the user meant: that uninstall with `--yes`, and without `--force`.
#[then("the refusal ends by suggesting the same uninstall, confirmed")]
async fn refusal_suggests_confirmed_uninstall(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    let mut expected = vec!["rocm"];
    expected.extend(config_only_args(false));
    expected.push("--yes");
    assert_eq!(
        rocm_core::recovery_hint::try_command(stderr),
        Some(expected.join(" ").as_str()),
        "the refusal must end with `Try: {}`:\n{stderr}",
        expected.join(" ")
    );
}

#[when("the user runs the command the refusal suggests")]
async fn run_suggested_command(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let advised = rocm_core::recovery_hint::try_command(&stderr)
        .unwrap_or_else(|| panic!("the refusal suggests no command:\n{stderr}"))
        .to_owned();
    // Run as the user would copy it, in the same shell: the folder settings are
    // the environment's, and the advice only repeats the command line.
    let argv: Vec<&str> = advised.split_whitespace().collect();
    assert_eq!(argv.first(), Some(&"rocm"), "{advised}");
    run_config_only(world, &argv[1..]);
}

#[then("the data folder still holds the user's files")]
async fn data_intact(world: &mut E2eWorld) {
    let file = data_dir(world).join(USER_FILE);
    assert!(
        file.is_file(),
        "uninstall removed {}, which it was told to keep:\n{}",
        file.display(),
        output(world)
    );
}

#[then("the error does not point at the flag that removes development binaries")]
async fn error_does_not_suggest_dev_binaries(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::USAGE),
        "an unknown flag is a usage error\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("unexpected argument"),
        "expected the unknown-argument error on stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("force-dev-binaries"),
        "the error must not name the destructive flag:\n{stderr}"
    );
}

#[when("the user asks for the uninstall help")]
async fn ask_for_uninstall_help(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_env(world, &[cmd::UNINSTALL, "--help"], &[]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the help shows a dry run before the real run")]
async fn help_shows_dry_run_first(world: &mut E2eWorld) {
    let stdout = output(world);
    let examples = stdout.split_once("EXAMPLES:").map_or_else(
        || panic!("the help has no examples:\n{stdout}"),
        |(_, rest)| rest,
    );
    let rows: Vec<&str> = examples
        .lines()
        .map(str::trim)
        .filter(|row| !row.is_empty())
        .collect();
    assert_eq!(
        rows.first().copied(),
        Some("rocm uninstall --dry-run"),
        "the first example must be the dry run:\n{examples}"
    );
    assert!(
        rows.contains(&"rocm uninstall"),
        "the examples must also show the real run:\n{examples}"
    );
}

/// The remote session records of the data folder the uninstall dry run uses
/// ([`isolated_data`]): the harness's own data folder sits outside the
/// scenario home and is not ROCm CLI's, so the uninstall refuses it.
fn uninstall_sessions_dir(world: &E2eWorld) -> PathBuf {
    isolated_data(world).join("remote-sessions")
}

#[given(
    "the data folder holds a session record that names a remote command this tool never writes"
)]
async fn data_holds_refused_session_record(world: &mut E2eWorld) {
    let id = crate::e2e::remote_steps::PLANTED_SESSION_ID;
    crate::e2e::remote_steps::plant_session_record_in(
        &uninstall_sessions_dir(world),
        id,
        id,
        "rocm; true #",
    );
}

#[then("the uninstall warns about the refused remote session record")]
async fn warns_about_refused_remote_record(world: &mut E2eWorld) {
    let said = format!(
        "{}\n{}",
        world.cli_output.clone().unwrap_or_default(),
        world.cli_stderr.clone().unwrap_or_default()
    );
    let record = uninstall_sessions_dir(world).join(format!(
        "{}.json",
        crate::e2e::remote_steps::PLANTED_SESSION_ID
    ));
    assert!(
        said.contains("1 remote session record(s) under")
            && said.contains(&record.display().to_string())
            && said.contains("`rocm remote stop` cannot reach these"),
        "the dry run must name the refused record and say `stop` cannot reach it:\n{said}"
    );
    assert!(
        record.exists(),
        "a dry run must not remove {}",
        record.display()
    );
}

/// Where Hugging Face downloads models when `HF_HOME` is not set.
fn default_hugging_face_hub(world: &E2eWorld) -> PathBuf {
    home(world).join(".cache").join("huggingface").join("hub")
}

#[given("a Hugging Face model cache in the user's home holds a downloaded model")]
async fn default_hub_holds_model(world: &mut E2eWorld) {
    let model = default_hugging_face_hub(world).join("models--example--model");
    std::fs::create_dir_all(&model).expect("failed to create the model cache");
    std::fs::write(model.join("weights.bin"), "weights").expect("failed to write a model file");
}

#[when("the user asks what ROCm CLI keeps on disk with no Hugging Face cache setting")]
async fn storage_without_hugging_face_setting(world: &mut E2eWorld) {
    run_isolated_without_cache_setting(world, &[cmd::STORAGE, cmd::storage::REPORT], true);
}

#[then(
    "the storage report names the Hugging Face model cache as the hub folder in the user's home"
)]
async fn storage_names_default_hub(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no exit code captured");
    let stdout = output(world);
    assert_eq!(rc, 0, "storage report must exit 0:\n{stdout}");
    let row = stdout
        .lines()
        .find(|line| line.trim_start().starts_with("- Hugging Face model cache:"))
        .unwrap_or_else(|| panic!("the report must name the model cache:\n{stdout}"));
    let expected = format!("({})", default_hugging_face_hub(world).display());
    assert!(
        row.ends_with(&expected),
        "the model cache must be the hub folder {expected}, got `{row}`:\n{stdout}"
    );
    // The planted model makes the folder present, so a size is printed rather
    // than `not present`: the path is the folder the model is in, not just a name.
    assert!(
        !row.contains("not present"),
        "the folder holding the planted model must be present:\n{stdout}"
    );
    // The note under the row says which folder is measured and what picks it, so
    // a reader of the size knows it is `hub` and not the whole Hugging Face home.
    let note = stdout
        .lines()
        .skip_while(|line| *line != row)
        .nth(1)
        .unwrap_or_else(|| panic!("the model cache row must have a note:\n{stdout}"));
    assert!(
        note.contains("hub folder") && note.contains("HF_HOME"),
        "the note must say the row is the hub folder and that HF_HOME picks it, got `{note}`:\n{stdout}"
    );
}
