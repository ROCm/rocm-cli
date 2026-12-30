// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `service_record_cleanup.feature` and `service_record_unqueryable.feature`;
//! the `e2e-test-hooks` build reads `ROCM_E2E_UNQUERYABLE_PIDS` to stage the latter.
//!
//! Black-box: each scenario plants a managed-service record as plain JSON in its
//! own isolated data dir — the same on-disk shape `rocm serve --managed` writes —
//! then runs the real binary and asserts on the files that survive. Asserting on
//! the filesystem rather than the command's summary line is deliberate: the bug
//! this feature exists to fix is a file being *left behind*, which a summary
//! claiming success cannot reveal. No GPU, no network — mock lane.

use e2e_cucumber::command_words as cmd;
use std::path::PathBuf;

use cucumber::{given, then, when};

use crate::E2eWorld;

/// Id of the record every scenario here plants.
pub(crate) const SERVICE_ID: &str = "vllm-e2e-cleanup";
/// Engine name, which also picks the engine state directory the record's third
/// file lives in (`<data>/engines/vllm/state/`).
const ENGINE: &str = "vllm";
/// A record whose manifest a user already deleted by hand, leaving its engine
/// state file stranded — the state this feature has to be able to clean up.
const ORPHAN_ID: &str = "vllm-e2e-hand-deleted";
/// A service whose `rocm serve` has written its owner-only endpoint key but not yet
/// its record — the launch-in-progress shape the leftover sweep must not
/// mistake for something to delete.
const STARTING_ID: &str = "vllm-e2e-still-starting";
/// The value in that service's key file, asserted back so a truncating write is
/// caught as well as a deletion.
const STARTING_KEY: &str = "live-endpoint-key";
/// How long the staged launch keeps the lock once the prune is under way.
///
/// The clock starts in the *When* step, immediately before the `rocm` process is
/// spawned — not in the Given. An earlier revision started it in the Given and
/// slept a fixed two seconds, which made the whole hold a budget that the step
/// transition had to fit inside. It did on a developer box and did not on a
/// loaded CI runner: the lock was released before `rocm` was spawned, the prune
/// sailed through in 4ms, and the assertion below reported "it did not block on
/// the lock" for a build where it would have. Tying the hold to the spawn
/// removes the runner's scheduling from the measurement entirely.
const LAUNCH_PUBLISH_DELAY: std::time::Duration = std::time::Duration::from_secs(2);
/// Slack allowed on the prune's elapsed time before it is called shorter than
/// the hold.
///
/// The releasing thread is started just before the spawn rather than exactly at
/// it, so the prune's own timer can begin a hair after the hold's. That gap is
/// microseconds, and it is orders of magnitude smaller than the difference the
/// bound in [`prune_did_not_return_before_the_hold`] is there to notice: a prune
/// that never takes the lock returns in well under a second.
const LAUNCH_WAIT_SLACK: std::time::Duration = std::time::Duration::from_millis(100);

fn data_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("data")
}

pub(crate) fn services_dir(world: &E2eWorld) -> PathBuf {
    data_dir(world).join("services")
}

fn engine_state_dir(world: &E2eWorld) -> PathBuf {
    data_dir(world).join("engines").join(ENGINE).join("state")
}

/// The four files one record owns, in the order the CLI reports them.
fn record_files(world: &E2eWorld) -> Vec<PathBuf> {
    vec![
        services_dir(world).join(format!("{SERVICE_ID}.json")),
        services_dir(world).join(format!("{SERVICE_ID}.log")),
        engine_state_dir(world).join(format!("{SERVICE_ID}.json")),
        services_dir(world).join(format!("{SERVICE_ID}.endpoint-key")),
    ]
}

/// Write a record plus all four of its files.
///
/// `status` alone decides whether the CLI's liveness overlay reads the record as
/// running, because `supervisor_pid` is 0 — the documented placeholder for "no
/// process recorded yet", which is the real state of a record between `rocm
/// serve` writing it and the engine reporting a PID. With no PID to check, the
/// overlay leaves `starting` alone and leaves `failed` alone, so both premises
/// are deterministic on every platform.
///
/// Recording a *real* live PID here would be actively harmful: the World's
/// teardown runs `rocm services stop <id> --yes` for every record left in the
/// isolated tree, and that terminates the recorded PID — so a record naming this
/// test process makes the harness kill itself at end of scenario.
///
/// The engine state file must agree with `status`: the CLI adopts whatever that
/// file says before it decides anything else.
pub(crate) fn plant_record(world: &E2eWorld, status: &str) {
    let services = services_dir(world);
    let states = engine_state_dir(world);
    std::fs::create_dir_all(&services).expect("failed to create services dir");
    std::fs::create_dir_all(&states).expect("failed to create engine state dir");

    let manifest = services.join(format!("{SERVICE_ID}.json"));
    let log = services.join(format!("{SERVICE_ID}.log"));
    let engine_state = states.join(format!("{SERVICE_ID}.json"));
    let record = serde_json::json!({
        "service_id": SERVICE_ID,
        "engine": ENGINE,
        "model_ref": "qwen",
        "canonical_model_id": "Qwen/Qwen3.5",
        "host": "127.0.0.1",
        // Discard port: closed, so the CLI's readiness probe fails fast instead
        // of waiting out its timeout against something that might answer.
        "port": 9,
        "endpoint_url": "http://127.0.0.1:9/v1",
        "mode": "managed",
        "status": status,
        "supervisor_pid": 0,
        "engine_pid": null,
        "manifest_path": manifest,
        "log_path": log,
        "engine_state_path": engine_state,
        "created_at_unix_ms": 1_700_000_000_000_u64,
    });
    std::fs::write(
        &manifest,
        serde_json::to_vec_pretty(&record).expect("failed to serialize record"),
    )
    .expect("failed to write service record");
    std::fs::write(&log, "ERROR: engine exited during model load\n").expect("failed to write log");
    std::fs::write(
        &engine_state,
        serde_json::json!({ "status": status }).to_string(),
    )
    .expect("failed to write engine state");
    std::fs::write(
        services.join(format!("{SERVICE_ID}.endpoint-key")),
        "e2e-endpoint-key",
    )
    .expect("failed to write endpoint key");

    // Shared by every managed launch rather than owned by one service; a
    // per-service cleanup that deleted it would break the next `rocm serve`.
    std::fs::write(services.join("launch.lock"), "").expect("failed to write launch lock");
}

/// Does the default `services list` output carry a *live server row* for the
/// planted record?
///
/// Both premise guards below mean "the CLI considers this server to be
/// running", and the default view states that by listing the record among its
/// rows — each of which opens with `- <service id>` on a line of its own.
///
/// Searching the whole output for the id instead would answer a different
/// question. The default view also *mentions* records it is hiding: its "Past
/// attempts" footer names the newest non-live record in a pasteable
/// `Read the newest: rocm services logs <id>` line. A substring search reads
/// that mention as "listed", which inverts both guards — the negative one fires
/// on a record the list correctly hid, and the positive one would pass on a
/// record the list refused to show.
fn lists_live_server_row(listed: &str) -> bool {
    listed
        .lines()
        .any(|line| line.trim_end().strip_prefix("- ") == Some(SERVICE_ID))
}

/// Where a `rocm` save of `id`'s endpoint key that was killed between writing
/// the key and putting it in place leaves its copy: the shared atomic writer's
/// staged file, `{key file}.tmp-{pid}-{millis}-{attempt}`.
fn leftover_key_copy(world: &E2eWorld, id: &str) -> PathBuf {
    services_dir(world).join(format!("{id}.endpoint-key.tmp-4242-1700000000000-0"))
}

/// Plant that leftover copy, after checking the CLI's own reader takes the
/// name for a staged copy of `id`'s key — so a change to the writer's naming
/// fails here, as a premise, rather than as a mysterious survivor later.
fn plant_leftover_key_copy(world: &E2eWorld, id: &str) {
    let copy = leftover_key_copy(world, id);
    let name = copy
        .file_name()
        .and_then(|name| name.to_str())
        .expect("UTF-8 name");
    assert_eq!(
        rocm_core::atomic_write::staged_destination_name(name),
        Some(format!("{id}.endpoint-key").as_str()),
        "premise: {name} must read as a staged copy of {id}'s key"
    );
    std::fs::create_dir_all(services_dir(world)).expect("failed to create services dir");
    std::fs::write(&copy, "e2e-endpoint-key").expect("failed to write the leftover key copy");
}

// ── Given ──────────────────────────────────────────────────────────

#[given("a local server record that is no longer running")]
async fn record_not_running(world: &mut E2eWorld) {
    plant_record(world, "failed");
    // Guard the premise: the default (live-only) list must NOT show it, or the
    // scenario would be exercising the running branch without saying so.
    let listed = crate::run_rocm_ok(world, &[cmd::SERVICES, cmd::services::LIST]);
    assert!(
        !lists_live_server_row(&listed),
        "premise: the planted record must read as not running:\n{listed}"
    );
}

#[given("a local server record that is still running")]
async fn record_still_running(world: &mut E2eWorld) {
    plant_record(world, "starting");
    // Guard the premise the other way: the default list shows only live
    // servers, so the record appearing here is the CLI's own statement that it
    // considers this server to be running.
    let listed = crate::run_rocm_ok(world, &[cmd::SERVICES, cmd::services::LIST]);
    assert!(
        lists_live_server_row(&listed),
        "premise: the planted record must read as running:\n{listed}"
    );
}

/// A record still claiming `ready` whose server is long gone, and whose files
/// have not been touched since.
///
/// No `services list` premise guard here, unlike the steps above: listing is
/// exactly what refreshes and rewrites the record, and "never observed since it
/// died" is the premise. The status is `ready` so the CLI's first look at it
/// corrects the status and persists that correction mid-prune — the rewrite the
/// age gate must not mistake for the record being new.
#[given("a local server record whose server died long ago and was never listed since")]
async fn record_died_long_ago(world: &mut E2eWorld) {
    plant_record(world, "ready");
    for path in record_files(world) {
        backdate(&path, std::time::Duration::from_hours(24 * 30));
    }
}

/// Put something `remove_file` refuses to delete where the engine state file
/// belongs: a directory that is not empty.
///
/// The portable way to manufacture an unremovable path without root or
/// filesystem attributes — `unlink` on a directory fails on Linux (EISDIR) and
/// on Windows alike. The real-world shapes are a permission-locked path or a
/// file another process holds open; what the CLI sees is the same errno either
/// way.
#[given("that record's engine state file cannot be deleted")]
async fn engine_state_cannot_be_deleted(world: &mut E2eWorld) {
    let stuck = engine_state_dir(world).join(format!("{SERVICE_ID}.json"));
    std::fs::remove_file(&stuck).expect("failed to remove planted engine state");
    std::fs::create_dir(&stuck).expect("failed to create directory in its place");
    std::fs::write(stuck.join("held.json"), "{}").expect("failed to fill the directory");
    assert!(
        std::fs::remove_file(&stuck).is_err(),
        "premise: {} must be undeletable",
        stuck.display()
    );
}

#[given("an interrupted save left a second copy of that server's API key")]
async fn leftover_copy_of_the_record_key(world: &mut E2eWorld) {
    plant_leftover_key_copy(world, SERVICE_ID);
}

#[given("an interrupted save left a copy of the API key of the record deleted by hand")]
async fn leftover_copy_of_the_orphan_key(world: &mut E2eWorld) {
    plant_leftover_key_copy(world, ORPHAN_ID);
}

#[given("an engine state file whose local server record was deleted by hand")]
async fn orphaned_engine_state(world: &mut E2eWorld) {
    let states = engine_state_dir(world);
    std::fs::create_dir_all(&states).expect("failed to create engine state dir");
    std::fs::write(
        states.join(format!("{ORPHAN_ID}.json")),
        serde_json::json!({ "status": "failed" }).to_string(),
    )
    .expect("failed to write orphaned engine state");
}

/// A managed launch caught between its two writes, staged exactly as `rocm
/// serve` stages it: the owner-only endpoint key is on disk, the record is not, and
/// the managed-launch lock is held across the whole of that interval.
///
/// The lock is taken with the production [`rocm_core::FileLock`] on the real
/// `launch.lock` path, from a thread in *this* process, so the `rocm services
/// prune` the next step spawns contends with it across a process boundary —
/// which is the property the fix actually rests on and the one no in-process
/// test can show. The thread then does what `serve` does next, writing the
/// record, *before* it releases, so a prune that waits for the lock can only
/// ever see the published state.
///
/// The sleep is what keeps the scenario from passing vacuously, not what makes
/// it pass: it has to outlast `rocm`'s own startup so the prune is genuinely
/// queued on the lock rather than arriving after the record is already there.
/// That is a fixed duration against a variable startup, and the way it fails is
/// one-sided in the unhelpful direction — a slow or loaded runner does not flake
/// the scenario, it lets the prune arrive after the record is published, where
/// the key survives for a reason that has nothing to do with the lock. Nothing
/// in the scenario detects that case, and `prune_did_not_return_before_the_hold`
/// is not a cure for it: the prune's elapsed time brackets the whole child
/// process, so a startup longer than the hold satisfies that bound without the
/// prune ever having queued on the lock. What the scenario rests on is
/// [`starting_key_present`], and that is evidence about the lock only while
/// startup is shorter than the hold. Overshooting the sleep is therefore the
/// safe direction: it widens the startup margin the hold covers.
#[given("a managed launch holding the launch lock between its key write and its record write")]
async fn launch_between_its_two_writes(world: &mut E2eWorld) {
    let services = services_dir(world);
    std::fs::create_dir_all(&services).expect("failed to create services dir");
    let key = services.join(format!("{STARTING_ID}.endpoint-key"));
    let manifest = services.join(format!("{STARTING_ID}.json"));
    // Write 1 of 2.
    std::fs::write(&key, STARTING_KEY).expect("failed to write endpoint key");
    assert!(
        !manifest.exists(),
        "premise: the record must not be written yet"
    );

    // `supervisor_pid` 0 for the same reason `plant_record` uses it: a record
    // naming a real live PID makes the World's teardown `services stop` kill
    // this test process. With no PID to check, `starting` is left alone, which
    // is also the true state of a record `serve` has only just written.
    let record = serde_json::json!({
        "service_id": STARTING_ID,
        "engine": ENGINE,
        "model_ref": "qwen",
        "canonical_model_id": "Qwen/Qwen3.5",
        "host": "127.0.0.1",
        "port": 9,
        "endpoint_url": "http://127.0.0.1:9/v1",
        "mode": "managed",
        "status": "starting",
        "supervisor_pid": 0,
        "engine_pid": null,
        "manifest_path": manifest,
        "log_path": services.join(format!("{STARTING_ID}.log")),
        // Deliberately never created: `spawn_managed_engine_child` writes the
        // record before it makes the engine state directory, so this is the
        // shape a just-published record really has.
        "engine_state_path": engine_state_dir(world).join(format!("{STARTING_ID}.json")),
        "created_at_unix_ms": 1_700_000_000_000_u64,
    });
    let lock_path = services.join("launch.lock");
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let staged = std::thread::spawn(move || {
        let lock =
            rocm_core::FileLock::acquire(&lock_path).expect("failed to take the launch lock");
        held_tx.send(()).expect("signal that the lock is held");
        // Hold until the prune is actually running. Sleeping a fixed span here
        // instead would put the harness's step transition inside the hold, and
        // a transition slower than the span releases the lock before `rocm` is
        // ever spawned. The generous timeout is a stuck-test guard, not the
        // hold: the When step signals within milliseconds of the spawn, and a
        // scenario that never reaches it drops the sender, which disconnects this
        // receive at once rather than leaving it to time out.
        let _ = release_rx.recv_timeout(std::time::Duration::from_mins(2));
        // Write 2 of 2, still under the lock.
        std::fs::write(
            &manifest,
            serde_json::to_vec_pretty(&record).expect("failed to serialize record"),
        )
        .expect("failed to publish the launch's record");
        drop(lock);
    });
    // Do not return until the lock is genuinely held, so the prune that follows
    // cannot win the race by scheduling luck.
    held_rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("the launch lock was taken");
    world.launch_release = Some(release_tx);
    world.launch_stage = Some(staged);
}

// ── When ───────────────────────────────────────────────────────────

#[when("the user removes that local server record")]
async fn remove_record(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::SERVICES, cmd::services::REMOVE, SERVICE_ID, "--yes"],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user tries to remove that local server record")]
async fn try_remove_record(world: &mut E2eWorld) {
    remove_record(world).await;
}

#[when("the user previews a prune of every record that is not running")]
async fn preview_prune(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::SERVICES,
            cmd::services::PRUNE,
            "--older-than-hours",
            "0",
            "--dry-run",
        ],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user prunes every record that is not running")]
async fn run_prune(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::SERVICES,
            cmd::services::PRUNE,
            "--older-than-hours",
            "0",
            "--yes",
        ],
    );
    record(world, stdout, stderr, rc);
}

/// No age argument at all — the invocation a user reaches for first, and the one
/// whose behaviour the README and the command's own summary describe.
#[when("the user prunes with the default age rule")]
async fn run_prune_default_age(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::SERVICES, cmd::services::PRUNE, "--yes"]);
    record(world, stdout, stderr, rc);
}

/// `--any-age`, spelled the way the summary tells the user to spell it, not the
/// `--older-than-hours 0` equivalent: the point is that the advertised flag
/// reaches the same code path.
///
/// Timed for `service-cleanup-07`, where a prune that came back before the
/// staged launch let go of the managed-launch lock cannot have waited for that
/// lock. The converse does not hold — see
/// [`prune_did_not_return_before_the_hold`].
#[when("the user prunes every record whatever its age")]
async fn run_prune_any_age(world: &mut E2eWorld) {
    // If a launch is staged, start its hold now rather than when it was staged,
    // so the span the prune has to block for begins at the spawn and cannot be
    // eaten by however long the harness took to get from that step to this one.
    // The sender lives on this scenario's own World, so a concurrently running
    // scenario sharing this step's text cannot consume it (see
    // `E2eWorld::launch_release`).
    if let Some(release) = world.launch_release.take() {
        std::thread::spawn(move || {
            std::thread::sleep(LAUNCH_PUBLISH_DELAY);
            let _ = release.send(());
        });
    }
    let started = std::time::Instant::now();
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[cmd::SERVICES, cmd::services::PRUNE, "--any-age", "--yes"],
    );
    world.cli_elapsed = Some(started.elapsed());
    record(world, stdout, stderr, rc);
}

// ── Then ───────────────────────────────────────────────────────────

#[then("the CLI names the log file before deleting it")]
async fn names_the_log(world: &mut E2eWorld) {
    assert_succeeded(world);
    let log = services_dir(world).join(format!("{SERVICE_ID}.log"));
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains(&log.display().to_string()),
        "the removal must print the log path while it still exists, got:\n{combined}"
    );
}

#[then("every file belonging to that record is gone")]
async fn record_files_gone(world: &mut E2eWorld) {
    for path in record_files(world) {
        assert!(
            !path.exists(),
            "{} should have been deleted, but it is still there:\n{}",
            path.display(),
            world.stdout_and_stderr()
        );
    }
}

#[then("every file belonging to that record is still there")]
async fn record_files_present(world: &mut E2eWorld) {
    for path in record_files(world) {
        assert!(
            path.exists(),
            "{} must not have been deleted:\n{}",
            path.display(),
            world.stdout_and_stderr()
        );
    }
}

#[then("the CLI says it kept the record for being recent and names --any-age")]
async fn kept_for_being_recent(world: &mut E2eWorld) {
    assert_succeeded(world);
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains("too recent, kept: 1"),
        "a silent keep is indistinguishable from finding nothing, got:\n{combined}"
    );
    assert!(
        combined.contains("rocm services prune --any-age --yes"),
        "the summary must name the flag that includes the kept record, got:\n{combined}"
    );
}

#[then("the CLI does not claim it kept anything for being recent")]
async fn kept_nothing_for_being_recent(world: &mut E2eWorld) {
    assert_succeeded(world);
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains("too recent, kept: 0"),
        "a record untouched for a month is not recent, got:\n{combined}"
    );
}

#[then("the shared launch lock is still there")]
async fn launch_lock_present(world: &mut E2eWorld) {
    let lock = services_dir(world).join("launch.lock");
    assert!(
        lock.exists(),
        "the shared launch lock must survive a per-service removal:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the record no longer appears in the full list")]
async fn record_not_listed(world: &mut E2eWorld) {
    let listed = crate::run_rocm_ok(world, &[cmd::SERVICES, cmd::services::LIST, "--all"]);
    assert!(
        !listed.contains(SERVICE_ID),
        "the removed record must be gone from `rocm services list --all`:\n{listed}"
    );
}

#[then("the CLI refuses and tells the user to stop the server first")]
async fn refuses_running(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    let combined = world.stdout_and_stderr();
    assert!(
        rc != 0,
        "removing a running local server must fail, but it exited 0:\n{combined}"
    );
    assert!(
        combined.contains("cannot be removed while it is running"),
        "the refusal must say why, got:\n{combined}"
    );
    assert_eq!(
        rocm_core::recovery_hint::try_command(world.cli_stderr.as_deref().unwrap_or("")),
        Some(format!("rocm services stop {SERVICE_ID} --yes").as_str()),
        "the refusal must end by naming the stop command, got:\n{combined}"
    );
}

#[then("the preview lists the record and the leftover file")]
async fn preview_lists_both(world: &mut E2eWorld) {
    assert_succeeded(world);
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains(SERVICE_ID),
        "the preview must name the record it would remove:\n{combined}"
    );
    assert!(
        combined.contains(ORPHAN_ID),
        "the preview must name the leftover engine state file:\n{combined}"
    );
    assert!(
        combined.contains("Nothing was removed. Re-run without --dry-run to remove."),
        "the preview must say it removed nothing:\n{combined}"
    );
}

/// A sanity bound on how long the prune ran — not evidence that it blocked.
///
/// [`crate::run_rocm`] spawns a prebuilt binary and the timer brackets the whole
/// `Command::output()`, so process startup is inside the measurement. A prune
/// that ran longer than [`LAUNCH_PUBLISH_DELAY`] may have been queued on the
/// lock for the hold, or may merely have been slow to start on a loaded runner
/// and then found a lock that was already free; this assertion cannot separate
/// those. What it does catch is the other end: a prune that comes back before
/// the lock was ever released cannot have waited for it. That is what removing
/// the `FileLock::acquire` from `prune_managed_service_records` produces on any
/// runner whose `rocm` startup is shorter than the hold. The scenario's
/// discriminating assertion is [`starting_key_present`]; see the note there for
/// the limit it carries.
#[then("the prune did not return before the staged hold elapsed")]
async fn prune_did_not_return_before_the_hold(world: &mut E2eWorld) {
    let elapsed = world
        .cli_elapsed
        .expect("the prune step must record how long it took");
    assert!(
        elapsed + LAUNCH_WAIT_SLACK >= LAUNCH_PUBLISH_DELAY,
        "prune returned after {elapsed:?}, less than the {LAUNCH_PUBLISH_DELAY:?} the staged \
         launch held the launch lock — it came back while the lock was still held, so it cannot \
         have waited for it, and whatever else this scenario asserts was not decided by the \
         fix:\n{}",
        world.stdout_and_stderr()
    );
}

/// The scenario's discriminating assertion: the owner-only key of a launch that has
/// not published its record yet must survive the sweep.
///
/// It discriminates only while `rocm`'s startup is shorter than the staged hold.
/// Inside that window the prune reads the directory while the key is the only
/// file that service owns, which is exactly what the leftover sweep deletes, so
/// a prune that did not take the lock deletes it. Outside it — a runner slow
/// enough that the record was published before the prune looked — the key is not
/// a leftover any more and survives whatever the prune does. The scenario has no
/// way to tell which of the two it just observed.
#[then("the endpoint key file of the starting server is still there")]
async fn starting_key_present(world: &mut E2eWorld) {
    assert_succeeded(world);
    let services = services_dir(world);
    let key = services.join(format!("{STARTING_ID}.endpoint-key"));
    assert!(
        key.exists(),
        "prune swept the key of a launch that was holding the launch lock, so it \
         read the services directory before the record was published:\n{}",
        world.stdout_and_stderr()
    );
    assert_eq!(
        std::fs::read_to_string(&key).expect("failed to read the endpoint key back"),
        STARTING_KEY,
        "the key the starting server is about to need must survive intact"
    );
    // The launch's own second write. It lands roughly LAUNCH_PUBLISH_DELAY after
    // the When step began whatever the prune does, so this says the staged thread
    // got that far — it is a premise check, not evidence about ordering.
    assert!(
        services.join(format!("{STARTING_ID}.json")).exists(),
        "premise: the staged launch must have published its record:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the second copy of that server's API key is gone")]
async fn record_key_copy_gone(world: &mut E2eWorld) {
    let copy = leftover_key_copy(world, SERVICE_ID);
    assert!(
        !copy.exists(),
        "{} holds the key and must be deleted with the record:\n{}",
        copy.display(),
        world.stdout_and_stderr()
    );
}

/// The four planted files plus the leftover copy: the summary's count is how
/// the user learns that more than the four usual files went.
#[then("the CLI counts that copy among the files it removed")]
async fn counts_the_key_copy(world: &mut E2eWorld) {
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains("files removed: 5"),
        "the removal must count the leftover key copy (4 record files + 1):\n{combined}"
    );
}

#[then("the preview lists the leftover copy of the API key")]
async fn preview_lists_the_key_copy(world: &mut E2eWorld) {
    let copy = leftover_key_copy(world, ORPHAN_ID);
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains(&copy.display().to_string()),
        "the preview must name the leftover key copy {}:\n{combined}",
        copy.display()
    );
    assert!(
        copy.exists(),
        "a preview must not delete the leftover key copy"
    );
}

#[then("the leftover copy of the API key is gone")]
async fn orphan_key_copy_gone(world: &mut E2eWorld) {
    let copy = leftover_key_copy(world, ORPHAN_ID);
    assert!(
        !copy.exists(),
        "the leftover key copy of a deleted record must be swept:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the leftover engine state file is gone")]
async fn orphan_gone(world: &mut E2eWorld) {
    let orphan = engine_state_dir(world).join(format!("{ORPHAN_ID}.json"));
    assert!(
        !orphan.exists(),
        "the leftover engine state file must be swept:\n{}",
        world.stdout_and_stderr()
    );
}

#[then("the CLI names the file it could not remove and exits non-zero")]
async fn names_the_unremovable_file(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    let combined = world.stdout_and_stderr();
    assert!(
        rc != 0,
        "a prune that could not delete a file must fail the command, got rc=0:\n{combined}"
    );
    let stuck = engine_state_dir(world).join(format!("{SERVICE_ID}.json"));
    assert!(
        combined.contains("file(s) could not be removed"),
        "the failure must be reported, not swallowed:\n{combined}"
    );
    assert!(
        combined.contains(&stuck.display().to_string()),
        "the report must name the path that survived:\n{combined}"
    );
    assert!(
        combined.contains("Re-running is safe: everything already removed stays removed."),
        "a half-done destructive run must say whether repeating it is safe:\n{combined}"
    );
    // The plan is printed before anything is deleted; a failure after that must
    // not cost the user the account of what the run was going to do.
    assert!(
        combined.contains("local server record(s) would be removed"),
        "the plan must still be on screen:\n{combined}"
    );
}

/// Everything except the one stuck path: a single unremovable file must not
/// strand the other three, which is the whole reason the removal collects
/// failures instead of returning at the first one.
#[then("the record's other files are gone")]
async fn other_record_files_gone(world: &mut E2eWorld) {
    let stuck = engine_state_dir(world).join(format!("{SERVICE_ID}.json"));
    for path in record_files(world) {
        if path == stuck {
            continue;
        }
        assert!(
            !path.exists(),
            "{} should have been deleted despite the failure elsewhere:\n{}",
            path.display(),
            world.stdout_and_stderr()
        );
    }
}

/// The audit line is written before the non-zero exit is raised. A refactor that
/// bailed on the first failure instead would delete files and leave no record of
/// having done so.
#[then("the prune is still recorded in the audit log")]
async fn prune_is_audited(world: &mut E2eWorld) {
    let log = data_dir(world).join("logs").join("cli-lifecycle.log");
    let text = std::fs::read_to_string(&log).unwrap_or_else(|error| {
        panic!(
            "failed to read {}: {error}\n{}",
            log.display(),
            world.stdout_and_stderr()
        )
    });
    assert!(
        text.contains("action=prune_records"),
        "a run that deleted files must be audited even when it exits non-zero, got:\n{text}"
    );
}

// ── Helpers ────────────────────────────────────────────────────────

fn record(world: &mut E2eWorld, stdout: String, stderr: String, rc: i32) {
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Stamp `path`'s modification time `ago` into the past, so a scenario can put a
/// fixture on either side of an age gate without sleeping.
fn backdate(path: &std::path::Path, ago: std::time::Duration) {
    std::fs::File::options()
        .write(true)
        .open(path)
        .unwrap_or_else(|error| panic!("failed to open {} : {error}", path.display()))
        .set_modified(std::time::SystemTime::now() - ago)
        .unwrap_or_else(|error| panic!("failed to backdate {} : {error}", path.display()));
}

fn assert_succeeded(world: &E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    assert_eq!(
        rc,
        0,
        "expected success, got rc={rc}:\n{}",
        world.stdout_and_stderr()
    );
}

// ── A record held by a process `rocm` cannot query ─────────────────

/// A PID no host is using, which the `e2e-test-hooks` build is told to read as
/// "cannot be queried" (`ROCM_E2E_UNQUERYABLE_PIDS`).
const UNQUERYABLE_PID: u32 = 2_000_000_001;

/// Rewrite fields of the planted manifest.
fn set_manifest_fields(world: &E2eWorld, fields: &[(&str, serde_json::Value)]) {
    let manifest = services_dir(world).join(format!("{SERVICE_ID}.json"));
    let mut record: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&manifest).expect("failed to read the planted manifest"),
    )
    .expect("failed to parse the planted manifest");
    for (key, value) in fields {
        record[*key] = value.clone();
    }
    std::fs::write(
        &manifest,
        serde_json::to_vec_pretty(&record).expect("failed to serialize record"),
    )
    .expect("failed to rewrite the planted manifest");
}

/// Make the next `rocm` invocation read [`UNQUERYABLE_PID`] as unqueryable.
fn script_unqueryable(world: &mut E2eWorld) {
    world.command_env.push((
        "ROCM_E2E_UNQUERYABLE_PIDS",
        UNQUERYABLE_PID.to_string().into(),
    ));
}

#[given("a local server record whose recorded process cannot be queried")]
async fn record_with_unqueryable_process(world: &mut E2eWorld) {
    plant_record(world, "ready");
    set_manifest_fields(
        world,
        &[("supervisor_pid", serde_json::json!(UNQUERYABLE_PID))],
    );
}

#[given("a local server record whose recorded process is running and whose stop was requested")]
async fn record_with_running_process(world: &mut E2eWorld) {
    plant_record(world, "ready");
    // A real process the scenario owns, so the teardown (which stops every
    // record left behind) ends it rather than the harness.
    let child = std::process::Command::new("sleep")
        .arg("300")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("failed to start the recorded process");
    set_manifest_fields(
        world,
        &[
            ("supervisor_pid", serde_json::json!(child.id())),
            ("stop_requested_unix_ms", serde_json::json!(1)),
        ],
    );
    world.recorded_process = Some(child);
}

#[when("the user stops that local server while its process cannot be queried")]
async fn stop_unqueryable(world: &mut E2eWorld) {
    script_unqueryable(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::SERVICES, cmd::services::STOP, SERVICE_ID, "--yes"],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user removes that local server record while its process cannot be queried")]
async fn remove_unqueryable(world: &mut E2eWorld) {
    script_unqueryable(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::SERVICES, cmd::services::REMOVE, SERVICE_ID, "--yes"],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user force-removes that local server record while its process cannot be queried")]
async fn force_remove_unqueryable(world: &mut E2eWorld) {
    script_unqueryable(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::SERVICES,
            cmd::services::REMOVE,
            SERVICE_ID,
            "--force",
            "--yes",
        ],
    );
    record(world, stdout, stderr, rc);
}

#[when("the user prunes every record whatever its age while its process cannot be queried")]
async fn prune_unqueryable(world: &mut E2eWorld) {
    script_unqueryable(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::SERVICES, cmd::services::PRUNE, "--any-age", "--yes"],
    );
    record(world, stdout, stderr, rc);
}

#[then("the CLI leaves the record alone and names the forced removal")]
async fn prune_leaves_and_names_force(world: &mut E2eWorld) {
    assert_succeeded(world);
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains(&format!(
            "{SERVICE_ID} is "
        )) && combined.contains(&format!(
            "process {UNQUERYABLE_PID} it recorded could not be queried - remove it with `rocm services remove {SERVICE_ID} --force --yes`"
        )),
        "{combined}"
    );
}

#[when("the user force-removes that local server record")]
async fn force_remove(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::SERVICES,
            cmd::services::REMOVE,
            SERVICE_ID,
            "--force",
            "--yes",
        ],
    );
    record(world, stdout, stderr, rc);
}

#[then("the CLI reports the stop as not confirmed because the process could not be queried")]
async fn stop_not_confirmed_unverified(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    let combined = world.stdout_and_stderr();
    assert_ne!(rc, 0, "an unverified stop must exit non-zero:\n{combined}");
    assert!(
        combined.contains("Local server stop not confirmed"),
        "{combined}"
    );
    assert!(
        combined.contains(&format!("not signaled: process {UNQUERYABLE_PID}")),
        "{combined}"
    );
    // The check the stop names is the host's own command, and names the PID.
    assert!(
        combined.contains(&format!("ps -p {UNQUERYABLE_PID} -o pid,args"))
            || combined.contains(&format!("tasklist /FI \"PID eq {UNQUERYABLE_PID}\"")),
        "{combined}"
    );
    // What the stop says it kept is what is on disk: the record names the
    // process and the stop request is recorded.
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(services_dir(world).join(format!("{SERVICE_ID}.json")))
            .expect("the record must still be there"),
    )
    .expect("the record must parse");
    assert_eq!(manifest["supervisor_pid"], UNQUERYABLE_PID, "{manifest}");
    assert!(manifest["stop_requested_unix_ms"].is_u64(), "{manifest}");
}

#[then("the CLI refuses the removal and names the forced removal")]
async fn refuses_and_names_force(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    let combined = world.stdout_and_stderr();
    assert_ne!(rc, 0, "{combined}");
    assert!(
        combined.contains(&format!(
            "process {UNQUERYABLE_PID} it recorded could not be queried"
        )),
        "{combined}"
    );
    // The command the refusal names is the one the next step runs.
    assert_eq!(
        rocm_core::recovery_hint::try_command(world.cli_stderr.as_deref().unwrap_or("")),
        Some(format!("rocm services remove {SERVICE_ID} --force --yes").as_str()),
        "{combined}"
    );
}

#[then("the CLI removes the record and says its process could not be queried")]
async fn force_removed(world: &mut E2eWorld) {
    assert_succeeded(world);
    let combined = world.stdout_and_stderr();
    assert!(
        combined.contains(&format!(
            "--force: process {UNQUERYABLE_PID} could not be queried"
        )),
        "{combined}"
    );
    assert!(
        combined.contains("Local server record removed"),
        "{combined}"
    );
}

#[then("the CLI refuses the forced removal because the record does not qualify")]
async fn refuses_force(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command rc recorded");
    let combined = world.stdout_and_stderr();
    assert_ne!(rc, 0, "{combined}");
    assert!(
        combined.contains("--force removes a record only when"),
        "{combined}"
    );
    assert_eq!(
        rocm_core::recovery_hint::try_command(world.cli_stderr.as_deref().unwrap_or("")),
        Some(format!("rocm services stop {SERVICE_ID} --yes").as_str()),
        "{combined}"
    );
}
