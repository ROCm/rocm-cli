// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Spawning the detached managed engine child shared by the background and
//! attached serve paths: process and stdio plumbing, [`ManagedLaunchReport`] and
//! [`ManagedSpawn`], and the serialized spawn transaction itself.

use super::launch_recipe::RequestedRecipe;
use super::launch_transaction::{
    ManagedPortDecision, ManagedReuseRefusal, RecordUpdate, abandon_failed_managed_launch,
    launch_still_owns, no_usable_gpu_refusal, resolve_managed_port_in_transaction,
    update_managed_record_on_disk,
};
use super::readiness::managed_service_stop_was_requested;
use crate::endpoint_keys;
use crate::engine_ipc::builtin_engine_serve_http_args;
use crate::engine_runtime_select::managed_service_launcher_path;
#[cfg(windows)]
use crate::engine_runtime_select::{app_path_env_var_refs, app_path_env_var_values};
use crate::engines_cmd::env_root_for_service;
use crate::serve_port;
use crate::service_hints;
use crate::services_text::read_optional_tail_lines;
use crate::{device_policy_name, record_cli_audit_event};
use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, ManagedServiceRecord};
use rocm_engine_protocol::{DevicePolicy, EngineRecipeHint, ResolveModelResponse};
use std::fs;
#[cfg(not(windows))]
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
#[cfg(not(windows))]
use std::process::{Command as ProcessCommand, Stdio};
use std::thread;
use std::time::Duration;

#[cfg(not(windows))]
pub(crate) fn detach_background_command(command: &mut ProcessCommand) {
    rocm_core::detach_command_session(command);
}

#[cfg(not(windows))]
pub(crate) fn attach_background_stdio(
    command: &mut ProcessCommand,
    log_path: Option<&Path>,
) -> Result<()> {
    if let Some(log_path) = log_path {
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .with_context(|| format!("failed to open {}", log_path.display()))?;
        command
            .stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log));
    } else {
        command.stdout(Stdio::null()).stderr(Stdio::null());
    }
    Ok(())
}

/// What a child that is already gone before the readiness wait starts means.
#[derive(Debug, PartialEq, Eq)]
enum StartupDeath {
    /// A `rocm services stop` landed inside the startup window and killed the
    /// child we just spawned. The user is told it was stopped, not that it
    /// crashed.
    DeliberateStop,
    /// Nothing asked for this: the engine died on its own way up.
    Crash,
}

/// Which of the two a child that is gone before the readiness wait even starts
/// is. Reads the stop markers; **writes nothing**.
///
/// Deliberately no `failed` stamp here, which is the one place this PR does not
/// apply ROCMAI-541's "mark the state file `failed` on any error exit". An
/// engine that dies inside the settle window never became ready, so it is the
/// shape most likely to die again on the next start — and `rocmd`'s recovery
/// scan restarts a managed `failed` record that carries no stop marker, which a
/// crash does not. `failed` here would hand recovery an engine that fails every
/// start. #437 chose `stopped` for exactly this path and pins it in
/// `@id:serve-managed-engine-dies-at-startup`; the cleanup's
/// `mark_launch_abandoned` writes it.
///
/// The paths that *do* stamp `failed` are the ones where the engine had already
/// come up and then died — `finalize_managed_launch_readiness`, the attached
/// `ServerExited` arm, and the restart verdict — which is what serve-67 and
/// serve-68 exercise. Recovery respawning one of those is the intended
/// behaviour, not a loop.
fn settle_startup_death(paths: &AppPaths, service_id: &str) -> StartupDeath {
    if managed_service_stop_was_requested(paths, service_id) {
        StartupDeath::DeliberateStop
    } else {
        StartupDeath::Crash
    }
}

/// How long a freshly spawned managed engine is watched before it is treated as
/// started. Long enough to catch an engine that dies on the way up — arguments it
/// rejects, a runtime it cannot load — and short enough to be invisible next to
/// the readiness wait that follows. Both platforms use the same budget.
///
/// A window, not a guarantee: engines bind their port and load the model later
/// than this, so a death there passes the check and the launch is reported as
/// still starting.
pub(crate) const MANAGED_ENGINE_STARTUP_SETTLE: Duration = Duration::from_millis(200);

/// The error a launch fails with when its engine was seen dead inside
/// [`MANAGED_ENGINE_STARTUP_SETTLE`].
///
/// A type of its own so the launch's cleanup can tell a child *known* to be dead
/// from one whose state is unknown: a known-dead child is never signalled, since
/// its pid is free and may already name an unrelated process.
#[derive(Debug)]
struct EngineDiedAtStartup(String);

impl std::fmt::Display for EngineDiedAtStartup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EngineDiedAtStartup {}

/// Fail the launch when the startup check saw the engine exit, naming the
/// engine's own log and carrying a tail of it.
///
/// Both platforms report through here — Unix from `Child::try_wait`, Windows
/// from the exit code the watched detached spawn read through the process
/// handle `CreateProcessW` returned — so a death at startup reads the same on
/// each, exit status included. `None` means the engine was still running, or
/// (on Windows) that its state could not be read, which is treated as running.
///
/// `verdict` is consulted only once a death is seen, and decides what the two
/// state files are left saying (ROCMAI-541). A `rocm services stop` that landed
/// inside the startup window killed this child, so stamping `failed` over the
/// stop's own bookkeeping would report a deliberate stop as a crash; anything
/// else is a crash. The verdict writes nothing — see [`settle_startup_death`]
/// for why this one path leaves the status to the cleanup — it only decides
/// which message the user gets. It is a closure so this stays free of
/// `AppPaths` and keeps its unit test on every platform.
///
/// Both arms return [`EngineDiedAtStartup`]: the child is known dead either way,
/// and that is what stops cleanup signalling a pid that is already free.
fn fail_if_engine_died_at_startup(
    startup_exit: Option<ExitStatus>,
    log_path: &Path,
    service_id: &str,
    verdict: impl FnOnce() -> StartupDeath,
) -> Result<()> {
    let Some(status) = startup_exit else {
        return Ok(());
    };
    if verdict() == StartupDeath::DeliberateStop {
        return Err(EngineDiedAtStartup(format!(
            "managed engine for service `{service_id}` was stopped while it was starting"
        ))
        .into());
    }
    Err(EngineDiedAtStartup(managed_engine_startup_failure_detail(
        &format!(" with status {status}"),
        log_path,
    ))
    .into())
}

/// Put a watched spawn's engine on `record`, unless the watch saw it exit.
///
/// The order is the point: the startup check runs *before* the pid is recorded,
/// so an engine seen dead is never named by the record. Its pid is free, and a
/// creation time read only after it died would describe whatever process reuses
/// that pid, so nothing else would stop a later cleanup or stop from signalling
/// it. A live engine is recorded before anything else can fail, so cleanup knows
/// to terminate it.
///
/// Called on Windows, where the spawn reports the exit itself; kept free of any
/// platform API so its unit test runs on every lane, the Windows one included.
#[cfg_attr(not(windows), allow(dead_code))]
fn adopt_watched_engine_spawn(
    record: &mut ManagedServiceRecord,
    pid: u32,
    startup_exit: Option<ExitStatus>,
    service_id: &str,
    verdict: impl FnOnce() -> StartupDeath,
) -> Result<u32> {
    fail_if_engine_died_at_startup(startup_exit, &record.log_path, service_id, verdict)?;
    record.record_engine_identity(pid);
    Ok(pid)
}

/// Whether `error` is a launch failure for an engine seen dead at startup.
fn engine_died_at_startup(error: &anyhow::Error) -> bool {
    error.downcast_ref::<EngineDiedAtStartup>().is_some()
}

/// Read a watched detached spawn's early exit as an `ExitStatus`.
///
/// `GetExitCodeProcess` yields a bare `u32`, which is what
/// `ExitStatusExt::from_raw` takes on Windows.
#[cfg(windows)]
fn managed_startup_exit(spawn: &rocm_core::DetachedSpawn) -> Option<ExitStatus> {
    use std::os::windows::process::ExitStatusExt as _;

    spawn.early_exit_code.map(ExitStatus::from_raw)
}

/// Whether the E2E-only switch that makes the managed engine die during startup
/// is armed, so the black-box suite can assert what a user sees when it does.
///
/// Read in the parent, which spawns the engine, so nothing test-only reaches
/// the child's own code path. The child is the real `rocm` binary, really
/// spawned and really dead — only its arguments are swapped for ones the CLI
/// rejects, so the launch takes the path a broken engine takes.
///
/// Armed by [`rocm_core::MANAGED_ENGINE_STARTUP_FAILURE_TEST_ENV`], which the
/// E2E suite names too.
#[cfg(feature = "e2e-test-hooks")]
pub(crate) fn scripted_managed_engine_startup_failure() -> bool {
    std::env::var_os(rocm_core::MANAGED_ENGINE_STARTUP_FAILURE_TEST_ENV).is_some()
}

/// Release builds do not enable `e2e-test-hooks`, so the switch does not exist
/// there and no environment variable can arm it.
#[cfg(not(feature = "e2e-test-hooks"))]
pub(crate) const fn scripted_managed_engine_startup_failure() -> bool {
    false
}

/// Arguments that make the spawned `rocm` exit at once with a non-zero status.
/// Used only under [`scripted_managed_engine_startup_failure`].
///
/// An unrecognised *flag*, deliberately: clap rejects it with exit code 2 before
/// any work. An unrecognised subcommand would not do — the CLI falls back to
/// natural-language request parsing for those and exits 0.
#[cfg(feature = "e2e-test-hooks")]
fn managed_engine_startup_failure_args() -> Vec<String> {
    vec!["--e2e-managed-engine-startup-failure".to_owned()]
}

/// `status_clause` is a pre-formatted fragment inserted right after "exited
/// immediately", e.g. `" with status exit status: 1"`. The launch passes one on
/// both platforms: the exit status comes from `Child::try_wait` on Unix and from
/// the exit code the watched Windows spawn read through the process handle. It
/// may be empty for a caller that has no status to name.
pub(crate) fn managed_engine_startup_failure_detail(
    status_clause: &str,
    log_path: &Path,
) -> String {
    let mut recent_lines = read_optional_tail_lines(log_path, 80, "service log");
    if recent_lines.is_empty() {
        for _ in 0..5 {
            thread::sleep(Duration::from_millis(120));
            recent_lines = read_optional_tail_lines(log_path, 80, "service log");
            if !recent_lines.is_empty() {
                break;
            }
        }
    }
    if recent_lines.is_empty() {
        return format!(
            "managed engine exited immediately{status_clause}; inspect {}",
            log_path.display()
        );
    }
    format!(
        "managed engine exited immediately{status_clause}; inspect {}\n\nrecent startup log output:\n{}",
        log_path.display(),
        recent_lines.join("\n")
    )
}
#[cfg(not(windows))]
pub(crate) fn managed_service_process_command(program: &Path, args: &[String]) -> ProcessCommand {
    let mut command = ProcessCommand::new(program);
    command.args(args);
    command
}

/// Engine-neutral result of a managed launch. Returned rather than printed so the
/// caller can render it either as the rich deployment summary (interactive TTY) or
/// as the plain line-by-line form (piped output, chat assistant), from one code path.
pub(crate) struct ManagedLaunchReport {
    pub(crate) service_id: String,
    /// `http://host:port/v1`.
    pub(crate) endpoint_url: String,
    /// `"ready"` (inference confirmed), `"running"` (model listed but not serving
    /// yet), `"starting"` (endpoint not answering), or the existing service's
    /// status when nothing was spawned.
    pub(crate) status: String,
    /// True when an equivalent service was already live and nothing was spawned.
    pub(crate) already_running: bool,
    pub(crate) child_pid: Option<u32>,
    pub(crate) log_path: Option<PathBuf>,
    pub(crate) manifest_path: Option<PathBuf>,
    /// The memory reservation `rocm serve` chose itself, because the GPU shares
    /// system memory and nothing else chose one, for the server this report is
    /// about: the one just launched, or the running one that was reused because it
    /// was started with it. `None` for a server whose reservation was left to the
    /// user, the recipe or vLLM. Read from the transaction's own decision, so the
    /// note printed about it cannot disagree with what the server was given.
    pub(crate) shared_memory_default: Option<f64>,
}

/// Either an already-live service (nothing spawned) or a freshly spawned engine
/// child that is `running` but not yet HTTP-ready.
///
/// Split out of [`start_managed_service`](super::start_managed_service) so the
/// attached (`--verbose` / `--foreground`) serve path can spawn the very same
/// detached child and stream its log live from the first line — including
/// startup — instead of blocking on the readiness wait before any output appears.
pub(super) enum ManagedSpawn {
    AlreadyRunning(ManagedLaunchReport),
    // `ManagedServiceRecord` is large; box it so the two variants stay a similar
    // size (clippy::large_enum_variant).
    Spawned {
        record: Box<ManagedServiceRecord>,
        child_pid: u32,
        /// Carries the spawned `Child` (Unix) or bare pid (Windows) onward so
        /// callers can confirm the child's *real* exit later — via
        /// `try_wait()` on Unix, not just a `kill(pid, 0)` probe that also
        /// succeeds for a zombie this process has not reaped yet (ROCMAI-541;
        /// see `rocm_core::ManagedChildLiveness`'s doc comment).
        liveness: rocm_core::ManagedChildLiveness,
        /// See [`ManagedLaunchReport::shared_memory_default`].
        shared_memory_default: Option<f64>,
    },
}

/// Spawn the detached engine child shared by the managed (background) and
/// attached (`--verbose`/`--foreground`) serve paths. Returns before the HTTP
/// readiness wait; callers decide whether to block on readiness
/// ([`start_managed_service`](super::start_managed_service)) or start tailing the
/// log immediately ([`run_attached_service`](super::run_attached_service)).
///
/// The whole body is one serialized transaction under the shared allocation
/// lock: duplicate detection, live-reservation refresh, candidate leasing,
/// manifest/log creation, argv preparation, the bounded immediate-exit check,
/// and record publication. Readiness deliberately runs after the lock is
/// released.
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_managed_engine_child<'a>(
    paths: &AppPaths,
    engine: &str,
    service_id: &str,
    requested_model: &str,
    resolve: &ResolveModelResponse,
    host: &str,
    port_request: serve_port::PortRequest,
    device_policy: &DevicePolicy,
    gpu_indices: &[u32],
    runtime_id: Option<&str>,
    env_id: Option<&str>,
    engine_recipe: impl Into<RequestedRecipe<'a>>,
    require_api_key: bool,
    gpu_refusal_waived_for_reuse: bool,
) -> Result<ManagedSpawn> {
    paths.ensure()?;
    fs::create_dir_all(paths.services_dir())?;

    // No lock is acquired here: every production caller
    // ([`start_managed_service`], [`run_attached_service`]) already holds
    // [`rocm_core::AppPaths::managed_launch_lock_path`] for the whole of this
    // call, so no two transactions can choose the same port or publish
    // competing records for one engine+model. A second acquisition in this
    // frame would self-deadlock, since the lock is exclusive per open file
    // description, not per process.
    //
    // Idempotency guard: if a managed service for this engine+model is already
    // alive, surface it and spawn nothing. A second `serve --managed` (e.g. the
    // chat assistant re-issuing the same request) is treated as satisfied, not
    // an error. Keyed on engine+canonical model — the freshly generated
    // `service_id` is timestamp-unique and would never match an existing one.
    // Stale/dead services fall through and relaunch normally.
    //
    // The recipe is settled here, in the same locked section as that guard, because
    // which recipe applies depends on the same fact the guard reads: whether a
    // matching service is live. See `launch_recipe` for what the request carries.
    let recipes = engine_recipe.into().encode(engine)?;
    let lease = match resolve_managed_port_in_transaction(
        paths,
        engine,
        &resolve.canonical_model_id,
        host,
        port_request,
        &mut serve_port::loopback_bind_probe,
    )? {
        ManagedPortDecision::AlreadyLive(existing) => {
            let existing = *existing;
            // Asked through the shared predicate rather than re-tested here, so this
            // refusal and `serve()`'s reuse pre-gate cannot disagree about whether a
            // service is reusable. When they disagreed, the pre-gate let a
            // non-reusable service bypass the no-GPU refusal and the user was sent
            // here to be told to stop a working server for nothing.
            //
            // The same device policy the serve path passes. This side used to pass
            // `None` to keep the spawn's acceptance untouched, but that opted the
            // spawn out of a term it has the input for, left its own
            // `DevicePolicyTooWeak` bail unreachable, and made the serve path's
            // argument droppable. Nothing observable widens: `parse_device_policy`
            // is the only producer of a `DevicePolicy` on every path that reaches
            // here and it rejects `cpu_only`, so no record this CLI writes can
            // carry the policy this term refuses.
            let reused = match recipes.for_reuse(&existing, require_api_key, device_policy) {
                Err(ManagedReuseRefusal::RecipeMismatch) => bail!(
                    "managed service `{}` is already running for engine `{engine}` and model `{}` with different serve options (recipe hint, tool-call parser, or generation defaults); stop it and run `rocm serve` again to apply the requested options",
                    existing.service_id,
                    resolve.canonical_model_id
                ),
                Err(ManagedReuseRefusal::MissingApiKey) => bail!(
                    "managed service `{}` is already running for engine `{engine}` and model `{}` \
                     without authentication, and a running server cannot be given a key it did not \
                     start with; stop it with `{}` and run the command again to \
                     serve it with `--require-api-key`",
                    existing.service_id,
                    resolve.canonical_model_id,
                    service_hints::service_stop_hint(&existing.service_id)
                ),
                // Reachable only from a record whose `device_policy` says
                // `cpu_only`, which no `rocm serve` can write today
                // (`parse_device_policy` refuses that policy outright) — so this is
                // a guard against a record written by some future path, not a
                // refusal users see now. The advice still names a command that
                // clears the condition: stopping the service removes the only thing
                // this term can object to, and the rerun then launches normally
                // (AGENTS.md section 3).
                Err(ManagedReuseRefusal::DevicePolicyTooWeak) => bail!(
                    "managed service `{}` is already running under a device policy that cannot \
                     satisfy this request; stop it with `{}` and run the command again",
                    existing.service_id,
                    service_hints::service_stop_hint(&existing.service_id)
                ),
                Ok(recipe) => recipe,
            };
            // An explicit port is a demand, not a hint: reporting success on a
            // different port than the one asked for would silently drop it.
            if let Some(port) = port_request.explicit()
                && port != existing.port
            {
                bail!(
                    "managed service `{}` is already serving engine `{engine}` and model `{}` on port {}, so port {port} would not be used; stop it with `{}` and run the command again to serve on that port",
                    existing.service_id,
                    resolve.canonical_model_id,
                    existing.port,
                    service_hints::service_stop_hint(&existing.service_id)
                );
            }
            record_cli_audit_event(
                paths,
                "service",
                "managed_service_launch_skipped",
                "info",
                format!(
                    "skipped duplicate managed launch engine={engine} model={} existing_service_id={} status={}",
                    resolve.canonical_model_id, existing.service_id, existing.status
                ),
                Some(&existing.service_id),
            );
            return Ok(ManagedSpawn::AlreadyRunning(ManagedLaunchReport {
                service_id: existing.service_id,
                endpoint_url: existing.endpoint_url,
                status: existing.status,
                already_running: true,
                child_pid: None,
                log_path: None,
                manifest_path: None,
                shared_memory_default: reused.shared_memory_default,
            }));
        }
        ManagedPortDecision::Lease(lease) => lease,
    };

    // Nothing live to reuse — and if the only reason this invocation got past
    // `serve()`'s no-usable-GPU pre-flight was a reusable service, that premise
    // has just been falsified. `serve()` decided it from a snapshot taken before
    // GPU selection and the launch lock; the check above is the authoritative
    // one, so a service that died in between (an OOM, say) would otherwise fall
    // through to a real spawn on a host with no usable GPU, and the user would
    // get whatever the engine says about having no device instead of the
    // actionable refusal the pre-flight exists to give. Raise it here, where the
    // premise is known to be false.
    if gpu_refusal_waived_for_reuse {
        bail!("{}", no_usable_gpu_refusal(device_policy));
    }

    let mut record = ManagedServiceRecord::new(
        paths,
        service_id,
        engine,
        requested_model,
        resolve.canonical_model_id.clone(),
        host,
        lease.port(),
        "managed",
        0,
        runtime_id.map(str::to_owned),
        env_id.map(str::to_owned),
        Some(device_policy_name(device_policy).to_owned()),
    );
    record.gpu_indices = gpu_indices.to_vec();
    record.served_model_id = resolve.served_model_id.clone();
    let launch_recipe = recipes.for_new_launch();
    record.engine_recipe_json.clone_from(&launch_recipe.json);
    // The flag the user actually passed, carried through rather than re-derived.
    //
    // Deriving it from key-file presence looked equivalent and was not:
    // `resolve_endpoint_auth` mints a key for *every* non-loopback bind whether or
    // not auth was demanded, so a plain `--host 0.0.0.0 --allow-public-bind`
    // recorded `true` here. The guard below tests this field before the bind
    // address, so that service was then refused with a message naming a flag it
    // never used and a relaunch command that drops `--allow-public-bind` — the
    // public-bind branch, which carries the right command, became unreachable.
    //
    // This field means "the user demanded auth on a bind that would not otherwise
    // require it". A public bind needs no such record; its address still says so.
    record.requires_api_key = require_api_key;
    // Publishing the record inside the lock is what reserves the leased port for
    // every other transaction. From here on, any failure must remove it again.
    record.write()?;

    match launch_managed_engine_child_locked(
        paths,
        &mut record,
        lease,
        engine,
        service_id,
        resolve,
        host,
        device_policy,
        gpu_indices,
        runtime_id,
        env_id,
        launch_recipe.hint.as_ref(),
        #[cfg(not(windows))]
        None,
    ) {
        Ok((child_pid, liveness)) => Ok(ManagedSpawn::Spawned {
            record: Box::new(record),
            child_pid,
            liveness,
            shared_memory_default: launch_recipe.shared_memory_default,
        }),
        Err(error) => {
            // The single cleanup choke point for every failure path below the
            // record's first write: `record.engine_pid` tells it whether a child
            // ever ran, so a pre-spawn failure deletes everything and a
            // post-spawn one keeps the record and log instead. It marks that
            // kept record `stopped` only while the record is still live — one a
            // crash path already stamped `failed` is deliberately left `failed`
            // rather than relabelled as an abandoned launch. See
            // `abandon_launch_record` in `launch_transaction.rs`.
            //
            // An engine seen dead at startup is not signalled: its pid is free.
            abandon_failed_managed_launch(paths, &record, engine_died_at_startup(&error));
            Err(error)
        }
    }
}

// Test-only, thread-scoped spawn interceptor for callers that cannot take a
// `spawn_override` argument (`start_managed_service`, `run_attached_service`):
// lets a test observe state at the instant production would spawn the child.
#[cfg(all(test, not(windows)))]
thread_local! {
    pub(super) static TEST_SPAWN_HOOK: std::cell::RefCell<Option<std::rc::Rc<SpawnOverride<'static>>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, not(windows)))]
fn test_spawn_hook() -> Option<std::rc::Rc<SpawnOverride<'static>>> {
    TEST_SPAWN_HOOK.with(|hook| hook.borrow().clone())
}

/// The stand-in engine behind [`super::readiness::e2e_simulate_startup_exit`]:
/// a shell that appends to the launch's own log and exits during startup.
#[cfg(all(feature = "e2e-oom-fault-injection", target_os = "linux"))]
fn simulated_startup_exit_spawner(log_path: &Path) -> Box<SpawnOverride<'static>> {
    let log_path = log_path.to_path_buf();
    Box::new(move |_command| {
        let log = fs::OpenOptions::new().append(true).open(&log_path)?;
        let stderr = log.try_clone()?;
        ProcessCommand::new("sh")
            .args(["-c", super::readiness::simulated_startup_exit_script()])
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(stderr)
            .spawn()
    })
}

#[cfg(not(windows))]
type SpawnOverride<'a> = dyn Fn(&mut ProcessCommand) -> io::Result<std::process::Child> + 'a;

/// The side-effecting half of the launch transaction: create the log, prepare
/// concrete argv, hand the leased port to the child, spawn it, reject a child
/// that has already exited, and publish the running record.
///
/// Split out of [`spawn_managed_engine_child`] so that *every* failure below the
/// record's first write is funnelled through one cleanup path before the
/// launch lock is released. Returns the child pid, and the retained child
/// handle the caller's readiness check needs to tell a dead child from a slow
/// one (see [`rocm_core::ManagedChildLiveness`]).
#[allow(clippy::too_many_arguments)]
fn launch_managed_engine_child_locked(
    paths: &AppPaths,
    record: &mut ManagedServiceRecord,
    lease: rocm_core::LoopbackPortLease,
    engine: &str,
    service_id: &str,
    resolve: &ResolveModelResponse,
    host: &str,
    device_policy: &DevicePolicy,
    gpu_indices: &[u32],
    runtime_id: Option<&str>,
    env_id: Option<&str>,
    engine_recipe: Option<&EngineRecipeHint>,
    // Test-only seam: lets a test assert the leased port is actually bindable
    // (i.e. released) at the exact point production would spawn the child,
    // without needing to fake or intercept the real spawn mechanics.
    #[cfg(not(windows))] spawn_override: Option<&SpawnOverride<'_>>,
) -> Result<(u32, rocm_core::ManagedChildLiveness)> {
    let port = record.port;
    if let Some(parent) = record.engine_state_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    fs::File::create(&record.log_path)
        .with_context(|| format!("failed to create {}", record.log_path.display()))?;
    let current_exe = managed_service_launcher_path()
        .context("failed to resolve current rocm executable path")?;
    let serve_args = builtin_engine_serve_http_args(
        engine,
        service_id,
        &resolve.canonical_model_id,
        host,
        port,
        device_policy,
        gpu_indices,
        runtime_id,
        env_id,
        engine_recipe,
        &record.engine_state_path,
        Some(&record.log_path),
    )?;
    // E2E-only: swap in arguments the child rejects at once, so the launch below
    // observes a real engine that really died during startup.
    #[cfg(feature = "e2e-test-hooks")]
    let serve_args = if scripted_managed_engine_startup_failure() {
        managed_engine_startup_failure_args()
    } else {
        serve_args
    };
    let engine_envs_root = env_root_for_service(paths, engine, runtime_id, env_id)?;
    // Hand the child the *path* to the endpoint key file (stored for a public bind
    // or a `--require-api-key` launch) via the environment. A path — not the
    // secret value — is what the detached-spawn primitives accept as an env
    // override, and it keeps the key off both the argv and the environment block.
    // `serve()` wrote the file before spawning.
    // Validity, not mere existence: the engine adapters resolve the key with
    // `endpoint_api_key_from_file` and enforce nothing when it yields `None`, so
    // an empty or malformed key file would otherwise satisfy the guard below and
    // still produce an unauthenticated public listener.
    let endpoint_key_file = endpoint_keys::endpoint_key_file_if_present(paths, service_id)
        .filter(|path| rocm_engine_protocol::endpoint_api_key_from_file(path).is_some());
    // `serve()` already resolved and stored the key for a public bind, so the
    // public-bind branch cannot fire on the fresh-launch path today. It is the
    // shared choke point for managed spawns, so enforce the invariant here too
    // rather than relying on every future caller having done so.
    //
    // `record.requires_api_key` is passed, not a literal, and the two arguments
    // are deliberately different things: that field is the `--require-api-key`
    // flag the caller passed, `endpoint_key_file` is whether a *usable* key is on
    // disk. A present but empty or malformed key file is where they disagree, and
    // is exactly what the `requires_api_key` branch exists to refuse.
    //
    // The field is threaded, never derived from the key file. Deriving it marked
    // every public bind as having demanded auth — see the assignment above.
    rocm_core::ensure_public_service_has_endpoint_key(
        host,
        endpoint_key_file.is_some(),
        record.requires_api_key,
        rocm_core::ServiceStart::Launch,
        &record.service_id,
        record.port,
    )?;
    // Hand the port over: close the probe socket before the spawn, still under
    // the caller's launch lock, so no other ROCm transaction can take it in the
    // meantime (a vLLM launch on Linux reads the socket tables first, below). On
    // a custom host the lease never held a socket and this is a no-op — the
    // engine owns that bind.
    debug_assert_eq!(lease.port(), port);
    lease.release();
    // Evidence for a vLLM engine that then fails to bind this port (#1419): what
    // holds the port at the moment the CLI lets go of it. It travels to the vLLM
    // adapter in the environment because that adapter starts the service log afresh
    // and writes it as the log's first lines (`write_bind_evidence` in
    // `engines/vllm/src/process.rs`), and it takes a second snapshot just before it
    // starts the server. No other engine reads the variable, so no other engine is
    // handed it. Reading the socket tables sits between the release and the spawn,
    // so it lengthens the time the port is free: the launch lock excludes other
    // ROCm transactions, not other processes. The walk of `/proc/<pid>/fd` that
    // names holders runs only when a socket that is not in `TIME_WAIT` is on the
    // port (`snapshot_with` in `crates/rocm-core/src/port_sockets.rs`). This is the
    // first-launch path; a restart and `rocmd`'s recovery respawn release their
    // leases in `service_control.rs` and `supervise.rs` and hand over nothing.
    #[cfg(target_os = "linux")]
    let handover_snapshot = (engine == "vllm").then(|| {
        rocm_core::port_sockets::port_snapshot_log_block(
            port,
            "after the port lease was released, before the engine spawns",
        )
    });
    #[cfg(windows)]
    let (child_pid, liveness) = {
        let env_values = app_path_env_var_values(paths, engine_envs_root.as_deref());
        let mut env_refs = app_path_env_var_refs(&env_values);
        if let Some(key_file) = endpoint_key_file.as_deref() {
            env_refs.push((rocm_engine_protocol::ENDPOINT_API_KEY_FILE_ENV, key_file));
        }
        // Watched through the process handle `CreateProcessW` returned, before
        // it is closed: re-checking the pid afterwards could find a different
        // process that reused it, and report a dead engine as running (#437).
        //
        // Through the *with-log* variant (ROCMAI-541), mirroring the Unix
        // branch's `attach_background_stdio` below: a plain detached spawn
        // leaves the child's output — including the error chain a failing
        // `__engine-serve-http` prints to stderr — reaching nothing, so the log
        // would stop at the engine's last explicit progress write and neither
        // `rocm serve --verbose` nor `rocm services logs` could show why it
        // died. The watch and the log are independent; this needs both.
        let spawn = rocm_core::spawn_detached_with_log_watching_startup(
            &current_exe,
            &serve_args,
            &env_refs,
            &record.log_path,
            MANAGED_ENGINE_STARTUP_SETTLE,
        )
        .context("failed to launch managed engine process")?;
        adopt_watched_engine_spawn(
            record,
            spawn.pid,
            managed_startup_exit(&spawn),
            service_id,
            || settle_startup_death(paths, service_id),
        )?;
        // The watch above is one-shot: it answers for the settle window only.
        // The readiness wait that follows needs a live view of the same child,
        // which is what `ManagedChildLiveness` carries (ROCMAI-541).
        (
            spawn.pid,
            rocm_core::ManagedChildLiveness::from_pid(spawn.pid),
        )
    };
    #[cfg(not(windows))]
    let (child_pid, liveness) = {
        let mut command = managed_service_process_command(&current_exe, &serve_args);
        command.stdin(Stdio::null());
        attach_background_stdio(&mut command, Some(&record.log_path))?;
        detach_background_command(&mut command);
        paths.apply_env(&mut command);
        if let Some(engine_envs_root) = engine_envs_root.as_deref() {
            command.env("ROCM_CLI_ENGINE_ENVS_ROOT", engine_envs_root);
        }
        if let Some(key_file) = endpoint_key_file.as_deref() {
            command.env(rocm_engine_protocol::ENDPOINT_API_KEY_FILE_ENV, key_file);
        }
        #[cfg(target_os = "linux")]
        if let Some(snapshot) = &handover_snapshot {
            command.env(rocm_engine_protocol::HANDOVER_PORT_SNAPSHOT_ENV, snapshot);
        }
        #[cfg(all(test, not(windows)))]
        let hook = test_spawn_hook();
        #[cfg(all(test, not(windows)))]
        let spawn_override = spawn_override.or(hook.as_deref());
        #[cfg(all(feature = "e2e-oom-fault-injection", target_os = "linux"))]
        let stand_in = super::readiness::e2e_simulate_startup_exit()
            .then(|| simulated_startup_exit_spawner(&record.log_path));
        #[cfg(all(feature = "e2e-oom-fault-injection", target_os = "linux"))]
        let spawn_override = spawn_override.or(stand_in.as_deref());
        let mut child = match spawn_override {
            Some(spawn) => spawn(&mut command),
            None => command.spawn(),
        }
        .context("failed to launch managed engine process")?;
        let child_pid = child.id();
        // Set before the immediate-exit check below, so a bail! here still leaves
        // `record.engine_pid` telling cleanup that a child was spawned. The
        // start-time token is captured here too, while the child is certainly
        // ours: cleanup binds its kill to it rather than to whatever owns the
        // pid by then.
        record.record_engine_identity(child_pid);
        thread::sleep(MANAGED_ENGINE_STARTUP_SETTLE);
        let startup_exit = child
            .try_wait()
            .context("failed to check managed engine startup state")?;
        fail_if_engine_died_at_startup(startup_exit, &record.log_path, service_id, || {
            settle_startup_death(paths, service_id)
        })?;
        (
            child_pid,
            rocm_core::ManagedChildLiveness::from_child(child),
        )
    };
    publish_spawned_engine(paths, service_id, record, child_pid).map(|pid| (pid, liveness))
}

/// Put a spawned engine on the launch's record as `running`, as the last step of
/// the launch, or fail it when a stop or removal has settled the claim since.
///
/// A failure leaves `record.engine_pid` naming the child, which is what
/// `abandon_failed_managed_launch` terminates; that is how the failure's own
/// "the failed launch terminates it" comes true. Shared by both platforms and
/// kept apart from the spawn so a test can drive it with a real child on every
/// lane, Windows included.
fn publish_spawned_engine(
    paths: &AppPaths,
    service_id: &str,
    record: &mut ManagedServiceRecord,
    child_pid: u32,
) -> Result<u32> {
    // The child is both roles until the engine state file names a separate
    // server process. Each role gets its own token, captured while the child is
    // alive: a stop pairs every recorded PID with its own token, and the two
    // PIDs diverge as soon as `rocmd` restarts the service — at which point an
    // engine PID recorded without one could only be signalled blind.
    // The engine's token was already captured right after the spawn (so cleanup
    // can bind to it); re-capturing here could replace it with a later owner's.
    //
    // Applied to the record as it is on disk, and only while it is still the
    // claim this launch wrote: a `rocm services stop` or `remove` does not take
    // the launch lock, so it can settle the claim while the child is spawned.
    // Writing the held copy back would revive that service as `running`.
    //
    // A stop still in flight counts too: `rocm services stop` writes its marker
    // before it signals anything, and having read the claim, which names no
    // process, it would never signal the engine published over it
    // (`live_and_no_stop_requested`). Refusing leaves the engine to the failed
    // launch's cleanup, and the stop then settles a record that names nothing.
    //
    // Only the fields this launch learned after its claim are applied: the engine
    // and supervisor identities and the `running` status. Everything else is
    // taken from the record on disk, which is the claim unless somebody wrote
    // since — and a write that left the claim this launch's must survive the
    // publish. So a field the launch sets on `record` after the claim write has
    // to be added here, or it is dropped when `record` is replaced by what was
    // published; `the_publish_applies_the_launch_s_own_fields_over_the_record_on_disk`
    // pins which fields those are.
    //
    // On any error here cleanup is the caller's job: `record.engine_pid` (set
    // above) is enough for `abandon_failed_managed_launch` to terminate this
    // child, which nothing on record names when the claim was taken away.
    let (engine_pid, engine_start_ticks) = (record.engine_pid, record.engine_start_ticks);
    let published = update_managed_record_on_disk(
        paths,
        service_id,
        |current| launch_still_owns(current, record),
        |current| {
            current.engine_pid = engine_pid;
            current.engine_start_ticks = engine_start_ticks;
            current.record_supervisor_identity(child_pid);
            current.status = "running".to_owned();
        },
    )
    .context("failed to publish the managed service record")?;
    let RecordUpdate::Written(published) = published else {
        bail!(
            "managed service `{service_id}` was stopped or removed, or a stop was requested \
             for it, while it was launching, so the engine it started (pid {child_pid}) is not \
             recorded on it; the failed launch terminates it"
        );
    };
    *record = *published;

    Ok(child_pid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managed_service_status::load_managed_services;
    use crate::service_launch::launch_transaction::live_managed_services;
    use crate::service_launch::test_support::sleeper_test_name;
    use crate::service_launch::test_support::write_live_service_record;
    use crate::tests::test_paths;
    use rocm_core::DEFAULT_LOCAL_HOST;

    /// An `ExitStatus` for `code`, built the way each platform's startup
    /// check gets one: `try_wait` on Unix, `GetExitCodeProcess` on Windows.
    fn exit_status(code: u8) -> ExitStatus {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt as _;
            ExitStatus::from_raw(i32::from(code) << 8)
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::ExitStatusExt as _;
            ExitStatus::from_raw(u32::from(code))
        }
    }

    #[test]
    fn a_child_that_exited_during_the_startup_window_is_reported_with_its_log() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let log = dir.path().join("engine.log");
        fs::write(&log, "boom: engine could not start\n")?;
        let error = fail_if_engine_died_at_startup(Some(exit_status(2)), &log, "svc", || {
            StartupDeath::Crash
        })
        .expect_err("a dead child must fail the launch");
        let message = format!("{error:#}");
        assert!(message.contains("boom"), "{message}");
        assert!(message.contains(&log.display().to_string()), "{message}");
        // The exit status is named on both platforms, not only where a `Child`
        // is at hand.
        let status_clause = format!(" with status {}", exit_status(2));
        assert!(message.contains(&status_clause), "{message}");
        // Typed, so cleanup knows not to signal a pid that is already free.
        assert!(engine_died_at_startup(&error));
        fail_if_engine_died_at_startup(None, &log, "svc", || {
            unreachable!("a live child must not be judged")
        })?;
        assert!(!engine_died_at_startup(&anyhow::anyhow!(
            "some other launch failure"
        )));

        // ROCMAI-541: a stop that landed inside the window is not a crash, and
        // must not be reported as one -- but it is still a dead child, so it
        // stays typed as such and its pid is never signalled.
        let stopped = fail_if_engine_died_at_startup(Some(exit_status(2)), &log, "svc-x", || {
            StartupDeath::DeliberateStop
        })
        .expect_err("a stopped child still fails the launch");
        let stopped_message = format!("{stopped:#}");
        assert!(
            stopped_message.contains("was stopped while it was starting"),
            "{stopped_message}"
        );
        assert!(
            !stopped_message.contains("boom"),
            "a stop must not be reported with the crash log: {stopped_message}"
        );
        assert!(engine_died_at_startup(&stopped));
        Ok(())
    }

    /// A child lost in the startup window is told apart from one a stop killed,
    /// and **neither writes a status**.
    ///
    /// This is the one path where this PR does not apply ROCMAI-541's "mark the
    /// state file `failed` on any error exit": an engine that died inside the
    /// settle window never became ready, and `rocmd`'s recovery restarts a
    /// `failed` record carrying no stop marker — which a crash does not carry —
    /// so `failed` here would hand recovery an engine that fails every start.
    /// #437 settled this path on `stopped`, written by the cleanup's
    /// `mark_launch_abandoned`, and pins it end to end in
    /// `@id:serve-managed-engine-dies-at-startup`.
    ///
    /// What the verdict still decides is what the user is *told*: a stop that
    /// landed in the window reports a stop, not a crash. Both arms are asserted,
    /// because a check that only looked at the crash arm would pass if
    /// `settle_startup_death` stopped consulting the stop marker at all. The
    /// no-write half is asserted too, so a reinstated `failed` stamp here turns
    /// this red rather than only the e2e lane.
    #[test]
    fn a_child_lost_in_the_startup_window_is_told_apart_from_a_stop_and_writes_nothing()
    -> Result<()> {
        for (stop_requested, expected) in [
            (false, StartupDeath::Crash),
            (true, StartupDeath::DeliberateStop),
        ] {
            let (root, paths) = test_paths(&format!("startup-death-{stop_requested}"));
            paths.ensure()?;
            let service_id = "svc-startup-death";
            let mut record =
                write_live_service_record(&paths, service_id, "model/one", 9123, "starting")?;
            if stop_requested {
                record.stop_requested_unix_ms = Some(1);
                record.write()?;
            }

            let verdict = settle_startup_death(&paths, service_id);

            assert_eq!(verdict, expected, "stop_requested={stop_requested}");
            let manifest = fs::read_to_string(&record.manifest_path)?;
            assert!(
                !manifest.contains("\"failed\""),
                "the startup verdict must not stamp the manifest: {manifest}"
            );
            let engine_state = fs::read_to_string(&record.engine_state_path).unwrap_or_default();
            assert!(
                !engine_state.contains("\"failed\""),
                "nor the engine state file: {engine_state}"
            );
            let _ = fs::remove_dir_all(&root);
        }
        Ok(())
    }

    #[cfg(not(windows))]
    fn vllm_resolve() -> ResolveModelResponse {
        ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "vllm".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuRequired,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        }
    }

    /// A vLLM serve under the shared-memory default, with the spawn intercepted so
    /// that no engine starts and the argv it would have been given is returned.
    #[cfg(not(windows))]
    fn spawn_vllm_with_shared_memory_default(
        paths: &AppPaths,
        service_id: &str,
    ) -> Result<(ManagedSpawn, Vec<String>)> {
        let argv = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let seen = std::rc::Rc::clone(&argv);
        TEST_SPAWN_HOOK.with(|hook| {
            *hook.borrow_mut() = Some(std::rc::Rc::new(move |command| {
                *seen.borrow_mut() = command
                    .get_args()
                    .map(|arg| arg.to_string_lossy().into_owned())
                    .collect();
                ProcessCommand::new("/bin/sh")
                    .arg("-c")
                    .arg("sleep 2")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            }));
        });
        let resolve = vllm_resolve();
        let spawned = spawn_managed_engine_child(
            paths,
            "vllm",
            service_id,
            "qwen",
            &resolve,
            DEFAULT_LOCAL_HOST,
            serve_port::PortRequest::Auto,
            &resolve.device_policy,
            &[],
            None,
            None,
            RequestedRecipe::new(None, true),
            false,
            false,
        );
        TEST_SPAWN_HOOK.with(|hook| *hook.borrow_mut() = None);
        let argv = argv.borrow().clone();
        spawned.map(|spawned| (spawned, argv))
    }

    /// The race the default must survive. `serve()` used to decide the default
    /// before the launch lock, from whether a matching service was live at that
    /// moment; one that was live then and gone by the time the lock was held left
    /// a fresh launch with no default, the unprotected reservation the default
    /// exists to prevent. The decision is now made here, in the locked section, so
    /// the same call that finds the service live and reuses it launches with the
    /// default once the service is gone.
    ///
    /// Fails when the default is decided anywhere but under the lock: pass the
    /// request through with the default already left out (what an early "a service
    /// is live" answer produced) and the second call's argv carries no
    /// `--gpu-memory-utilization`.
    #[test]
    #[cfg(not(windows))]
    fn a_matching_service_that_goes_away_before_the_lock_still_gets_the_default() -> Result<()> {
        let (root, paths) = test_paths("shared-memory-default-race");
        paths.ensure()?;
        fs::create_dir_all(paths.services_dir())?;
        // The server a pre-lock look would have found: live, started without the
        // default (as a build that predates it left it).
        let mut sleeper = ProcessCommand::new("sleep")
            .arg("30")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let mut existing = ManagedServiceRecord::new(
            &paths,
            "vllm-qwen-1000",
            "vllm",
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            11_530,
            "managed",
            sleeper.id(),
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        existing.status = "ready".to_owned();
        existing.engine_pid = Some(sleeper.id());
        existing.engine_recipe_json = None;
        existing.write()?;

        // While it is live it is reused as it is: no default, nothing launched.
        let reused = spawn_vllm_with_shared_memory_default(&paths, "vllm-qwen-2000");
        let Ok((ManagedSpawn::AlreadyRunning(report), _)) = reused else {
            let _ = sleeper.kill();
            let _ = fs::remove_dir_all(root);
            panic!("a live server started without the default must be reused");
        };
        assert_eq!(report.service_id, "vllm-qwen-1000");
        assert_eq!(report.shared_memory_default, None);

        // It goes away between that look and the locked one.
        sleeper.kill()?;
        sleeper.wait()?;

        let launched = spawn_vllm_with_shared_memory_default(&paths, "vllm-qwen-3000");
        let _ = fs::remove_dir_all(&root);
        let (spawned, argv) = launched?;
        let ManagedSpawn::Spawned {
            record,
            shared_memory_default,
            ..
        } = spawned
        else {
            panic!("the server is gone, so this must launch a new one");
        };
        assert_eq!(shared_memory_default, Some(0.3));
        let recorded = record.engine_recipe_json.unwrap_or_default();
        assert!(
            recorded.contains("--gpu-memory-utilization") && recorded.contains("0.3"),
            "the record must hold the recipe the engine was given: {recorded}"
        );
        assert!(
            argv.iter()
                .any(|arg| arg.contains("--gpu-memory-utilization") && arg.contains("0.3")),
            "the engine's argv must carry the reservation: {argv:?}"
        );
        Ok(())
    }

    /// A child that dies inside the startup window leaves a record that is
    /// `stopped` and not live, and an engine state file that does not claim a
    /// crash.
    ///
    /// The test above calls [`settle_startup_death`] directly, so it stops one
    /// frame short of the on-disk result. This drives a child that really is
    /// spawned and really is gone again through the whole call and asserts the
    /// **final** state, which is the only place the two files can be seen to
    /// disagree.
    ///
    /// `stopped` is #437's rule for this path and the reason is recovery:
    /// `rocmd` restarts a managed `failed` record that carries no stop marker,
    /// and an engine that died on the way up is the shape most likely to die
    /// again on the next start. The verdict here therefore writes nothing, and
    /// the cleanup's `mark_launch_abandoned` supplies `stopped`. Both files are
    /// asserted together, because a `failed` stamp reinstated in
    /// `settle_startup_death` would leave them disagreeing —
    /// `refresh_from_engine_state` does not re-read an engine state file behind
    /// a `stopped` manifest, so the pair would never reconcile.
    #[test]
    #[cfg(not(windows))]
    fn a_startup_window_death_leaves_a_stopped_record_both_files_agree_on() -> Result<()> {
        let (root, paths) = test_paths("startup-crash-survives-cleanup");
        paths.ensure()?;
        fs::create_dir_all(paths.services_dir())?;
        let service_id = "lemonade-startup-crash-cleanup";

        let resolve = ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };

        // A child that really is spawned and really is gone again before the
        // post-spawn window elapses — the production shape of the defect, and
        // the reason the record reaches the `Err` arm with `engine_pid` set.
        TEST_SPAWN_HOOK.with(|hook| {
            *hook.borrow_mut() = Some(std::rc::Rc::new(|_command| {
                ProcessCommand::new("/bin/sh")
                    .arg("-c")
                    .arg("exit 3")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            }));
        });
        let result = spawn_managed_engine_child(
            &paths,
            "lemonade",
            service_id,
            "qwen",
            &resolve,
            DEFAULT_LOCAL_HOST,
            serve_port::PortRequest::Auto,
            &resolve.device_policy,
            &[],
            None,
            None,
            None,
            false,
            false,
        );
        TEST_SPAWN_HOOK.with(|hook| *hook.borrow_mut() = None);

        let error = result.err().expect("a child that exited fails the launch");
        let manifest = ManagedServiceRecord::read_manifest(&paths, service_id)
            .expect("the dead launch keeps its record for `rocm services`/`rocm logs`");
        let engine_state = fs::read_to_string(&manifest.engine_state_path).unwrap_or_default();
        let _ = fs::remove_dir_all(&root);

        assert_eq!(
            manifest.status, "stopped",
            "a death in the startup window must not be handed to rocmd recovery: {error:#}"
        );
        assert!(
            !engine_state.contains("\"failed\""),
            "and the engine state file must not disagree with it: {engine_state}"
        );
        assert!(
            !manifest.is_live(),
            "a failed launch must stop reserving its port"
        );
        Ok(())
    }

    #[test]
    fn spawn_managed_engine_child_refuses_an_explicit_port_a_live_equivalent_does_not_serve()
    -> Result<()> {
        let (root, paths) = test_paths("dup-managed-explicit-port-differs");
        paths.ensure()?;
        let mut existing = ManagedServiceRecord::new(
            &paths,
            "lemonade-qwen-1000",
            "lemonade",
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            11510,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        existing.status = "ready".to_owned();
        existing.engine_pid = Some(std::process::id());
        existing.write()?;

        let resolve = ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };
        let launch = |port_request| {
            spawn_managed_engine_child(
                &paths,
                "lemonade",
                "lemonade-qwen-2000",
                "qwen",
                &resolve,
                "127.0.0.1",
                port_request,
                &resolve.device_policy,
                &[],
                None,
                None,
                None,
                false,
                false,
            )
        };

        let different = launch(serve_port::PortRequest::Explicit(11511));
        // The same port, and no port at all, still reuse the live service.
        let same = launch(serve_port::PortRequest::Explicit(11510));
        let auto = launch(serve_port::PortRequest::Auto);
        let _ = fs::remove_dir_all(root);

        let Err(error) = different else {
            panic!("a port the live service does not serve must be refused")
        };
        let message = error.to_string();
        assert!(
            message.contains("on port 11510") && message.contains("port 11511 would not be used"),
            "{message}"
        );
        assert!(matches!(same?, ManagedSpawn::AlreadyRunning(_)));
        assert!(matches!(auto?, ManagedSpawn::AlreadyRunning(_)));
        Ok(())
    }

    #[test]
    fn spawn_managed_engine_child_blocks_reuse_with_mismatched_recipe() -> Result<()> {
        // A live service recorded with one recipe (e.g. a tool-call parser flag)
        // must reject a relaunch requesting a different recipe rather than
        // silently reusing the old server, and the error must not claim the
        // mismatch is specifically about generation defaults when it could stem
        // from any recipe field.
        let (root, paths) = test_paths("dup-managed-recipe-mismatch");
        paths.ensure()?;
        let mut existing = ManagedServiceRecord::new(
            &paths,
            "lemonade-qwen-1000",
            "lemonade",
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            11510,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        existing.status = "ready".to_owned();
        existing.engine_pid = Some(std::process::id());
        existing.engine_recipe_json = Some(serde_json::to_string(&EngineRecipeHint {
            contract_version: rocm_engine_protocol::ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
            engine: "lemonade".to_owned(),
            required_flags: vec!["--tool-call-parser".to_owned(), "hermes".to_owned()],
            ..EngineRecipeHint::default()
        })?);
        existing.write()?;

        let resolve = ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };
        let requested_recipe = EngineRecipeHint {
            contract_version: rocm_engine_protocol::ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
            engine: "lemonade".to_owned(),
            required_flags: vec!["--temperature".to_owned(), "0.5".to_owned()],
            ..EngineRecipeHint::default()
        };

        let result = spawn_managed_engine_child(
            &paths,
            "lemonade",
            "lemonade-qwen-2000",
            "qwen",
            &resolve,
            "127.0.0.1",
            serve_port::PortRequest::Explicit(11511),
            &resolve.device_policy,
            &[],
            None,
            None,
            Some(&requested_recipe),
            false,
            false,
        );
        let _ = fs::remove_dir_all(root);

        let Err(error) = result else {
            panic!("mismatched recipe on a live service must be rejected")
        };
        let message = error.to_string();
        assert!(
            message.contains("different serve options"),
            "message should describe the mismatch generically: {message}"
        );
        assert!(
            message.contains("recipe hint, tool-call parser, or generation defaults"),
            "message should not single out generation defaults as the sole cause: {message}"
        );
        Ok(())
    }

    #[test]
    fn spawn_managed_engine_child_refuses_to_reuse_an_unauthenticated_service() -> Result<()> {
        // `--require-api-key` used to be accepted and dropped on this path. The
        // reuse branch returns before the flag is recorded and before the
        // endpoint key is checked, so a caller demanding auth got a server that
        // never had it, with no error. `rocm remote serve` then published that
        // endpoint onto the tailnet and printed a freshly minted key under "the
        // API key above is what stops anyone else calling it" — a false
        // assurance about an endpoint the whole tailnet can reach.
        //
        // Asserted through `spawn_managed_engine_child` rather than against the
        // guard's own arguments: the defect was the early return, so only the
        // real call site can fail for it.
        let (root, paths) = test_paths("dup-managed-unauthenticated-reuse");
        paths.ensure()?;
        let mut existing = ManagedServiceRecord::new(
            &paths,
            "lemonade-qwen-3000",
            "lemonade",
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            11520,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        existing.status = "ready".to_owned();
        existing.engine_pid = Some(std::process::id());
        // The state that matters: live, matching, and serving without auth.
        existing.requires_api_key = false;
        existing.write()?;

        let resolve = ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };

        let result = spawn_managed_engine_child(
            &paths,
            "lemonade",
            "lemonade-qwen-3001",
            "qwen",
            &resolve,
            "127.0.0.1",
            serve_port::PortRequest::Explicit(11520),
            &resolve.device_policy,
            &[],
            None,
            None,
            None,
            // The demand that used to be silently discarded.
            true,
            false,
        );
        let _ = fs::remove_dir_all(root);

        let Err(error) = result else {
            panic!(
                "reusing an unauthenticated service must not satisfy `--require-api-key`; a \
                 satisfied reuse leaves the endpoint open while the caller is told it is not"
            )
        };
        let message = error.to_string();
        assert!(
            message.contains("without authentication"),
            "the refusal must say why it refused: {message}"
        );
        // The printed hint must be the exact, directly-runnable command:
        // `main.rs`'s `service_actions_require_yes_and_render_sandbox_result`
        // proves this exact form (`rocm services stop <id> --yes`) is the one
        // the approval gate itself recommends. That running this form actually
        // clears *this* refusal — a service reused without the key it is now
        // being asked to require — is proven by
        // `@id:serve-require-api-key-refuses-unauthenticated-reuse`
        // (`tests/e2e-cucumber/features/model_serving.feature`, serve-24),
        // which reproduces this exact condition, runs the printed hint, and
        // asserts the record is left `stopped` — not by `stop_managed_services`
        // in `tests/e2e-cucumber/tests/e2e.rs`, which runs this same
        // invocation as best-effort teardown and never asserts success.
        assert!(
            message.contains("rocm services stop lemonade-qwen-3000 --yes"),
            "the refusal must name the way out, with the service to stop, directly runnable with --yes: {message}"
        );
        Ok(())
    }

    #[test]
    fn a_managed_spawn_refuses_an_invalid_key_file_on_a_service_that_requires_one() -> Result<()> {
        // Drives the real call site, not the guard's own arguments. The service
        // was launched with `--require-api-key`, and its key file is present but
        // invalid — so `requires_api_key` is true while `key_present` is false,
        // which is the only way to reach the first branch. A test calling
        // `rocm_core::ensure_public_service_has_endpoint_key` directly cannot catch a
        // mis-wired call site, which is the defect that has occurred here twice.
        //
        // The flag is passed explicitly rather than inferred from the key file.
        // Inferring it marked every public bind as having demanded auth, because
        // a public bind always has a key file whether or not it asked for one.
        let (root, paths) = test_paths("managed-spawn-invalid-key");
        paths.ensure()?;
        fs::create_dir_all(paths.services_dir())?;

        // Non-empty but invalid (embedded CR/LF), so the file exists and is not
        // merely empty (requires_api_key = true) but yields no usable key
        // (key_present = false) — `endpoint_api_key_from_file` rejects embedded
        // control characters. An empty seed here would let the post-condition
        // below pass even if the real cleanup call never ran, since
        // `endpoint_api_key` already reads back `None` for an empty file whether
        // or not it was ever deleted.
        endpoint_keys::store_endpoint_api_key(
            &paths,
            "lemonade-qwen-3000",
            "bad-key\r\nX-Injected: value",
        )?;

        let resolve = ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };

        let result = spawn_managed_engine_child(
            &paths,
            "lemonade",
            "lemonade-qwen-3000",
            "qwen",
            &resolve,
            // Loopback on purpose: the public-bind branch must not be what
            // refuses this, or the test would pass with the guard disabled.
            "127.0.0.1",
            serve_port::PortRequest::Explicit(11512),
            &resolve.device_policy,
            &[],
            None,
            None,
            None,
            true,
            false,
        );

        // This guard fires before any child is spawned, so `record.engine_pid`
        // is still `None` when `spawn_managed_engine_child`'s cleanup arm calls
        // `abandon_failed_managed_launch` — proving its pre-spawn branch
        // (delete everything) runs from the real call site, not just from the
        // `abandoned_launch_leaves_no_record_log_or_endpoint_key` test that
        // calls the helper directly.
        let manifest_path = paths.service_manifest_path("lemonade-qwen-3000");
        let log_path = paths.service_log_path("lemonade-qwen-3000");
        let engine_state_path = paths.service_engine_state_path("lemonade", "lemonade-qwen-3000");
        let key_file_path = endpoint_keys::endpoint_key_file_path(&paths, "lemonade-qwen-3000");
        let live = live_managed_services(&paths);
        let _ = fs::remove_dir_all(root);

        let Err(error) = result else {
            panic!("a service requiring a key must not spawn with an unusable key file")
        };
        let message = error.to_string();
        assert!(
            message.contains("--require-api-key"),
            "the refusal must name the flag the service was launched with: {message}"
        );
        assert!(
            message.contains("without authentication"),
            "the refusal must say what the risk is: {message}"
        );
        // The spawn's refusal is the shared guard's, worded for a launch — the
        // same text `rocm services restart` and the daemon print, bar the
        // action. A private copy here, or the wrong action passed, would differ.
        assert_eq!(
            message,
            rocm_core::ensure_public_service_has_endpoint_key(
                "127.0.0.1",
                false,
                true,
                rocm_core::ServiceStart::Launch,
                "lemonade-qwen-3000",
                11512,
            )
            .unwrap_err()
            .to_string()
        );
        assert!(
            message.contains("launching it would open it without authentication"),
            "{message}"
        );
        assert!(
            !manifest_path.exists(),
            "a pre-spawn failure must not leave a record"
        );
        assert!(
            !log_path.exists(),
            "a pre-spawn failure must not leave a log"
        );
        assert!(
            !engine_state_path.exists(),
            "a pre-spawn failure must not leave engine state"
        );
        assert!(
            !key_file_path.exists(),
            "a pre-spawn failure must delete the unusable key file from disk, not merely \
             leave it unreadable as a key"
        );
        assert!(
            live.is_empty(),
            "a pre-spawn failure must leave no reservation"
        );
        Ok(())
    }

    #[test]
    fn an_engine_that_dies_at_startup_keeps_an_abandoned_record_and_is_never_signalled()
    -> Result<()> {
        // Drives the real call site's *post*-spawn cleanup branch, which
        // neither `abandoned_launch_*` test reaches (they call
        // `abandon_failed_managed_launch` directly). An engine name this
        // binary does not build in makes the real spawned child (a second
        // `rocm` process) exit almost immediately via
        // `run_builtin_engine_serve_http`'s `other => bail!(...)` arm. The
        // startup check sees it exit (`try_wait` on Unix, the watched spawn's
        // exit code on Windows), after `launch_managed_engine_child_locked` has
        // already set `record.engine_pid` — so cleanup must keep the record and
        // log for inspection, keep the `failed` its own crash path recorded
        // (this used to be forced to `stopped` to keep rocmd recovery from
        // respawning it; whether a `failed` record should be a recovery
        // candidate is the open question this PR's "Known limitations" records,
        // and the assertion below pins what it does today, not what it should
        // do), clear only the endpoint key, and never signal the engine: its
        // pid is free. This drives the real mapping from the startup check's
        // error to that cleanup, on every platform.
        //
        // The child always dies near-instantly, but `spawn_managed_engine_child`
        // only reports that within a fixed startup-check window. On a loaded or
        // antivirus-scanning Windows CI box, a fresh debug `rocm.exe` can
        // occasionally be slow enough to start that the window is missed even
        // though the child is already doomed — so poll by retrying a fresh
        // attempt (its own service id/port, so no stale manifest collides) up
        // to a deadline instead of asserting on one race-prone attempt.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut attempt: u16 = 0;
        let (root, paths, service_id, result) = loop {
            attempt += 1;
            let (root, paths) =
                test_paths(&format!("managed-spawn-unknown-engine-cleanup-{attempt}"));
            paths.ensure()?;
            let service_id = format!("no-such-engine-qwen-{}", 4000 + attempt);
            endpoint_keys::store_endpoint_api_key(&paths, &service_id, "test-key")?;

            let resolve = ResolveModelResponse {
                canonical_model_id: "qwen-canonical".to_owned(),
                served_model_id: None,
                task: "chat".to_owned(),
                source: "hf".to_owned(),
                revision: "main".to_owned(),
                loader: "llama.cpp".to_owned(),
                trust_remote_code: false,
                chat_template_mode: "auto".to_owned(),
                dtype: "auto".to_owned(),
                device_policy: DevicePolicy::GpuPreferred,
                estimated_memory: "unknown".to_owned(),
                launch_defaults: serde_json::json!({}),
                engine_recipe: None,
                warnings: Vec::new(),
            };

            let result = spawn_managed_engine_child(
                &paths,
                "no-such-engine",
                &service_id,
                "qwen",
                &resolve,
                "127.0.0.1",
                serve_port::PortRequest::Explicit(11_514 + attempt),
                &resolve.device_policy,
                &[],
                None,
                None,
                None,
                false,
                false,
            );

            if result.is_ok() && std::time::Instant::now() < deadline {
                let _ = fs::remove_dir_all(&root);
                continue;
            }
            break (root, paths, service_id, result);
        };

        let manifest_path = paths.service_manifest_path(&service_id);
        let log_path = paths.service_log_path(&service_id);
        let persisted = load_managed_services(&paths)
            .expect("re-read manifests")
            .into_iter()
            .find(|candidate| candidate.service_id == service_id);
        let key = endpoint_keys::endpoint_api_key(&paths, &service_id);
        let live = live_managed_services(&paths);

        let Err(error) = result else {
            panic!("an engine this binary does not build in must not report success")
        };
        let message = error.to_string();
        assert!(
            message.contains("managed engine exited immediately"),
            "the failure must come from the spawned child dying, not an earlier guard: {message}"
        );
        assert!(
            manifest_path.exists(),
            "a post-spawn failure must keep the record for inspection"
        );
        assert!(
            log_path.exists(),
            "a post-spawn failure must keep the log for inspection"
        );
        let persisted =
            persisted.expect("a post-spawn failure must leave the record on disk, not delete it");
        // `stopped`, and the engine state file must agree with it.
        //
        // The startup verdict writes nothing (see `settle_startup_death`): a
        // child that died inside the settle window never became ready, and
        // `rocmd`'s recovery restarts a managed `failed` record carrying no
        // stop marker, which a crash does not. #437 settled this path on
        // `stopped` for that reason and pins it end to end in
        // `@id:serve-managed-engine-dies-at-startup`.
        //
        // The paths that *do* leave `failed` standing are the ones where the
        // engine had already come up — `readiness::settle_exited_service`, the
        // attached `ServerExited` arm, `service_control::settle_restart_startup_death`
        // — which is what ROCMAI-541's own serve-67/68 exercise. Recovery
        // respawning one of those is intended; respawning an engine that never
        // started is a loop.
        assert_eq!(
            persisted.status, "stopped",
            "a death inside the startup window must not be handed to rocmd recovery"
        );
        assert_eq!(
            key, None,
            "a post-spawn failure must still clear the endpoint key"
        );
        assert!(
            live.is_empty(),
            "an abandoned record must not still reserve its port"
        );
        assert_eq!(
            persisted.engine_pid, None,
            "the record must not name an engine seen dead: its pid is free"
        );
        let audit = fs::read_to_string(paths.audit_events_path()).unwrap_or_default();
        let _ = fs::remove_dir_all(root);
        assert!(
            !audit.contains("managed_service_launch_cleanup"),
            "cleanup must not signal an engine the startup check saw die:\n{audit}"
        );
        Ok(())
    }

    #[test]
    fn a_watched_spawn_seen_dead_is_never_put_on_record() -> Result<()> {
        // The Windows ordering, on every lane: the startup check runs before
        // the pid is recorded, so an engine seen dead is never named.
        let dir = tempfile::tempdir()?;
        let (_root, paths) = test_paths("adopt-watched-spawn");
        let mut record = write_live_service_record(
            &paths,
            "lemonade-adopt-watched",
            "adopt-watched-model",
            11_499,
            "starting",
        )?;
        record.engine_pid = None;
        record.log_path = dir.path().join("engine.log");
        fs::write(&record.log_path, "engine: bad flag\n")?;

        let error =
            adopt_watched_engine_spawn(&mut record, 4242, Some(exit_status(2)), "svc", || {
                StartupDeath::Crash
            })
            .expect_err("an engine seen dead must fail the launch");
        assert!(engine_died_at_startup(&error), "{error:#}");
        assert_eq!(
            record.engine_pid, None,
            "a dead engine's pid was put on record"
        );

        assert_eq!(
            adopt_watched_engine_spawn(&mut record, std::process::id(), None, "svc", || {
                unreachable!("a live engine must not be judged")
            })?,
            std::process::id()
        );
        assert_eq!(
            record.engine_pid,
            Some(std::process::id()),
            "a live engine must be on record before anything else can fail"
        );
        Ok(())
    }

    #[test]
    fn select_gpu_indices_under_launch_lock_blocks_until_the_holder_releases() -> Result<()> {
        // Exercises the real lock-acquisition function production callers use
        // (`select_gpu_indices_under_launch_lock`) against a lock another thread
        // actually holds, so a refactor that dropped the lock early would fail
        // here. `spawn_managed_engine_child` is then run for real, but only via
        // its `AlreadyLive` short-circuit (a pre-seeded duplicate record), so no
        // child process is ever launched. The holder writes nothing: this does
        // not show a write made under the lock being observed.
        use std::sync::{Arc, Barrier};
        use std::time::Instant;

        let (root, paths) = test_paths("launch-lock-holds-across-spawn");
        paths.ensure()?;
        write_live_service_record(&paths, "lemonade-held-1", "held-canonical", 11_520, "ready")?;

        let barrier = Arc::new(Barrier::new(2));
        let hold_for = Duration::from_millis(250);

        let holder_paths = paths.clone();
        let holder_barrier = Arc::clone(&barrier);
        let holder = thread::spawn(move || -> Result<()> {
            let _lock = rocm_core::FileLock::acquire(holder_paths.managed_launch_lock_path())?;
            holder_barrier.wait();
            thread::sleep(hold_for);
            Ok(())
        });

        barrier.wait();
        let started = Instant::now();
        let (gpu_indices, launch_lock) = crate::gpu_policy::select_gpu_indices_under_launch_lock(
            &paths,
            true,
            None,
            || None,
            None,
            None,
        )?;
        let waited = started.elapsed();

        let resolve = ResolveModelResponse {
            canonical_model_id: "held-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };
        let spawn = spawn_managed_engine_child(
            &paths,
            "lemonade",
            "lemonade-held-2",
            "held-model",
            &resolve,
            DEFAULT_LOCAL_HOST,
            serve_port::PortRequest::Auto,
            &resolve.device_policy,
            &gpu_indices,
            None,
            None,
            None,
            false,
            false,
        );
        drop(launch_lock);
        holder.join().expect("holder thread")?;
        let _ = fs::remove_dir_all(root);

        // `thread::sleep` only guarantees *at least* `hold_for`, but under a
        // loaded host (e.g. a full parallel `cargo test` run on WSL2) timer
        // coalescing can make the measured wait a hair short of the nominal
        // hold. Allow a small margin so the test still fails loudly if the
        // call returns early, without being flaky on actual block duration.
        let margin = Duration::from_millis(20);
        assert!(
            waited + margin >= hold_for,
            "select_gpu_indices_under_launch_lock returned before the holder released the lock: waited {waited:?}, held {hold_for:?}"
        );
        match spawn? {
            ManagedSpawn::AlreadyRunning(report) => {
                assert_eq!(report.service_id, "lemonade-held-1");
            }
            ManagedSpawn::Spawned { .. } => {
                panic!(
                    "expected the pre-seeded AlreadyLive record to short-circuit, not a real spawn"
                )
            }
        }
        Ok(())
    }

    /// Launches `engine` through the injected spawn, and returns the port, whether
    /// a bind on it succeeded at the instant of the spawn, and the port snapshot
    /// the command carried for the engine, if any.
    #[cfg(not(windows))]
    fn launch_observing_the_spawn(engine: &str) -> Result<(u16, bool, Option<String>)> {
        let service_id = format!("{engine}-release-before-spawn");
        // `lease.release()` must run before the child is spawned, not after,
        // or the engine is handed a port the CLI is still holding open.
        // Proven via the injected `spawn_override` seam: it asserts a fresh
        // bind on the leased port succeeds at the exact instant production
        // would spawn, which only holds if the lease was already released.
        let (root, paths) = test_paths(&format!("launch-releases-port-before-spawn-{engine}"));
        paths.ensure()?;
        fs::create_dir_all(paths.services_dir())?;

        // Ephemeral, not a fixed number in the automatic range, which a real
        // `rocm serve` on the developer's machine could be holding.
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))?
            .local_addr()?
            .port();
        let lease = rocm_core::lease_loopback_port(port)?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            &service_id,
            engine,
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.write()?;

        let resolve = ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };

        let bind_succeeded = std::cell::Cell::new(false);
        let handed_snapshot = std::cell::RefCell::new(None);
        let spawn_override: &dyn Fn(&mut ProcessCommand) -> io::Result<std::process::Child> =
            &|command| {
                // The engine adapter writes this into the service log (#1419).
                *handed_snapshot.borrow_mut() = command
                    .get_envs()
                    .find(|(name, _)| *name == rocm_engine_protocol::HANDOVER_PORT_SNAPSHOT_ENV)
                    .and_then(|(_, value)| value.map(|v| v.to_string_lossy().into_owned()));
                // Retry briefly: a sibling test's concurrent fork can hold a copy
                // of the just-released socket until its exec closes it.
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !bind_succeeded.get() && std::time::Instant::now() < deadline {
                    bind_succeeded.set(std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
                }
                // A long-lived no-op child stands in for the engine: `_command`
                // carries real serve args this test binary cannot execute as
                // itself (see `managed_launch_cleanup_sleeper_child`).
                ProcessCommand::new(std::env::current_exe().expect("test binary"))
                    .arg(sleeper_test_name())
                    .arg("--exact")
                    .arg("--ignored")
                    .env("ROCM_TEST_SLEEPER_CHILD", "1")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            };

        let result = launch_managed_engine_child_locked(
            &paths,
            &mut record,
            lease,
            engine,
            &service_id,
            &resolve,
            "127.0.0.1",
            &resolve.device_policy,
            &[],
            None,
            None,
            None,
            Some(spawn_override),
        );
        if let Ok((child_pid, _)) = result.as_ref() {
            let _ = rocm_core::terminate_process(*child_pid);
        }
        let _ = fs::remove_dir_all(root);

        result?;
        Ok((port, bind_succeeded.get(), handed_snapshot.into_inner()))
    }

    #[test]
    #[cfg(not(windows))]
    fn launch_releases_the_leased_port_before_spawning_the_child() -> Result<()> {
        let (_, bind_succeeded, _) = launch_observing_the_spawn("lemonade")?;
        assert!(
            bind_succeeded,
            "the port must already be bindable (released) by the time the child is spawned"
        );
        Ok(())
    }

    /// The vLLM adapter writes this into the service log (#1419). Taken after the
    /// release, so this process holds nothing on the port; judged by whether *this*
    /// process holds it, because a sibling test's concurrent fork can briefly hold
    /// a copy of the just-released socket, which the bind check above retries for.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_vllm_launch_hands_the_adapter_the_port_snapshot_taken_after_the_release() -> Result<()> {
        let (port, _, snapshot) = launch_observing_the_spawn("vllm")?;
        let snapshot = snapshot.expect("a vLLM launch carries the snapshot");
        assert!(
            snapshot.starts_with(
                "rocm: socket snapshot, after the port lease was released, before the engine spawns:\n"
            ),
            "{snapshot}"
        );
        assert!(
            snapshot.contains(&format!("rocm: port {port}: ")),
            "{snapshot}"
        );
        assert!(
            !snapshot.contains(&format!("pid={} ", std::process::id())),
            "the lease was still held when the snapshot was taken: {snapshot}"
        );
        Ok(())
    }

    /// Only the vLLM adapter reads the variable, so no other engine is handed it.
    #[test]
    #[cfg(not(windows))]
    fn an_engine_other_than_vllm_is_handed_no_port_snapshot() -> Result<()> {
        let (_, _, snapshot) = launch_observing_the_spawn("lemonade")?;
        assert_eq!(snapshot, None);
        Ok(())
    }

    /// A launch's claim written to disk, with the engine answer and port lease
    /// `launch_managed_engine_child_locked` takes, for tests driving it through
    /// the injected spawn.
    #[cfg(not(windows))]
    fn claimed_launch(
        paths: &AppPaths,
        service_id: &str,
    ) -> Result<(
        ManagedServiceRecord,
        ResolveModelResponse,
        rocm_core::LoopbackPortLease,
    )> {
        paths.ensure()?;
        fs::create_dir_all(paths.services_dir())?;
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))?
            .local_addr()?
            .port();
        let lease = rocm_core::lease_loopback_port(port)?;
        let record = ManagedServiceRecord::new(
            paths,
            service_id,
            "lemonade",
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.write()?;
        let resolve = ResolveModelResponse {
            canonical_model_id: "qwen-canonical".to_owned(),
            served_model_id: None,
            task: "chat".to_owned(),
            source: "hf".to_owned(),
            revision: "main".to_owned(),
            loader: "llama.cpp".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuPreferred,
            estimated_memory: "unknown".to_owned(),
            launch_defaults: serde_json::json!({}),
            engine_recipe: None,
            warnings: Vec::new(),
        };
        Ok((record, resolve, lease))
    }

    /// The sleeper child the injected spawn starts in place of an engine.
    #[cfg(not(windows))]
    fn spawn_sleeper() -> io::Result<std::process::Child> {
        ProcessCommand::new(std::env::current_exe().expect("test binary"))
            .arg(sleeper_test_name())
            .arg("--exact")
            .arg("--ignored")
            .env("ROCM_TEST_SLEEPER_CHILD", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
    }

    /// What another command did to the claim while the engine spawned, for
    /// [`publish_refused_and_cleaned_up`].
    #[derive(Clone, Copy, Debug)]
    enum ConcurrentWrite {
        /// `rocm services stop` finished: the marker and `stopped`.
        SettledStop,
        /// `rocm services stop` has written its marker and not yet `stopped`:
        /// the record still reads live.
        InFlightStop,
        /// `rocm services remove` deleted the record.
        Removal,
    }

    /// The step after the spawn, on every platform and so on the Windows gate:
    /// a stop (settled or still in flight) or a removal made while the engine
    /// spawned fails the publish and is kept as it is, and the cleanup the
    /// failure promises ("the failed launch terminates it") terminates the real
    /// child through the same routine a stop uses — a tree kill on Windows.
    #[test]
    fn a_publish_refused_by_a_stop_leaves_the_stop_and_the_cleanup_ends_the_engine() -> Result<()> {
        for concurrent in [ConcurrentWrite::SettledStop, ConcurrentWrite::InFlightStop] {
            let (after, child_pid, error, exited) = publish_refused_and_cleaned_up(concurrent)?;
            let after = after.expect("a stopped record is kept");
            assert!(
                error.contains("while it was launching, so the engine it started")
                    && error.contains(&format!("(pid {child_pid})"))
                    && error.contains("the failed launch terminates it"),
                "{concurrent:?}: {error}"
            );
            assert!(
                exited,
                "{concurrent:?}: the engine the failure says is terminated is still running"
            );
            let expected_status = match concurrent {
                ConcurrentWrite::InFlightStop => "starting",
                _ => "stopped",
            };
            assert_eq!(
                after.status, expected_status,
                "{concurrent:?}: the stop was overwritten"
            );
            assert_eq!(
                after.stop_requested_unix_ms,
                Some(4_244),
                "{concurrent:?}: the stop marker was erased"
            );
            assert_eq!(
                after.engine_pid, None,
                "{concurrent:?}: the refused engine was put on record"
            );
        }
        Ok(())
    }

    /// The `RecordUpdate::Gone` half of the same guarded publish: a record
    /// `rocm services remove` deleted while the engine spawned is not
    /// re-created, and the engine is terminated all the same.
    #[test]
    fn a_publish_refused_by_a_removal_does_not_recreate_the_record() -> Result<()> {
        let (after, child_pid, error, exited) =
            publish_refused_and_cleaned_up(ConcurrentWrite::Removal)?;
        assert!(
            error.contains("while it was launching, so the engine it started")
                && error.contains(&format!("(pid {child_pid})")),
            "{error}"
        );
        assert!(
            exited,
            "the engine the failure says is terminated is still running"
        );
        assert!(
            after.is_none(),
            "the removed record was re-created: {after:?}"
        );
        Ok(())
    }

    /// Claim a record, start a real child as the engine, apply `concurrent` to
    /// the record on disk, then run the publish and, as
    /// `spawn_managed_engine_child` does on its error, the failed launch's
    /// cleanup. Returns the record left on disk (`None` when there is none), the
    /// child's pid, the publish error and whether the child exited.
    fn publish_refused_and_cleaned_up(
        concurrent: ConcurrentWrite,
    ) -> Result<(Option<ManagedServiceRecord>, u32, String, bool)> {
        let (root, paths) = test_paths(&format!("publish-refused-{concurrent:?}"));
        paths.ensure()?;
        fs::create_dir_all(paths.services_dir())?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            "lemonade-publish-refused",
            "lemonade",
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            11_489,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.write()?;
        // `std::process` paths spelled out: this module imports `Command` and
        // `Stdio` only off Windows, and this test runs on Windows too.
        let mut child = std::process::Command::new(std::env::current_exe()?)
            .arg("--exact")
            .arg(sleeper_test_name())
            .arg("--ignored")
            .arg("--test-threads=1")
            .env("ROCM_TEST_SLEEPER_CHILD", "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()?;
        let child_pid = child.id();
        // As both platforms do before the publish: the engine is on the held
        // record with its token, so cleanup knows what to terminate.
        record.record_engine_identity(child_pid);
        // Neither `rocm services stop` nor `remove` takes the launch lock.
        match concurrent {
            ConcurrentWrite::Removal => fs::remove_file(&record.manifest_path)?,
            ConcurrentWrite::SettledStop | ConcurrentWrite::InFlightStop => {
                let mut stopping = ManagedServiceRecord::read_manifest(&paths, &record.service_id)?;
                stopping.stop_requested_unix_ms = Some(4_244);
                if matches!(concurrent, ConcurrentWrite::SettledStop) {
                    stopping.status = "stopped".to_owned();
                }
                stopping.write()?;
            }
        }

        let result =
            publish_spawned_engine(&paths, &record.service_id.clone(), &mut record, child_pid);
        // Computed as `spawn_managed_engine_child` computes it, so the test
        // follows production if the publish ever reports a startup death.
        let child_known_dead = result.as_ref().err().is_some_and(engine_died_at_startup);
        let error = result.as_ref().err().map(|error| format!("{error:#}"));
        abandon_failed_managed_launch(&paths, &record, child_known_dead);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut exited = false;
        while std::time::Instant::now() < deadline {
            if child.try_wait()?.is_some() {
                exited = true;
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        if !exited {
            let _ = child.kill();
            let _ = child.wait();
        }
        let after = record
            .manifest_path
            .exists()
            .then(|| ManagedServiceRecord::read_manifest(&paths, &record.service_id))
            .transpose();
        let _ = fs::remove_dir_all(root);
        let error = error.expect("a publish over a stop or a removal must fail");
        Ok((after?, child_pid, error, exited))
    }

    /// The publish writes the launch's own fields onto the record as it is on
    /// disk, not the copy the launch holds: a write made since the claim that
    /// left it the launch's (here a restart count; a stop marker would make the
    /// publish refuse, see `a_publish_refused_by_a_stop_*`) survives, and the published record differs from the claim in
    /// exactly the engine and supervisor identities and the status. The held
    /// copy is replaced by what was published, so the two agree.
    #[test]
    #[cfg(not(windows))]
    fn the_publish_applies_the_launch_s_own_fields_over_the_record_on_disk() -> Result<()> {
        let (root, paths) = test_paths("launch-publish-fields");
        let (mut record, resolve, lease) = claimed_launch(&paths, "lemonade-publish-fields")?;
        let manifest_paths = paths.clone();
        let service_id = record.service_id.clone();
        let spawn_override: &dyn Fn(&mut ProcessCommand) -> io::Result<std::process::Child> =
            &|_command| {
                let mut marked = ManagedServiceRecord::read_manifest(&manifest_paths, &service_id)
                    .expect("claim on disk");
                marked.restart_count = 4_243;
                marked.write().expect("write the restart count");
                spawn_sleeper()
            };
        let claim = serde_json::to_value(&record)?;

        let result = launch_managed_engine_child_locked(
            &paths,
            &mut record,
            lease,
            "lemonade",
            "lemonade-publish-fields",
            &resolve,
            "127.0.0.1",
            &resolve.device_policy,
            &[],
            None,
            None,
            None,
            Some(spawn_override),
        );
        if let Some(pid) = record.engine_pid {
            let _ = rocm_core::terminate_process(pid);
        }
        let on_disk = ManagedServiceRecord::read_manifest(&paths, &record.service_id);
        let _ = fs::remove_dir_all(root);
        let (child_pid, _liveness) = result?;
        let on_disk = serde_json::to_value(on_disk?)?;

        let mut expected = claim;
        expected["restart_count"] = serde_json::json!(4_243);
        expected["engine_pid"] = serde_json::json!(child_pid);
        expected["supervisor_pid"] = serde_json::json!(child_pid);
        expected["engine_start_ticks"] = on_disk["engine_start_ticks"].clone();
        expected["supervisor_start_ticks"] = on_disk["supervisor_start_ticks"].clone();
        expected["status"] = serde_json::json!("running");
        assert_eq!(
            on_disk, expected,
            "the publish changed a field it does not own"
        );
        assert_eq!(
            serde_json::to_value(&record)?,
            on_disk,
            "the held copy disagrees"
        );
        Ok(())
    }

    #[test]
    #[cfg(not(windows))]
    fn a_stop_settled_while_the_engine_spawns_is_kept_and_the_engine_terminated() -> Result<()> {
        let (root, paths) = test_paths("launch-stopped-during-spawn");
        let (mut record, resolve, lease) = claimed_launch(&paths, "lemonade-stopped-during-spawn")?;
        let manifest_paths = paths.clone();
        let service_id = record.service_id.clone();
        let spawn_override: &dyn Fn(&mut ProcessCommand) -> io::Result<std::process::Child> =
            &|_command| {
                // `rocm services stop` settles the claim while the child is
                // being spawned; it takes no launch lock.
                let mut stopped = ManagedServiceRecord::read_manifest(&manifest_paths, &service_id)
                    .expect("claim on disk");
                stopped.stop_requested_unix_ms = Some(4_242);
                stopped.status = "stopped".to_owned();
                stopped.write().expect("write stop");
                ProcessCommand::new(std::env::current_exe().expect("test binary"))
                    .arg(sleeper_test_name())
                    .arg("--exact")
                    .arg("--ignored")
                    .env("ROCM_TEST_SLEEPER_CHILD", "1")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            };

        let result = launch_managed_engine_child_locked(
            &paths,
            &mut record,
            lease,
            "lemonade",
            "lemonade-stopped-during-spawn",
            &resolve,
            "127.0.0.1",
            &resolve.device_policy,
            &[],
            None,
            None,
            None,
            Some(spawn_override),
        );
        let child_pid = record.engine_pid.expect("the child is known to cleanup");
        let error = match result {
            Ok((pid, _liveness)) => {
                let _ = rocm_core::terminate_process(pid);
                let _ = fs::remove_dir_all(&root);
                panic!("a launch whose record was stopped must not report success");
            }
            Err(error) => error,
        };
        // What `spawn_managed_engine_child` does with that error.
        abandon_failed_managed_launch(&paths, &record, engine_died_at_startup(&error));
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while super::super::readiness::service_pid_is_alive(child_pid)
            && std::time::Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(50));
        }
        let child_alive = super::super::readiness::service_pid_is_alive(child_pid);
        if child_alive {
            let _ = rocm_core::terminate_process(child_pid);
        }
        let after = ManagedServiceRecord::read_manifest(&paths, &record.service_id);
        let _ = fs::remove_dir_all(root);
        let after = after?;
        assert!(
            error
                .to_string()
                .contains("while it was launching, so the engine it started"),
            "{error:#}"
        );
        assert_eq!(after.status, "stopped", "the stop was overwritten");
        assert_eq!(
            after.stop_requested_unix_ms,
            Some(4_242),
            "the stop marker was erased"
        );
        assert_eq!(
            after.supervisor_pid, 0,
            "the unrecorded child was put on record"
        );
        assert!(
            !child_alive,
            "the engine nothing records must be terminated"
        );
        Ok(())
    }
}
