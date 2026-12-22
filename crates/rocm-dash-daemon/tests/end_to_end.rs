// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! End-to-end integration test: spawn the runner with a CSV, drive a broadcast
//! subscriber from the same process, and assert Snapshot + BenchmarkRowsAppended
//! events arrive.
//!
//! Exercises the daemon's public library surface (`rocm_dash_daemon::*`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration-test crate: its helpers sit outside `#[test]` fns, and a failure must fail the test"
)]

use std::time::Duration;

use rocm_dash_core::metrics::Snapshot;
use rocm_dash_core::protocol::Event;
use tokio::sync::broadcast;
use tokio::time::timeout;

use std::sync::{Arc, Mutex};

use rocm_dash_daemon::bench_ring::BenchRing;
use rocm_dash_daemon::runner;
use rocm_dash_daemon::snapshot_ring::SnapshotRing;

const HEADER: &str = "cell,run,wall_s,n_requests,main_prompt_n,prompt_tokens,prompt_tps,\
    completion_tokens,gen_tps,max_running_reqs,max_waiting_reqs,out_chars,rc,\
    assertion_pass,assertion_fail_count,assertion_summary,quality_score,\
    judge_pass_fail,judge_model,model,endpoint,tp,pp,dtype,max_num_seqs,\
    attention_backend,concurrency,extra_args,safety_pass,safety_violations\n";
const ROW: &str = "O-arch,1,42.3,8,512,4096,1240.5,2048,68.2,8,2,8192,0,true,0,all-pass,\
    4.5,pass,claude,deepseek-r1,http://vllm:8000,8,1,fp8,32,triton,1,,true,0\n";

/// How long to wait for the runner's first snapshot.
///
/// A liveness bound, not a latency budget. `run_loop` builds a
/// `HostCollector` before its first tick, and on Windows the first one in a
/// process spends about 1.4s initialising the CPU counters on an idle machine
/// (later ones take about 1ms). Each test gets a fresh process under nextest,
/// so every test pays that, and more under load.
const FIRST_SNAPSHOT_BOUND: Duration = Duration::from_secs(30);

/// Wait until the runner has put its first snapshot in `ring`.
///
/// Bounded by [`FIRST_SNAPSHOT_BOUND`] and nothing else, so a test that waits
/// on later ticks can give those their own short deadline: a runner that
/// starts and then stalls still fails quickly.
async fn wait_for_first_snapshot(ring: &Mutex<SnapshotRing>) {
    use std::time::Instant;

    let deadline = Instant::now() + FIRST_SNAPSHOT_BOUND;
    while ring.lock().unwrap().is_empty() {
        assert!(
            Instant::now() <= deadline,
            "the runner produced no snapshot within {FIRST_SNAPSHOT_BOUND:?}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn runner_broadcasts_snapshots_and_bench_rows() {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "rocm-dash-runner-test-{}-{}.csv",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, HEADER).unwrap();

    let (tx, mut rx) = broadcast::channel::<Event>(64);
    let path_for_runner = path.clone();
    let _handle = tokio::spawn(async move {
        // 250ms tick — faster than 1Hz so the test doesn't stall.
        let opts = runner::RunnerOptions {
            bench_csv: Some(path_for_runner),
            ..Default::default()
        };
        let ring = Arc::new(Mutex::new(SnapshotRing::new(8)));
        let bench_ring = Arc::new(Mutex::new(BenchRing::new(8)));
        runner::run_loop(
            Some(Duration::from_millis(250)),
            tx,
            ring,
            bench_ring,
            None,
            opts,
        )
        .await;
    });

    let first = timeout(FIRST_SNAPSHOT_BOUND, rx.recv())
        .await
        .expect("snapshot timeout")
        .expect("recv");
    assert!(matches!(first, Event::Snapshot(_)));

    // No bench rows in the file yet — drain returns empty, no event.
    // Now append a row and expect a BenchmarkRowsAppended within the next tick.
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(ROW.as_bytes()).unwrap();
    }

    let mut saw_rows = false;
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < deadline && !saw_rows {
        let ev = timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("event timeout")
            .expect("recv");
        if let Event::BenchmarkRowsAppended { rows } = ev {
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].cell, "O-arch");
            assert_eq!(rows[0].run, 1);
            saw_rows = true;
        }
    }
    assert!(saw_rows, "never saw BenchmarkRowsAppended");

    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn ring_accumulates_snapshots_for_replay() {
    use std::time::Instant;

    let (tx, _rx) = broadcast::channel::<Event>(64);
    let ring = Arc::new(Mutex::new(SnapshotRing::new(4)));
    let bench_ring = Arc::new(Mutex::new(BenchRing::new(4)));
    let runner_ring = ring.clone();
    let runner_bench_ring = bench_ring.clone();
    let _handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions::default();
        runner::run_loop(
            Some(Duration::from_millis(100)),
            tx,
            runner_ring,
            runner_bench_ring,
            None,
            opts,
        )
        .await;
    });

    wait_for_first_snapshot(&ring).await;

    // Two more 100ms ticks after the first snapshot.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let n = ring.lock().unwrap().len();
        if n >= 3 {
            break;
        }
        assert!(
            Instant::now() <= deadline,
            "ring never reached 3 snapshots; len={n}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    tokio::time::sleep(Duration::from_millis(800)).await;
    let snaps = ring.lock().unwrap().snapshot();
    assert!(snaps.len() <= 4, "ring exceeded cap: {}", snaps.len());
    assert!(snaps.len() >= 3, "ring underfull: {}", snaps.len());

    for w in snaps.windows(2) {
        assert!(w[0].timestamp <= w[1].timestamp);
    }
}

#[tokio::test]
async fn bench_ring_accumulates_rows_for_replay() {
    use std::time::Instant;

    let mut path = std::env::temp_dir();
    path.push(format!(
        "rocm-dash-ring-test-{}-{}.csv",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, HEADER).unwrap();

    let (tx, _rx) = broadcast::channel::<Event>(64);
    let ring = Arc::new(Mutex::new(SnapshotRing::new(8)));
    let bench_ring = Arc::new(Mutex::new(BenchRing::new(8)));
    let runner_ring = ring.clone();
    let runner_bench_ring = bench_ring.clone();
    let path_for_runner = path.clone();
    let _handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            bench_csv: Some(path_for_runner),
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(100)),
            tx,
            runner_ring,
            runner_bench_ring,
            None,
            opts,
        )
        .await;
    });

    // Let the runner take its first tick so the tailer is initialized.
    wait_for_first_snapshot(&ring).await;

    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(ROW.as_bytes()).unwrap();
    }

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let n = bench_ring.lock().unwrap().len();
        if n >= 1 {
            break;
        }
        assert!(
            Instant::now() <= deadline,
            "bench ring never accumulated a row; len={n}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let rows = bench_ring.lock().unwrap().snapshot();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].cell, "O-arch");
    assert_eq!(rows[0].run, 1);

    let _ = std::fs::remove_file(&path);
}

/// Verify the unix socket is created with mode 0o600 (not world-accessible).
#[cfg(unix)]
#[tokio::test]
async fn socket_is_created_with_restricted_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let sock_path = dir.path().join("test.sock");
    let listen = format!("unix:{}", sock_path.display());

    let handle = tokio::spawn({
        let listen = listen.clone();
        async move {
            // Run until aborted; ignore the resulting error on abort.
            let _ =
                rocm_dash_daemon::run(&listen, rocm_dash_daemon::runner::RunnerOptions::default())
                    .await;
        }
    });

    // Poll until the socket exists *and* its mode is 0o600. Polling for
    // existence alone is racy: set_permissions runs after UnixListener::bind,
    // so the file can appear before the mode is restricted.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let mode = loop {
        if let Ok(meta) = std::fs::metadata(&sock_path) {
            let m = meta.permissions().mode() & 0o777;
            if m == 0o600 {
                break m;
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "daemon did not create socket with mode 0o600 within 5 s"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };

    handle.abort();
    // Await the handle so the task is fully cancelled and has released the
    // socket before the TempDir destructor removes the directory.
    let _ = handle.await;
    assert_eq!(mode, 0o600, "socket must not be group- or world-accessible");
}

/// Regression: a scrape warning must persist on the ticks BETWEEN scrapes.
/// The vLLM scrape runs on the slower `instance_tick` cadence, so rebuilding
/// `warnings` per tick made the header ⚠ badge appear and vanish alternately.
#[tokio::test]
async fn scrape_warning_persists_between_scrape_ticks() {
    let dir = tempfile::tempdir().unwrap();
    // A "running" managed vLLM service on a port nothing listens on: every
    // scrape fails, so the warning must be present on EVERY snapshot.
    std::fs::write(
        dir.path().join("svc.json"),
        r#"{"service_id":"svc-dead","engine":"vllm","model_ref":"m","canonical_model_id":"m",
            "host":"127.0.0.1","port":1,"endpoint_url":"http://127.0.0.1:1/v1","mode":"managed",
            "status":"running","created_at_unix_ms":1}"#,
    )
    .unwrap();

    let (tx, mut rx) = broadcast::channel::<Event>(64);
    let services_dir = dir.path().to_path_buf();
    let handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            services_dir: Some(services_dir),
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(100)),
            tx,
            Arc::new(Mutex::new(SnapshotRing::new(32))),
            Arc::new(Mutex::new(BenchRing::new(4))),
            None,
            opts,
        )
        .await;
    });

    // Collect snapshots after the first failed scrape and require an unbroken
    // run of warnings — the pre-fix behavior alternated warned/clean.
    let mut seen_warned = false;
    let mut checked = 0;
    while checked < 6 {
        let ev = timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("event timeout")
            .expect("recv");
        let Event::Snapshot(snap) = ev else { continue };
        let warned = snap.warnings.iter().any(|w| w.starts_with("vllm scrape:"));
        if !seen_warned {
            seen_warned = warned;
            continue;
        }
        assert!(
            warned,
            "vllm scrape warning dropped on a non-scrape tick: {:?}",
            snap.warnings
        );
        checked += 1;
    }

    handle.abort();
    let _ = handle.await;
}

/// A "running" managed vLLM service on a port nothing listens on: every scrape
/// of it fails.
const DEAD_VLLM_SERVICE: &str = r#"{"service_id":"svc-dead","engine":"vllm","model_ref":"m",
    "canonical_model_id":"m","host":"127.0.0.1","port":1,"endpoint_url":"http://127.0.0.1:1/v1",
    "mode":"managed","status":"running","created_at_unix_ms":1}"#;

/// The first snapshot received for which `matches` holds, within
/// [`FIRST_SNAPSHOT_BOUND`].
async fn snapshot_where(
    rx: &mut broadcast::Receiver<Event>,
    matches: impl Fn(&Snapshot) -> bool + Send + Sync,
) -> Snapshot {
    timeout(FIRST_SNAPSHOT_BOUND, async {
        loop {
            match rx.recv().await {
                Ok(Event::Snapshot(snap)) if matches(&snap) => return snap,
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => panic!("broadcast channel closed"),
            }
        }
    })
    .await
    .expect("no matching snapshot within the bound")
}

/// A scrape warning is replaced when the scrape cadence runs again, not added
/// to: however many scrapes have failed, the header carries one `vllm scrape:`
/// line. Pins the reset that sits ahead of the scrape stages in the loop.
#[tokio::test]
async fn scrape_warning_is_replaced_by_each_scrape_not_accumulated() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("svc.json"), DEAD_VLLM_SERVICE).unwrap();

    let (tx, mut rx) = broadcast::channel::<Event>(64);
    let services_dir = dir.path().to_path_buf();
    let handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            services_dir: Some(services_dir),
            instance_tick: Duration::from_millis(200),
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(100)),
            tx,
            Arc::new(Mutex::new(SnapshotRing::new(32))),
            Arc::new(Mutex::new(BenchRing::new(4))),
            None,
            opts,
        )
        .await;
    });

    let scrape_warnings = |snap: &Snapshot| {
        snap.warnings
            .iter()
            .filter(|w| w.starts_with("vllm scrape:"))
            .count()
    };
    snapshot_where(&mut rx, |snap| scrape_warnings(snap) > 0).await;
    // A scrape runs on every second tick, so these span several failed scrapes.
    for _ in 0..12 {
        let snap = snapshot_where(&mut rx, |_| true).await;
        assert_eq!(
            scrape_warnings(&snap),
            1,
            "one failing target, one warning line: {:?}",
            snap.warnings
        );
    }

    handle.abort();
    let _ = handle.await;
}

/// The header lists warnings in a fixed order: the GPU's first, then the
/// discovery sources' (Docker, the registry, Lemonade), then the scrapes'. This
/// pins GPU, then registry, then scrape.
#[tokio::test]
async fn warnings_are_listed_gpu_then_registry_then_scrape() {
    let dir = tempfile::tempdir().unwrap();
    let services_dir = dir.path().join("services");
    std::fs::create_dir(&services_dir).unwrap();
    std::fs::write(services_dir.join("svc.json"), DEAD_VLLM_SERVICE).unwrap();

    let (tx, mut rx) = broadcast::channel::<Event>(64);
    let runner_dir = services_dir.clone();
    let handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            services_dir: Some(runner_dir),
            discovery_tick: Duration::from_millis(100),
            instance_tick: Duration::from_millis(200),
            // A binary that does not exist, run without the device pre-flight:
            // detection fails the same way on every host.
            amd_smi_binary: Some("/nonexistent/amd-smi".into()),
            amd_smi_skip_device_preflight: true,
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(100)),
            tx,
            Arc::new(Mutex::new(SnapshotRing::new(32))),
            Arc::new(Mutex::new(BenchRing::new(4))),
            None,
            opts,
        )
        .await;
    });

    // The service is discovered and its scrape fails; only then break the
    // registry, which keeps what is known and so keeps the scrape failing.
    snapshot_where(&mut rx, |snap| {
        snap.warnings.iter().any(|w| w.starts_with("vllm scrape:"))
    })
    .await;
    std::fs::remove_dir_all(&services_dir).unwrap();
    std::fs::write(&services_dir, b"not a directory").unwrap();

    let snap = snapshot_where(&mut rx, |snap| {
        snap.warnings
            .iter()
            .any(|w| w.starts_with("managed registry:"))
    })
    .await;
    let position = |prefix: &str| {
        snap.warnings
            .iter()
            .position(|w| w.starts_with(prefix))
            .unwrap_or_else(|| panic!("no `{prefix}` warning in {:?}", snap.warnings))
    };
    let (gpu, registry, scrape) = (
        position("amd-smi unavailable"),
        position("managed registry:"),
        position("vllm scrape:"),
    );
    assert!(
        gpu < registry && registry < scrape,
        "expected GPU, registry, scrape in that order: {:?}",
        snap.warnings
    );

    handle.abort();
    let _ = handle.await;
}

/// Regression: a slow `amd-smi` startup must NOT delay managed-service discovery.
///
/// GPU detection (`amd-smi version` + the first `system_info()`) can take ~15s on
/// real hardware. It used to run inline before the loop started, so the very
/// first managed-service discovery + snapshot were blocked behind it and an
/// already-running model appeared in the dashboard ~15-20s late (while
/// `rocm services` already listed it). Detection now runs off the critical path,
/// so a `ready` service surfaces on the first discovery tick while GPU detection
/// is still in flight.
///
/// This asserts on ORDERING rather than wall-clock timing (delivery to an
/// in-process subscriber can be starved while the fake subprocess runs, which
/// would make a pure "arrived within Ns" check flaky): the instance MUST appear
/// in a snapshot whose `gpu_system_info` is still `None`. Post-fix that window
/// exists (many ~100ms ticks before the 4s fake detection lands). Pre-fix it
/// cannot: the loop only starts ticking after detection completes, so the very
/// first snapshot carrying the instance already has `gpu_system_info == Some`.
///
/// The fake `amd-smi` is forced through the real detection path via
/// `amd_smi_skip_device_preflight` (see `RunnerOptions`): otherwise the GPU-device
/// pre-flight short-circuits to "no GPU" on GPU-less CI, the fake never runs,
/// and the assertion passes vacuously even with the fix reverted. The surfaced
/// snapshot must also carry NO "amd-smi unavailable" warning — detection is
/// still in flight there, so flashing that alarm would be a false alarm the
/// header ⚠ badge should never show.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slow_gpu_detection_does_not_delay_service_discovery() {
    use rocm_core::fake_executable::write_fake_executable;

    let dir = tempfile::tempdir().unwrap();

    // A fake amd-smi that is deliberately slow: whatever the subcommand, sleep
    // well past the discovery deadline, then emit trivially-valid JSON so both
    // `version` and the `system_info` `--json` calls "succeed".
    let fake = dir.path().join("amd-smi-slow");
    write_fake_executable(&fake, "#!/bin/sh\nsleep 4\necho '{}'\n").unwrap();

    // A ready managed vLLM service on disk — the authority `rocm services` reads.
    std::fs::write(
        dir.path().join("svc.json"),
        r#"{"service_id":"vllm-ready-fast","engine":"vllm","model_ref":"m","canonical_model_id":"m",
            "host":"127.0.0.1","port":11435,"endpoint_url":"http://127.0.0.1:11435/v1",
            "mode":"managed","status":"ready","created_at_unix_ms":1}"#,
    )
    .unwrap();

    // Roomy channel so buffered early snapshots are never dropped (Lagged) even
    // if the subscriber is briefly starved while the fake subprocess runs.
    let (tx, mut rx) = broadcast::channel::<Event>(512);
    let services_dir = dir.path().to_path_buf();
    let fake_bin = fake.into_os_string();
    let handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            services_dir: Some(services_dir),
            amd_smi_binary: Some(fake_bin),
            // Drive the fake through the real detection path on GPU-less CI:
            // without this the GPU-device pre-flight would short-circuit before
            // the fake runs, making the ordering assertion vacuous.
            amd_smi_skip_device_preflight: true,
            disable_vllm_metrics: true,
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(100)),
            tx,
            Arc::new(Mutex::new(SnapshotRing::new(512))),
            Arc::new(Mutex::new(BenchRing::new(4))),
            None,
            opts,
        )
        .await;
    });

    // Walk snapshots in order. The FIRST snapshot that carries the instance
    // decides: post-fix it has no GPU info yet (pass); pre-fix it already has
    // GPU info because detection ran to completion before the loop started.
    // The generous timeout covers detection + any subscriber starvation.
    let mut surfaced_before_gpu = None;
    let mut surfaced_without_unavailable_warning = None;
    let overall = Duration::from_secs(15);
    loop {
        let ev = match timeout(overall, rx.recv()).await {
            Ok(Ok(ev)) => ev,
            Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
            Ok(Err(broadcast::error::RecvError::Closed)) => break,
            Err(_) => break,
        };
        if let Event::Snapshot(snap) = ev
            && snap
                .instances
                .iter()
                .any(|i| i.container_id == "vllm-ready-fast")
        {
            surfaced_before_gpu = Some(snap.gpu_system_info.is_none());
            surfaced_without_unavailable_warning = Some(
                !snap
                    .warnings
                    .iter()
                    .any(|w| w.contains("amd-smi unavailable")),
            );
            break;
        }
    }

    handle.abort();
    let _ = handle.await;

    match surfaced_before_gpu {
        Some(true) => {} // instance surfaced while GPU detection was still in flight
        Some(false) => panic!(
            "managed service only surfaced after GPU detection completed \
             (the ~15-20s dashboard startup lag regressed)"
        ),
        None => panic!("ready managed service never surfaced in a snapshot"),
    }

    // Detection is still in flight in that first snapshot, so the honest state
    // is "GPU pending", never "amd-smi unavailable". Flashing the unavailable
    // warning here would be a false alarm on healthy hardware.
    assert_eq!(
        surfaced_without_unavailable_warning,
        Some(true),
        "managed service surfaced with a premature `amd-smi unavailable` warning \
         while detection was still in flight"
    );
}

/// `amd_smi_gpu_reachable: true` (the rocm-core verdict — KFD/DRM on Linux,
/// ROCDXG bridge on WSL) is a plumbing-presence signal, not proof that amd-smi
/// can actually enumerate a supported GPU. On WSL, ROCDXG can report ready on
/// an APU/GPU model ROCm does not support at all, so `amd-smi version` still
/// fails. That contradiction must produce a warning that says so, distinct
/// from the bare-metal "device inaccessible" message — the generic message
/// would flatly contradict what `examine` just told the same user (ready).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_reachable_but_amd_smi_failing_warns_of_the_contradiction_not_inaccessibility() {
    use rocm_core::fake_executable::write_fake_executable;

    let dir = tempfile::tempdir().unwrap();

    // Fails immediately, mirroring a real amd-smi's "Drivers not loaded" exit on
    // a WSL host whose GPU ROCDXG can reach but ROCm does not support.
    let fake = dir.path().join("amd-smi-broken");
    write_fake_executable(&fake, "#!/bin/sh\nexit 1\n").unwrap();

    let (tx, mut rx) = broadcast::channel::<Event>(512);
    let fake_bin = fake.into_os_string();
    let handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            amd_smi_binary: Some(fake_bin),
            // Force the fake through the real detection path, mirroring how
            // `apps/rocm` threads `rocm_core::has_usable_amd_gpu()` through:
            // `amd_smi_gpu_reachable: true` alone satisfies the real pre-flight.
            amd_smi_skip_device_preflight: false,
            amd_smi_gpu_reachable: true,
            disable_vllm_metrics: true,
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(50)),
            tx,
            Arc::new(Mutex::new(SnapshotRing::new(512))),
            Arc::new(Mutex::new(BenchRing::new(4))),
            None,
            opts,
        )
        .await;
    });

    // One outer deadline for the whole wait, not a per-message timeout: the
    // runner broadcasts a snapshot every 50ms, so a timeout re-armed on each
    // `rx.recv()` can never elapse while a matching snapshot never arrives,
    // which would hang this regression guard forever instead of failing red.
    let overall = Duration::from_secs(10);
    let mut found = None;
    let _ = timeout(overall, async {
        loop {
            match rx.recv().await {
                Ok(Event::Snapshot(snap)) if !snap.warnings.is_empty() => {
                    found = Some(snap.warnings);
                    break;
                }
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    })
    .await;

    handle.abort();
    let _ = handle.await;

    let warnings = found.expect("a warning-carrying snapshot must arrive within 10s");
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("is missing, unresolvable, or failed to run")
                && w.contains("detected by other means")),
        "expected the reachable-but-failing contradiction message, got: {warnings:?}"
    );
    assert!(
        !warnings.iter().any(|w| w
            == "amd-smi unavailable (not installed, unresolvable, or the GPU device is \
                inaccessible)"),
        "must not fall back to the bare-metal inaccessible message when reachability was asserted: {warnings:?}"
    );
}

/// The production wiring (`apps/rocm/src/dash.rs` threading
/// `is_wsl_host() && rocm_core::has_usable_amd_gpu()` into
/// `RunnerOptions.amd_smi_gpu_reachable`) is only exercised through
/// `AmdSmiCollector::detect_with_binary`'s real device pre-flight —
/// `amd_smi_skip_device_preflight: false` here, unlike the tests above.
/// Without this, the `gpu_reachable` OR-branch in `preflight_passes` could be
/// reverted and nothing would fail (the branch is a symmetric OR, so swapping
/// its two `bool` arguments is behaviour-preserving and not something an
/// integration test at this layer can catch either way).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_reachable_without_kfd_lets_amd_smi_run_through_the_real_preflight() {
    use rocm_core::fake_executable::write_fake_executable;

    if std::fs::OpenOptions::new()
        .read(true)
        .open("/dev/kfd")
        .is_ok()
    {
        eprintln!(
            "skipping: this test requires no accessible /dev/kfd, so it exercises the \
             reachability OR-branch rather than the device-node one"
        );
        return;
    }

    let dir = tempfile::tempdir().unwrap();

    // Succeeds on every subcommand `version`/`metric --json`/`static --json`/
    // `topology --json` all get called; only `metric` needs a real payload.
    let fake = dir.path().join("amd-smi-ok");
    write_fake_executable(&fake,
        "#!/bin/sh\ncase \"$1\" in\n  metric) echo '{\"gpu_data\":[{\"gpu\":0}]}' ;;\n  *) echo '{}' ;;\nesac\n",
    )
    .unwrap();

    let (tx, mut rx) = broadcast::channel::<Event>(512);
    let fake_bin = fake.into_os_string();
    let handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            amd_smi_binary: Some(fake_bin),
            amd_smi_skip_device_preflight: false,
            amd_smi_gpu_reachable: true,
            disable_vllm_metrics: true,
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(50)),
            tx,
            Arc::new(Mutex::new(SnapshotRing::new(512))),
            Arc::new(Mutex::new(BenchRing::new(4))),
            None,
            opts,
        )
        .await;
    });

    // See the comment on the same shape above: an outer deadline, not a
    // per-message timeout, so a reverted preflight (never emitting a
    // non-empty `gpus`) fails red at 10s instead of hanging forever.
    let overall = Duration::from_secs(10);
    let mut found = false;
    let _ = timeout(overall, async {
        loop {
            match rx.recv().await {
                Ok(Event::Snapshot(snap)) if !snap.gpus.is_empty() => {
                    found = true;
                    break;
                }
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    })
    .await;

    handle.abort();
    let _ = handle.await;

    assert!(
        found,
        "gpu_reachable: true must let the real device pre-flight pass and the fake amd-smi \
         produce telemetry within 10s, even with no accessible /dev/kfd on this host"
    );
}

/// Sibling of the above with `amd_smi_gpu_reachable: false`: pins the negative
/// direction (reachability false must not let the fake `amd-smi` run without
/// an accessible `/dev/kfd`). Relies on this test host having no accessible
/// `/dev/kfd` (true in CI and on this WSL host, which is the whole premise of
/// the WSL amd-smi detection this PR adds) — on a dev machine with a real,
/// readable GPU device this precondition doesn't hold, so the test skips
/// itself instead of failing red.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_unreachable_without_kfd_never_runs_amd_smi() {
    use rocm_core::fake_executable::write_fake_executable;

    if std::fs::OpenOptions::new()
        .read(true)
        .open("/dev/kfd")
        .is_ok()
    {
        eprintln!("skipping: this test requires no accessible /dev/kfd, but this host has one");
        return;
    }

    let dir = tempfile::tempdir().unwrap();

    // Same fake as above: if this ran, it would prove telemetry, but the
    // pre-flight must reject it first since neither OR-condition holds.
    let fake = dir.path().join("amd-smi-ok");
    write_fake_executable(&fake,
        "#!/bin/sh\ncase \"$1\" in\n  metric) echo '{\"gpu_data\":[{\"gpu\":0}]}' ;;\n  *) echo '{}' ;;\nesac\n",
    )
    .unwrap();

    let (tx, mut rx) = broadcast::channel::<Event>(512);
    let fake_bin = fake.into_os_string();
    let handle = tokio::spawn(async move {
        let opts = runner::RunnerOptions {
            amd_smi_binary: Some(fake_bin),
            amd_smi_skip_device_preflight: false,
            amd_smi_gpu_reachable: false,
            disable_vllm_metrics: true,
            ..Default::default()
        };
        runner::run_loop(
            Some(Duration::from_millis(50)),
            tx,
            Arc::new(Mutex::new(SnapshotRing::new(512))),
            Arc::new(Mutex::new(BenchRing::new(4))),
            None,
            opts,
        )
        .await;
    });

    // One outer deadline for the whole wait, not a per-message timeout: see
    // the comment on the same shape above these siblings.
    let overall = Duration::from_secs(10);
    let mut snapshots_seen = 0;
    let _ = timeout(overall, async {
        loop {
            match rx.recv().await {
                Ok(Event::Snapshot(snap)) => {
                    assert!(
                        snap.gpus.is_empty(),
                        "amd-smi must never run when neither gpu_reachable nor a readable \
                         /dev/kfd hold"
                    );
                    snapshots_seen += 1;
                    if snapshots_seen >= 5 {
                        break;
                    }
                }
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    })
    .await;

    handle.abort();
    let _ = handle.await;

    assert!(
        snapshots_seen >= 5,
        "expected at least 5 snapshot ticks within 10s"
    );
}
