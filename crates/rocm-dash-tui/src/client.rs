// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! NDJSON client task. Owns the connection, handshakes, reads events, and
//! forwards everything (including connect/disconnect transitions) to the app loop
//! via an mpsc channel.

// On Windows there's no `rocmdashd` unix socket to connect to, so the
// `#[cfg(windows)]` arm builds snapshots in-process instead (see
// `connect_and_run`); the unix-socket imports below are only used on unix,
// so silence the resulting unused-import noise there.
#![cfg_attr(windows, allow(unused_imports))]

use std::path::PathBuf;

use anyhow::{Context, anyhow};
use rocm_dash_core::metrics::Snapshot;
use rocm_dash_core::protocol::{Command, Event, PROTOCOL_VERSION};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::sync::mpsc::UnboundedSender;
use tracing::{info, warn};

use crate::reconnect::Backoff;
use crate::transport::{read_line, write_line};

/// Messages the client task posts to the app loop.
#[derive(Debug, Clone)]
pub enum ClientMsg {
    Connecting,
    Connected {
        host: String,
        daemon_version: String,
    },
    Disconnected {
        reason: String,
    },
    Event(Box<Event>),
    /// Windows in-process synthetic tick (`#[cfg(windows)] connect_and_run`):
    /// host/GPU metrics sourced from local collectors, not a real daemon.
    /// Deliberately NOT `Event(Snapshot)` — that path treats `instances` as
    /// authoritative truth and latches `has_received_snapshot` forever, but
    /// this snapshot's `instances` is always an empty stand-in (Windows has
    /// no instance registry daemon yet). `AppState::push_host_gpu_snapshot`
    /// leaves `instances` alone; they arrive as `ManagedInstances`.
    HostGpuSnapshot(Box<Snapshot>),
    /// Windows only: the managed services the registry poller
    /// (`event_loop::spawn_managed_registry_poller`) last read, off the UI
    /// thread. Replaces `AppState::instances` — see
    /// `AppState::set_managed_instances`.
    ManagedInstances(Vec<rocm_dash_core::metrics::Instance>),
    /// Replay-only: the scrubber jumped backward. The TUI must wipe any
    /// state derived from past events before the burst-emitted events for
    /// the new playhead position arrive.
    ReplaySeek,
    /// Replay-only: current playhead and total recording length in seconds.
    /// Drives the `M:SS / M:SS` header readout.
    ReplayPosition {
        elapsed_s: u64,
        total_s: u64,
    },
    /// A piece of the in-flight chat reply, posted as the model generates it
    /// (TUI-internal — NOT a `core::protocol::Event`).
    ///
    /// Rides the same channel as [`ClientMsg::ChatReply`] so the two cannot
    /// arrive out of order: every delta for a request is delivered before the
    /// reply that finalises it.
    ChatDelta {
        text: String,
    },
    /// Chat agent finished a reply (TUI-internal — NOT a `core::protocol::Event`).
    ///
    /// `text` is the WHOLE reply, not the last piece of it: it arrives after
    /// any [`ClientMsg::ChatDelta`] for the same request and replaces what
    /// they accumulated, so the transcript ends up holding the annotated
    /// final answer whether or not the backend streamed.
    ChatReply {
        text: String,
    },
    /// Chat agent failed; rendered as an `Error`-role turn (never a panic).
    ChatError {
        message: String,
    },
    /// Result of an executor-backed read-only slash command (`/model`,
    /// `/daemon`). Appended as a plain chat turn; decoupled from the agent
    /// in-flight state machine so it never touches `chat_sending`.
    SlashToolReply {
        text: String,
    },
    /// Result of an in-TUI local-engine detect: `Some` base_url+model when an
    /// endpoint was reachable and queried, `None` when nothing was found.
    ChatDetectResult {
        offer: Option<crate::llm::LlmConfig>,
    },
    /// Whether the chat endpoint answered when asked for its served models.
    ///
    /// `base_url` names which endpoint was asked and `epoch` which question it
    /// answers: the chat can be pointed somewhere else, or switched to another
    /// provider, while the request is in flight, and an answer about what it
    /// moved on from must not be applied to what replaced it.
    ChatEndpointProbe {
        base_url: String,
        epoch: u64,
        alive: bool,
    },
    /// A mutating tool surfaced an approval request (Phase 4). Posted by the
    /// mutating rig tool (or the slash-tool path) when `execute()` returns
    /// `ApprovalRequired`; the app event loop opens the approval modal. The tool
    /// itself does NOT execute — execution waits for the operator's Approve.
    ChatApprovalRequired {
        intent: crate::tool_exec::ApprovalIntent,
    },
    /// Result of an *approved* mutating action (Phase 4). Posted off-thread after
    /// `execute_approved` runs; the app appends a concise result turn and fires
    /// exactly one automatic follow-up agent turn.
    ChatApprovalResult {
        text: String,
    },
    /// Result of a `/plan` natural-language plan (Phase 7). Posted off-thread
    /// after the read-only `natural_language_plan` tool returns: `text` is the
    /// rendered plan (the review) and `action` is the structured next action (if
    /// any). The app renders the review and, for a complete mutating action that is
    /// not provider-assisted, hands its argv to the Phase-4 approval modal.
    PlanReady {
        text: String,
        action: Option<crate::app::PlannedAction>,
    },
}

pub fn spawn(connect: String, tx: UnboundedSender<ClientMsg>) {
    tokio::spawn(async move {
        let mut backoff = Backoff::default();
        loop {
            let _ = tx.send(ClientMsg::Connecting);
            match connect_and_run(&connect, tx.clone()).await {
                Ok(()) => {
                    let _ = tx.send(ClientMsg::Disconnected {
                        reason: "closed".into(),
                    });
                    backoff = Backoff::default();
                }
                Err(e) => {
                    let _ = tx.send(ClientMsg::Disconnected {
                        reason: e.to_string(),
                    });
                }
            }
            let delay = backoff.next_delay();
            tokio::time::sleep(delay).await;
        }
    });
}

#[cfg(unix)]
async fn connect_and_run(connect: &str, tx: UnboundedSender<ClientMsg>) -> anyhow::Result<()> {
    use tokio::net::UnixStream;

    let (scheme, target) = connect
        .split_once(':')
        .ok_or_else(|| anyhow!("connect must be `unix:/path/to.sock`"))?;
    if scheme != "unix" {
        return Err(anyhow!(
            "only unix sockets supported in scaffold (got `{scheme}`)"
        ));
    }
    let stream = UnixStream::connect(PathBuf::from(target))
        .await
        .with_context(|| format!("connecting unix:{target}"))?;

    let (rd, mut wr) = stream.into_split();
    let mut rd = BufReader::new(rd);

    let welcome: Option<Event> = read_line(&mut rd).await?;
    let (host, daemon_version) = match welcome {
        Some(Event::Welcome {
            protocol_version,
            daemon_version,
            host,
        }) => {
            if protocol_version != PROTOCOL_VERSION {
                warn!(
                    daemon = protocol_version,
                    client = PROTOCOL_VERSION,
                    "protocol version mismatch (continuing)"
                );
            }
            (host, daemon_version)
        }
        Some(other) => return Err(anyhow!("expected Welcome, got {other:?}")),
        None => return Err(anyhow!("connection closed before Welcome")),
    };

    // dash-56 and dash-58 (`dash_steps.rs`) count this line, with its
    // `rocm_dash_tui::client` target, in the client log to tell a reconnection
    // from the connection a dashboard already had; keep them in step.
    info!(host = %host, version = %daemon_version, "connected");
    let _ = tx.send(ClientMsg::Connected {
        host: host.clone(),
        daemon_version: daemon_version.clone(),
    });

    let hello = Command::Hello {
        protocol_version: PROTOCOL_VERSION,
        client: format!("rocmdash/{}", env!("ROCM_CLI_VERSION_NUMBER")),
        token: None,
    };
    write_line(&mut wr, &hello).await?;
    write_line(&mut wr, &Command::Subscribe).await?;
    wr.flush().await?;

    loop {
        let ev: Option<Event> = read_line(&mut rd).await?;
        let Some(ev) = ev else { break };
        let is_bye = matches!(ev, Event::Bye);
        if tx.send(ClientMsg::Event(Box::new(ev))).is_err() {
            break;
        }
        if is_bye {
            break;
        }
    }
    Ok(())
}

/// Maps one tick's host metrics and the GPU collector's result onto the
/// `Snapshot` sent to the app. A failed GPU query degrades to an empty GPU
/// list plus a warning rather than dropping the tick, so CPU/memory keep
/// updating. Pure (and not `cfg(windows)`) so the error path is unit-tested on
/// every host.
#[cfg_attr(not(windows), allow(dead_code))] // only the windows arm calls it; unit-tested everywhere
fn build_host_gpu_snapshot(
    host: rocm_dash_core::metrics::SystemMetrics,
    gpu: std::io::Result<(
        Vec<rocm_dash_core::metrics::GpuMetrics>,
        rocm_dash_core::metrics::GpuSystemInfo,
        Vec<String>,
    )>,
    timestamp: chrono::DateTime<chrono::Utc>,
) -> Snapshot {
    let (gpus, gpu_system_info, warnings) = match gpu {
        Ok(v) => v,
        Err(e) => {
            warn!(error = %e, "windows GPU perf-counter query failed");
            (
                Vec::new(),
                rocm_dash_core::metrics::GpuSystemInfo::default(),
                vec![format!("windows GPU perf-counter query failed: {e}")],
            )
        }
    };
    Snapshot {
        timestamp,
        host,
        gpus,
        gpu_system_info: Some(gpu_system_info),
        instances: Vec::new(),
        warnings,
    }
}

/// Windows has no rocmdashd socket yet, so this builds `Snapshot`s in-process
/// instead of connecting anywhere: `HostCollector` (already cross-platform)
/// for CPU/memory, `WinPerfCollector` (OS perf counters, no AMD tool needed)
/// for GPU. Sends `Connected` like the unix arm, but then a stream of
/// `ClientMsg::HostGpuSnapshot` rather than `Event::Snapshot`; instances come
/// from the managed-service registry poller, not from here (see
/// `ClientMsg::ManagedInstances`).
#[cfg(windows)]
async fn connect_and_run(connect: &str, tx: UnboundedSender<ClientMsg>) -> anyhow::Result<()> {
    use rocm_dash_collectors::host::HostCollector;
    use rocm_dash_collectors::winperf::WinPerfCollector;
    info!(
        connect,
        "windows: collecting metrics in-process (no daemon socket)"
    );
    let _ = tx.send(ClientMsg::Connected {
        host: "localhost".into(),
        daemon_version: crate::app::ConnState::in_process_version(env!("ROCM_CLI_VERSION_NUMBER")),
    });

    let mut host = HostCollector::new();
    let gpu = WinPerfCollector::new();
    // Mirrors the daemon's `gpu_tick` cadence (rocm_dash_daemon::runner::RunnerOptions::default()).
    let mut ticker = tokio::time::interval(std::time::Duration::from_secs(1));
    // A slow powershell/ADLX tick (see `WinPerfCollector::snapshot`) must not
    // queue up a burst of catch-up ticks once it returns; matches
    // `rocm-dash-daemon/src/runner.rs`'s existing explicit choice.
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        ticker.tick().await;
        let snapshot =
            build_host_gpu_snapshot(host.tick(), gpu.snapshot().await, chrono::Utc::now());
        if tx
            .send(ClientMsg::HostGpuSnapshot(Box::new(snapshot)))
            .is_err()
        {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_dash_core::metrics::{GpuMetrics, GpuSystemInfo, SystemMetrics};

    fn host() -> SystemMetrics {
        SystemMetrics {
            cpu_overall_pct: 12.5,
            ..Default::default()
        }
    }

    #[test]
    fn gpu_success_is_passed_through() {
        let gpu = GpuMetrics {
            device_id: "GPU0".into(),
            ..Default::default()
        };
        let snap = build_host_gpu_snapshot(
            host(),
            Ok((vec![gpu], GpuSystemInfo::default(), vec!["w".into()])),
            chrono::Utc::now(),
        );
        assert_eq!(snap.gpus.len(), 1);
        assert_eq!(snap.gpus[0].device_id, "GPU0");
        assert_eq!(snap.warnings, vec!["w".to_string()]);
        assert!(snap.gpu_system_info.is_some());
    }

    #[test]
    fn gpu_error_keeps_host_metrics_and_adds_warning() {
        let snap = build_host_gpu_snapshot(
            host(),
            Err(std::io::Error::other(
                "powershell Get-Counter query timed out",
            )),
            chrono::Utc::now(),
        );
        assert!(snap.gpus.is_empty());
        assert!((snap.host.cpu_overall_pct - 12.5).abs() < f32::EPSILON);
        assert_eq!(
            snap.warnings,
            vec![
                "windows GPU perf-counter query failed: powershell Get-Counter query timed out"
                    .to_string()
            ]
        );
        assert!(snap.instances.is_empty());
    }
}
