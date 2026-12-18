// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Serving through the Lemonade router (`lemond`): spawn the server, select a
//! GPU llama.cpp backend, load the model by its router name and verify it.
//!
//! The orchestration lives behind [`RouterSteps`] so the state it persists and
//! the way it fails can be tested without a real `lemond`. Production uses
//! [`LemondRouterSteps`]. There is deliberately no direct-server step here: any
//! failure is returned to the caller as an error and the server is stopped. The
//! engine state is then marked `failed`, except for a model load or
//! verification failure: that is tagged [`RouterLoadFailure`] and does not write
//! `failed`, so the caller can decide, on Linux, whether the selected GPU
//! backend can serve the model directly instead and own the final state. A
//! state file that is empty, torn or not a JSON object refuses the `failed`
//! mark like any other merge and is left as it was.
//!
//! The server is stopped with the bounded `terminate_pid` in `state`. A verification probe
//! that could not reach the endpoint is not a load failure. The `ready` state publishes the
//! ROCm version of the serving backend (`backend_alignment::backend_rocm_version`).

use anyhow::{Context, Result, anyhow};
use serde_json::json;
use std::path::Path;
use std::time::Duration;

use crate::install::LemonadeRuntime;
use crate::process::{LemonadeProcessEnvironment, LemondChild, LemondExitStatus};
use crate::runtime_dir::ParentRuntimeEnvironment;
use crate::{LLAMACPP_RECIPE, ServeHttpRequest};

/// Marks a router model-load or load-verification failure (as opposed to a
/// server that never became ready, a failed backend selection, or a server that
/// exited later). Only these are eligible for the direct-serving fallback.
#[derive(Debug)]
pub(crate) struct RouterLoadFailure(pub(crate) String);

impl std::fmt::Display for RouterLoadFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Whether `error` came from the router failing to load or verify the model.
pub(crate) fn is_router_load_failure(error: &anyhow::Error) -> bool {
    error.downcast_ref::<RouterLoadFailure>().is_some()
}

/// The side-effecting steps of a router serve.
pub(crate) trait RouterSteps {
    fn runtime(&self) -> &LemonadeRuntime;
    /// Start `lemond` and return its PID.
    fn spawn_server(&mut self) -> Result<u32>;
    fn wait_ready(&mut self) -> Result<()>;
    /// Select (and install if needed) the GPU llama.cpp backend; returns its name.
    fn select_backend(&mut self) -> Result<String>;
    fn load_model(&mut self, router_model_ref: &str, backend: &str) -> Result<()>;
    /// Whether the endpoint reports the model loaded on `backend`. `Err` means the
    /// question could not be asked (transport failure, timeout), which is not the
    /// same as the endpoint answering that it is not loaded.
    fn model_loaded(&mut self, router_model_ref: &str, backend: &str) -> Result<bool>;
    /// Whether a chat completion succeeds; `Err` as for [`Self::model_loaded`].
    fn chat_smoke(&mut self, router_model_ref: &str) -> Result<bool>;
    /// Kill and reap the spawned server.
    fn stop_server(&mut self);
    fn server_start_ticks(&self, pid: u32) -> Option<u64>;
    /// Block until the server exits.
    fn wait_server(&mut self) -> Result<LemondExitStatus>;
}

/// Serve `router_model_ref` through the router. `request.model_ref` keeps the
/// text the user asked for; every router call uses the normalized name.
pub(crate) fn serve_router<S: RouterSteps>(
    request: &ServeHttpRequest,
    steps: &mut S,
    router_model_ref: &str,
) -> Result<()> {
    let server_pid = steps.spawn_server()?;
    // Every step after the spawn is inside this one fallible block, so a failure
    // anywhere in it (state writes included) stops the server, which has no `Drop`
    // and would otherwise keep running. The state is then marked `failed`, except
    // after a load failure, which leaves it to the fallback (below). When the
    // state file is itself unusable (empty, torn or not a JSON object), that mark
    // is refused like any merge and the file is left as it was.
    let outcome = (|| -> Result<()> {
        crate::state::write_running_state_for_model(
            request,
            steps.runtime(),
            std::process::id(),
            Some(server_pid),
            "running",
            router_model_ref,
        )?;
        steps
            .wait_ready()
            .context("Lemonade server did not become ready")?;
        // Not "failed to select ...": `select_backend` now also test-runs what it
        // picked, so the common failure here is a backend that *was* selected and
        // then would not run. Naming the step rather than its first half keeps the
        // top line true for both, and the inner error says which one it was.
        let backend = steps
            .select_backend()
            .context("could not settle on a Lemonade llama.cpp backend to serve with")?;
        // A load failure is tagged `RouterLoadFailure`, which is what lets
        // `with_direct_fallback` serve a registered model directly on Linux. The
        // router's own error is kept and returned when no direct route is open.
        steps
            .load_model(router_model_ref, &backend)
            .map_err(|error| {
                error.context(RouterLoadFailure(format!(
                    "failed to load {} with Lemonade {LLAMACPP_RECIPE}:{backend}",
                    request.model_ref
                )))
            })?;
        // Only an answer counts as "not loaded". A probe that could not ask (a
        // slow or briefly unreachable endpoint) is a plain failure: it is not a
        // `RouterLoadFailure`, so it does not trigger the direct fallback, whose
        // download can be several gigabytes, on the strength of a blip.
        let verified = steps
            .model_loaded(router_model_ref, &backend)
            .context("failed to ask Lemonade whether the model is loaded")?
            && steps
                .chat_smoke(router_model_ref)
                .context("failed to run the Lemonade chat smoke test")?;
        if !verified {
            return Err(anyhow!(
                "Lemonade load completed but the endpoint did not report a {LLAMACPP_RECIPE}:{backend}-loaded model"
            )
            .context(RouterLoadFailure(format!(
                "failed to verify {} with Lemonade {LLAMACPP_RECIPE}:{backend}",
                request.model_ref
            ))));
        }
        crate::state::merge_json_state(
            &request.state_path,
            &json!({
                "status": "ready",
                "server_pid": server_pid,
                // Identity token for the server PID, captured while the child is alive.
                "server_start_ticks": steps.server_start_ticks(server_pid),
                "backend_state": "ready",
                "backend_requested": backend,
                (rocm_core::BACKEND_ROCM_VERSION_STATE_KEY): crate::backend_alignment::backend_rocm_version(
                    &steps.runtime().manifest,
                    &backend,
                ),
                "load_response": {
                    "status": "loaded",
                    "method": "lemonade-cli",
                    "model_name": router_model_ref,
                    "llamacpp_backend": backend
                },
            }),
        )?;
        // Only now is it true that Lemonade is serving on this backend: the load
        // and its verification passed and the `ready` state is written. Announcing
        // earlier would claim it for a load that fails, for a ready write that
        // fails (the server is then stopped), and again on the fallback.
        crate::device_policy::announce_non_rocm_backend(&backend, request.log_path.as_deref());
        Ok(())
    })();
    if let Err(error) = outcome {
        steps.stop_server();
        // A load or verification failure may still be served directly, so the
        // fallback decides the final state: it sets `starting` when it runs and
        // `failed` when it does not (see `with_direct_fallback`). Marking `failed`
        // here would let a reader in the gap lock the record at `failed`.
        if !is_router_load_failure(&error) {
            let _ = crate::state::mark_json_status(&request.state_path, "failed");
        }
        return Err(error);
    }
    let status = match steps.wait_server() {
        Ok(status) => status,
        Err(error) => {
            steps.stop_server();
            let _ = crate::state::mark_json_status(&request.state_path, "failed");
            return Err(error);
        }
    };
    crate::state::mark_json_status(
        &request.state_path,
        if status.success() {
            "stopped"
        } else {
            "failed"
        },
    )?;
    if status.success() {
        Ok(())
    } else {
        anyhow::bail!("Lemonade server exited with status {status}")
    }
}

/// The real `lemond` and `lemonade` CLI behind [`RouterSteps`].
pub(crate) struct LemondRouterSteps<'a> {
    pub(crate) runtime: LemonadeRuntime,
    pub(crate) request: &'a ServeHttpRequest,
    pub(crate) process_env: &'a LemonadeProcessEnvironment,
    pub(crate) log_path: Option<&'a Path>,
    /// The environment the child processes inherit from; tests confine it.
    pub(crate) parent: ParentRuntimeEnvironment,
    pub(crate) child: Option<LemondChild>,
}

impl RouterSteps for LemondRouterSteps<'_> {
    fn runtime(&self) -> &LemonadeRuntime {
        &self.runtime
    }

    fn spawn_server(&mut self) -> Result<u32> {
        let child = crate::process::spawn_lemond_with_parent(
            &self.runtime.manifest,
            &self.request.host,
            self.request.port,
            self.log_path,
            self.process_env,
            &self.parent,
            crate::process::LogMode::Fresh,
        )?;
        let pid = child.id();
        self.child = Some(child);
        Ok(pid)
    }

    fn wait_ready(&mut self) -> Result<()> {
        // The child this spawned, so a `lemond` that died at the first
        // instruction ends the wait at once instead of after its full timeout.
        // `None` cannot happen on this path (`spawn_server` runs first and
        // stores it), and reports the server as running rather than inventing
        // an exit nobody observed.
        let child = &mut self.child;
        crate::process::wait_for_lemonade_cli_status_with_parent(
            &self.runtime.manifest,
            &self.request.host,
            self.request.port,
            Duration::from_secs(30),
            self.log_path,
            self.process_env,
            &self.parent,
            &mut || {
                child
                    .as_mut()
                    .map_or(crate::process::ServerProcess::Running, LemondChild::state)
            },
        )
    }

    fn select_backend(&mut self) -> Result<String> {
        let backend = crate::llamacpp_backend::ensure_best_llamacpp_backend_with_parent(
            &mut self.runtime.manifest,
            &self.request.host,
            self.request.port,
            self.process_env,
            false,
            &self.parent,
        )?;
        // Here rather than before the router serve started, because here is
        // where the answer exists. `ensure_best_llamacpp_backend_with_parent`
        // asks `lemond` which backends this host supports, installs the best
        // one if it is not there, and writes its name over
        // `manifest.backend_name` -- so the backend `load_model` is about to
        // use is not necessarily the one the manifest arrived with. Test-running
        // the arriving one would have proved a binary nothing is going to start
        // and left the one that is unchecked (ROCMAI-545).
        //
        // `lemond` is up at this point, unlike at the install's own test run,
        // which stops it first. That is not a conflict: neither `--version` nor
        // `--list-devices` loads a model or takes the GPU, and no model has
        // been loaded yet -- `load_model` is the next step.
        // Not augmented with the backend binary's own directory: this route
        // serves through `lemond`, which resolves its own backend's library
        // needs, so the probe should see the same environment `lemond` does
        // rather than the direct route's own launch-time addition.
        crate::record_backend_test_run(
            self.request,
            &self.runtime.manifest,
            self.process_env,
            &self.parent,
            false,
        )?;
        Ok(backend)
    }

    fn load_model(&mut self, router_model_ref: &str, backend: &str) -> Result<()> {
        // Where Lemonade has no memory to size the context from, it picks 4096
        // tokens, which is less than the assistant's own prompt; see
        // `context_size`. On every other host this is the request's own recipe.
        let recipe = crate::context_size::recipe_for_load(self.request, router_model_ref);
        crate::process::run_lemonade_model_load_with_parent(
            &self.runtime.manifest,
            &self.request.host,
            self.request.port,
            router_model_ref,
            backend,
            recipe.as_ref(),
            self.log_path,
            self.process_env,
            &self.parent,
        )
    }

    fn model_loaded(&mut self, router_model_ref: &str, backend: &str) -> Result<bool> {
        crate::process::query_loaded_model_endpoint(
            &crate::state::endpoint_url(&self.request.host, self.request.port),
            router_model_ref,
            backend,
        )
    }

    fn chat_smoke(&mut self, router_model_ref: &str) -> Result<bool> {
        crate::process::query_chat_smoke_endpoint(
            &self.request.host,
            self.request.port,
            router_model_ref,
        )
    }

    fn stop_server(&mut self) {
        if let Some(mut child) = self.child.take() {
            // The whole tree: a router that failed to load a model can leave a
            // backend process holding the device memory, and the fallback starts
            // a second server on the same device and port straight after. The
            // stop escalates to SIGKILL after the grace period, so the wait below
            // returns even for a server that ignores SIGTERM.
            let _ = crate::state::terminate_pid(child.id(), true);
            let _ = child.wait();
        }
    }

    fn server_start_ticks(&self, pid: u32) -> Option<u64> {
        rocm_core::process_start_ticks(pid)
    }

    fn wait_server(&mut self) -> Result<LemondExitStatus> {
        self.child
            .as_mut()
            .context("Lemonade server was not started")?
            .wait()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::install::LemonadeInstallManifest;
    use std::path::PathBuf;

    /// `LemondRouterSteps::wait_ready` against a real (short-lived, stand-in)
    /// `lemond` child: the wiring this adds is `self.child.as_mut()...state()`,
    /// which every `FakeSteps` test below bypasses by construction. A `lemond`
    /// that exits before it ever answers `status` ends the wait at once, with
    /// its exit code, rather than waiting out the 30-second timeout
    /// (ROCMAI-545).
    #[cfg(target_os = "linux")]
    #[test]
    fn wait_ready_ends_at_once_when_the_spawned_lemond_has_already_exited() {
        let dir = crate::test_support::scratch_dir("router-wait-ready-real-child");
        // Never answers `status` successfully, so only the child's own exit can
        // end the wait.
        crate::test_http::fake_runtime::write_executable(
            &dir.join("lemonade"),
            "#!/bin/sh
exit 1
",
        );
        let manifest = LemonadeInstallManifest {
            env_id: "test".to_owned(),
            version: "test".to_owned(),
            runtime_dir: dir.join("runtime"),
            lemond: dir.join("lemond"),
            lemonade: dir.join("lemonade"),
            backend_recipe: LLAMACPP_RECIPE.to_owned(),
            backend_name: "vulkan".to_owned(),
            installed_at_unix_ms: 0,
        };
        let request = crate::ServeHttpRequest {
            service_id: "svc".to_owned(),
            model_ref: "model".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 1,
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: Vec::new(),
            runtime_id: None,
            env_id: None,
            state_path: dir.join("state.json"),
            log_path: None,
            engine_recipe: None,
        };
        let process_env = LemonadeProcessEnvironment::default();
        let child = std::process::Command::new("sh")
            .args(["-c", "exit 7"])
            .stdin(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut steps = LemondRouterSteps {
            runtime: LemonadeRuntime { manifest },
            request: &request,
            process_env: &process_env,
            log_path: None,
            parent: crate::runtime_dir::ParentRuntimeEnvironment::rooted_at(&dir),
            child: Some(crate::process::LemondChild::Child(child)),
        };

        let started = std::time::Instant::now();
        let error = steps.wait_ready().unwrap_err().to_string();

        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the wait sat out its timeout against a server that had already exited"
        );
        assert!(error.contains("the server exited"), "{error}");
        assert!(error.contains("exit code 7 (0x00000007)"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fail {
        None,
        Ready,
        Backend,
        Load,
        Loaded,
        Smoke,
        /// The loaded-model probe cannot reach the endpoint.
        LoadedUnreachable,
        /// The chat smoke probe cannot reach the endpoint.
        SmokeUnreachable,
        /// The state file cannot be written once the server is spawned.
        StateWrite,
        /// The state file is torn ([`TORN_STATE`]) between verification and the
        /// ready merge, as a writer that rewrites it in place could leave it.
        ReadyMerge,
        WaitServer,
        FailedExit,
    }

    /// A state document cut short mid-write: what [`Fail::ReadyMerge`] leaves.
    const TORN_STATE: &[u8] = br#"{"status": "running", "server_pid": 4000000, "server_st"#;

    struct FakeSteps {
        runtime: LemonadeRuntime,
        fail: Fail,
        calls: Vec<String>,
        state_path: PathBuf,
        /// The state file as it stood when the load step ran.
        state_at_load: Option<serde_json::Value>,
        /// The backend `select_backend` answers with.
        backend: &'static str,
    }

    impl FakeSteps {
        fn new(dir: &Path, fail: Fail) -> Self {
            Self {
                runtime: LemonadeRuntime {
                    manifest: LemonadeInstallManifest {
                        env_id: "test".to_owned(),
                        version: "test".to_owned(),
                        runtime_dir: dir.join("runtime"),
                        lemond: dir.join("lemond"),
                        lemonade: dir.join("lemonade"),
                        backend_recipe: LLAMACPP_RECIPE.to_owned(),
                        backend_name: "vulkan".to_owned(),
                        installed_at_unix_ms: 0,
                    },
                },
                fail,
                calls: Vec::new(),
                state_path: dir.join("state.json"),
                state_at_load: None,
                backend: "vulkan",
            }
        }
    }

    impl RouterSteps for FakeSteps {
        fn runtime(&self) -> &LemonadeRuntime {
            &self.runtime
        }
        fn spawn_server(&mut self) -> Result<u32> {
            self.calls.push("spawn".to_owned());
            Ok(4_000_000)
        }
        fn wait_ready(&mut self) -> Result<()> {
            self.calls.push("ready".to_owned());
            if self.fail == Fail::Ready {
                anyhow::bail!("not ready");
            }
            Ok(())
        }
        fn select_backend(&mut self) -> Result<String> {
            self.calls.push("backend".to_owned());
            if self.fail == Fail::Backend {
                anyhow::bail!("no backend");
            }
            Ok(self.backend.to_owned())
        }
        fn load_model(&mut self, router_model_ref: &str, backend: &str) -> Result<()> {
            self.calls
                .push(format!("load:{router_model_ref}:{backend}"));
            self.state_at_load = crate::state::read_service_state(&self.state_path).ok();
            if self.fail == Fail::Load {
                anyhow::bail!("load exploded");
            }
            Ok(())
        }
        fn model_loaded(&mut self, router_model_ref: &str, backend: &str) -> Result<bool> {
            self.calls
                .push(format!("loaded:{router_model_ref}:{backend}"));
            if self.fail == Fail::LoadedUnreachable {
                anyhow::bail!("connection refused");
            }
            Ok(self.fail != Fail::Loaded)
        }
        fn chat_smoke(&mut self, router_model_ref: &str) -> Result<bool> {
            self.calls.push(format!("smoke:{router_model_ref}"));
            if self.fail == Fail::SmokeUnreachable {
                anyhow::bail!("operation timed out");
            }
            Ok(self.fail != Fail::Smoke)
        }
        fn stop_server(&mut self) {
            self.calls.push("stop".to_owned());
        }
        fn server_start_ticks(&self, _pid: u32) -> Option<u64> {
            // Asked for while the ready state is assembled, i.e. after every
            // verification step and before the merge is written.
            if self.fail == Fail::ReadyMerge {
                std::fs::write(&self.state_path, TORN_STATE).unwrap();
            }
            None
        }
        fn wait_server(&mut self) -> Result<LemondExitStatus> {
            self.calls.push("wait".to_owned());
            if self.fail == Fail::WaitServer {
                anyhow::bail!("lost the server");
            }
            Ok(if self.fail == Fail::FailedExit {
                LemondExitStatus::for_test(false, "exit status: 23")
            } else {
                LemondExitStatus::for_test(true, "exit status: 0")
            })
        }
    }

    fn request(dir: &Path) -> ServeHttpRequest {
        ServeHttpRequest {
            service_id: "test".to_owned(),
            model_ref: "qwen-smoke".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11435,
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: vec![0],
            runtime_id: None,
            env_id: None,
            state_path: dir.join("state.json"),
            log_path: None,
            engine_recipe: None,
        }
    }

    const ROUTER_NAME: &str = "Qwen3-0.6B-GGUF";

    #[test]
    fn router_state_keeps_requested_text_and_records_router_name() {
        let temporary = tempfile::tempdir().unwrap();
        let request = request(temporary.path());
        let mut steps = FakeSteps::new(temporary.path(), Fail::None);
        serve_router(&request, &mut steps, ROUTER_NAME).unwrap();

        // The state written before the load: requested text kept, router name served.
        let at_load = steps.state_at_load.expect("state exists before load");
        assert_eq!(at_load["status"], "running");
        assert_eq!(at_load["model_ref"], "qwen-smoke");
        assert_eq!(at_load["canonical_model_id"], ROUTER_NAME);

        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["model_ref"], "qwen-smoke");
        assert_eq!(state["canonical_model_id"], ROUTER_NAME);
        assert_eq!(state["load_response"]["model_name"], ROUTER_NAME);
        assert_eq!(state["backend_requested"], "vulkan");
        assert_eq!(state["status"], "stopped");
    }

    /// The ready state is where the engine publishes the ROCm version of the backend
    /// that is serving (ROCMAI-790), under the key the service record adopts it from.
    /// Another backend publishes `null`, so a restart on it clears what an earlier run
    /// on the ROCm one published.
    #[test]
    fn the_ready_state_publishes_the_rocm_version_of_a_rocm_backend_and_null_for_another() {
        for (backend, expected) in [
            ("rocm", serde_json::json!("7.13.0")),
            ("vulkan", serde_json::Value::Null),
        ] {
            let temporary = tempfile::tempdir().unwrap();
            let request = request(temporary.path());
            let mut steps = FakeSteps::new(temporary.path(), Fail::None);
            steps.backend = backend;
            let resources = steps.runtime.manifest.runtime_dir.join("resources");
            std::fs::create_dir_all(&resources).unwrap();
            std::fs::write(
                resources.join("backend_versions.json"),
                r#"{"therock":{"version":"7.13.0"}}"#,
            )
            .unwrap();

            serve_router(&request, &mut steps, ROUTER_NAME).unwrap();

            let state = crate::state::read_service_state(&request.state_path).unwrap();
            assert_eq!(
                state.get(rocm_core::BACKEND_ROCM_VERSION_STATE_KEY),
                Some(&expected),
                "{backend}: {state}"
            );
        }
    }

    #[test]
    fn router_name_not_alias_reaches_load_loaded_and_smoke_checks() {
        let temporary = tempfile::tempdir().unwrap();
        let request = request(temporary.path());
        let mut steps = FakeSteps::new(temporary.path(), Fail::None);
        serve_router(&request, &mut steps, ROUTER_NAME).unwrap();
        assert_eq!(
            steps.calls,
            [
                "spawn".to_owned(),
                "ready".to_owned(),
                "backend".to_owned(),
                format!("load:{ROUTER_NAME}:vulkan"),
                format!("loaded:{ROUTER_NAME}:vulkan"),
                format!("smoke:{ROUTER_NAME}"),
                "wait".to_owned(),
            ]
        );
    }

    #[test]
    fn router_failures_return_error_stop_server_and_mark_state_failed() {
        for (fail, expected, last_call) in [
            (Fail::Ready, "did not become ready", "ready"),
            (Fail::Backend, "could not settle on a Lemonade", "backend"),
            (
                Fail::Load,
                "failed to load qwen-smoke with Lemonade",
                "load",
            ),
            (
                Fail::Loaded,
                "failed to verify qwen-smoke with Lemonade",
                "loaded",
            ),
            (
                Fail::Smoke,
                "failed to verify qwen-smoke with Lemonade",
                "smoke",
            ),
        ] {
            let temporary = tempfile::tempdir().unwrap();
            let request = request(temporary.path());
            let mut steps = FakeSteps::new(temporary.path(), fail);
            let error = serve_router(&request, &mut steps, ROUTER_NAME)
                .expect_err(expected)
                .to_string();
            assert!(error.contains(expected), "{error}");
            // The server is stopped, and the router branch has no other step to
            // fall back to: the calls are the router sequence up to the failure,
            // then the stop, and nothing after it.
            assert_eq!(
                steps.calls.last().map(String::as_str),
                Some("stop"),
                "{:?}",
                steps.calls
            );
            assert!(
                steps.calls[steps.calls.len() - 2].starts_with(last_call),
                "{:?}",
                steps.calls
            );
            assert!(!steps.calls.iter().any(|call| call == "wait"));
            let state = crate::state::read_service_state(&request.state_path).unwrap();
            // A load or verification failure is left for the direct fallback to
            // settle (it sets `starting` or `failed`); the other failures are final.
            let expected_status = if matches!(fail, Fail::Load | Fail::Loaded | Fail::Smoke) {
                "running"
            } else {
                "failed"
            };
            assert_eq!(state["status"], expected_status, "{expected}");
            assert_eq!(state["model_ref"], "qwen-smoke");
        }
    }

    /// A verification probe that could not reach the endpoint is not an answer
    /// that the model is missing: it stops the server and fails the serve, and it
    /// is not a `RouterLoadFailure`, so the direct fallback (and its download)
    /// does not run on the strength of it. An answer of "not loaded" still is one.
    #[test]
    fn an_unreachable_verification_probe_is_not_a_load_failure() {
        for (fail, probe, last_call) in [
            (
                Fail::LoadedUnreachable,
                "whether the model is loaded",
                "loaded",
            ),
            (Fail::SmokeUnreachable, "chat smoke test", "smoke"),
        ] {
            let temporary = tempfile::tempdir().unwrap();
            let request = request(temporary.path());
            let mut steps = FakeSteps::new(temporary.path(), fail);
            let error = serve_router(&request, &mut steps, ROUTER_NAME).expect_err(probe);
            assert!(!is_router_load_failure(&error), "{error:#}");
            assert!(format!("{error:#}").contains(probe), "{error:#}");
            assert_eq!(
                steps.calls.last().map(String::as_str),
                Some("stop"),
                "{:?}",
                steps.calls
            );
            assert!(
                steps.calls[steps.calls.len() - 2].starts_with(last_call),
                "{:?}",
                steps.calls
            );
            let state = crate::state::read_service_state(&request.state_path).unwrap();
            assert_eq!(state["status"], "failed", "{state}");
        }
        for fail in [Fail::Loaded, Fail::Smoke] {
            let temporary = tempfile::tempdir().unwrap();
            let request = request(temporary.path());
            let mut steps = FakeSteps::new(temporary.path(), fail);
            let error = serve_router(&request, &mut steps, ROUTER_NAME).unwrap_err();
            assert!(is_router_load_failure(&error), "{error:#}");
        }
    }

    /// A failure at a step after the spawn (not a router step) must still stop the
    /// server it spawned.
    fn assert_post_spawn_failure_stops_server(fail: Fail, expected: &str) {
        let temporary = tempfile::tempdir().unwrap();
        let request = request(temporary.path());
        if fail == Fail::StateWrite {
            // A directory where the state file belongs: every write fails.
            std::fs::create_dir(&request.state_path).unwrap();
        }
        let mut steps = FakeSteps::new(temporary.path(), fail);
        let failure = serve_router(&request, &mut steps, ROUTER_NAME).expect_err(expected);
        let error = format!("{failure:#}");
        assert!(error.contains(expected), "{error}");
        // The spawned server is stopped exactly once, and nothing runs after it.
        assert_eq!(
            steps.calls.last().map(String::as_str),
            Some("stop"),
            "{:?}",
            steps.calls
        );
        assert_eq!(
            steps.calls.iter().filter(|call| *call == "stop").count(),
            1,
            "{:?}",
            steps.calls
        );
        if fail == Fail::ReadyMerge {
            // Refused as torn, not failed for some other reason, and true to its
            // word: neither the ready merge nor the `failed` mark that follows
            // replaced the file, so the torn bytes the merge found are still there.
            let refused = failure
                .downcast_ref::<rocm_core::JsonStateFileRefused>()
                .unwrap_or_else(|| panic!("the merge must refuse the torn file: {error}"));
            assert_eq!(refused.refusal, rocm_core::JsonStateRefusal::NotJson);
            assert!(
                request.state_path.is_file(),
                "the state file is still a file"
            );
            assert_eq!(
                std::fs::read(&request.state_path).unwrap(),
                TORN_STATE,
                "the torn state file must be left exactly as it was"
            );
        }
        if fail == Fail::WaitServer {
            // The state file is writable here, so the failure is recorded.
            let state = crate::state::read_service_state(&request.state_path).unwrap();
            assert_eq!(state["status"], "failed");
        }
    }

    #[test]
    fn state_write_failure_right_after_spawn_stops_the_server() {
        assert_post_spawn_failure_stops_server(Fail::StateWrite, "failed to write");
    }

    #[test]
    fn ready_state_merge_failure_stops_the_server() {
        // The merge reads the file first, under the state directory's lock, and
        // refuses a torn one rather than replace it.
        assert_post_spawn_failure_stops_server(
            Fail::ReadyMerge,
            "left it untouched and recorded nothing",
        );
    }

    /// The ready write fails after the model loaded and verified, and the server
    /// is stopped: the log must not say Lemonade is serving on the backend.
    #[test]
    fn a_failed_ready_state_write_does_not_announce_a_backend() {
        let temporary = tempfile::tempdir().unwrap();
        let mut request = request(temporary.path());
        request.log_path = Some(temporary.path().join("serve.log"));
        let mut steps = FakeSteps::new(temporary.path(), Fail::ReadyMerge);
        serve_router(&request, &mut steps, ROUTER_NAME).unwrap_err();
        assert_eq!(steps.calls.last().map(String::as_str), Some("stop"));
        let log = std::fs::read_to_string(request.log_path.as_ref().unwrap()).unwrap_or_default();
        assert!(!log.contains("not ROCm"), "{log}");
    }

    #[test]
    fn wait_server_failure_stops_the_server_and_marks_state_failed() {
        assert_post_spawn_failure_stops_server(Fail::WaitServer, "lost the server");
    }

    #[test]
    fn only_a_load_or_verification_failure_is_eligible_for_direct_fallback() {
        for (fail, eligible) in [
            (Fail::Load, true),
            (Fail::Loaded, true),
            (Fail::Smoke, true),
            (Fail::Ready, false),
            (Fail::Backend, false),
            (Fail::StateWrite, false),
            (Fail::ReadyMerge, false),
            (Fail::WaitServer, false),
            (Fail::FailedExit, false),
        ] {
            let temporary = tempfile::tempdir().unwrap();
            let request = request(temporary.path());
            if fail == Fail::StateWrite {
                std::fs::create_dir(&request.state_path).unwrap();
            }
            let mut steps = FakeSteps::new(temporary.path(), fail);
            let error = serve_router(&request, &mut steps, ROUTER_NAME).unwrap_err();
            assert_eq!(is_router_load_failure(&error), eligible, "{error:#}");
            // The server was stopped, except when it had already exited by itself.
            assert_eq!(
                steps.calls.iter().any(|call| call == "stop"),
                fail != Fail::FailedExit,
                "{:?}",
                steps.calls
            );
        }
    }

    #[test]
    fn a_non_rocm_backend_is_named_in_the_notice_and_matches_the_state() {
        let temporary = tempfile::tempdir().unwrap();
        let mut request = request(temporary.path());
        request.log_path = Some(temporary.path().join("serve.log"));
        let mut steps = FakeSteps::new(temporary.path(), Fail::None);
        serve_router(&request, &mut steps, ROUTER_NAME).unwrap();
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        let backend = state["backend_requested"].as_str().unwrap();
        assert_eq!(backend, "vulkan");
        // The notice is computed from the recorded backend, so it cannot disagree.
        let notice = crate::device_policy::non_rocm_backend_notice(backend).unwrap();
        assert!(
            notice.contains("vulkan") && notice.contains("not ROCm"),
            "{notice}"
        );
        // A managed serve discards stdout and stderr, so the router path has to
        // put the notice in the serve log, where the user can read it.
        let log = std::fs::read_to_string(request.log_path.as_ref().unwrap()).unwrap();
        assert!(log.contains(&notice), "{log}");
        assert_eq!(crate::device_policy::non_rocm_backend_notice("rocm"), None);
        assert_eq!(
            crate::device_policy::non_rocm_backend_notice("rocm-stable"),
            None
        );
    }

    /// The notice says Lemonade is serving on the backend, so it is written only
    /// once the model is loaded and verified: a failed load or verification claims
    /// nothing (and the fallback that may follow announces for itself).
    #[test]
    fn a_failed_load_or_verification_does_not_announce_a_backend() {
        for fail in [Fail::Load, Fail::Loaded, Fail::Smoke] {
            let temporary = tempfile::tempdir().unwrap();
            let mut request = request(temporary.path());
            request.log_path = Some(temporary.path().join("serve.log"));
            let mut steps = FakeSteps::new(temporary.path(), fail);
            serve_router(&request, &mut steps, ROUTER_NAME).unwrap_err();
            let log =
                std::fs::read_to_string(request.log_path.as_ref().unwrap()).unwrap_or_default();
            assert!(!log.contains("not ROCm"), "{log}");
        }
    }

    #[test]
    fn nonzero_server_exit_returns_error_and_marks_state_failed() {
        let temporary = tempfile::tempdir().unwrap();
        let request = request(temporary.path());
        let mut steps = FakeSteps::new(temporary.path(), Fail::FailedExit);
        let error = serve_router(&request, &mut steps, ROUTER_NAME).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Lemonade server exited with status exit status: 23")
        );
        assert_eq!(
            crate::state::read_service_state(&request.state_path).unwrap()["status"],
            "failed"
        );
        assert_eq!(steps.calls.last().map(String::as_str), Some("wait"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn real_router_stop_kills_and_reaps_its_server() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let request = request(dir);
        let env = LemonadeProcessEnvironment::default();
        let mut steps = LemondRouterSteps {
            runtime: LemonadeRuntime {
                manifest: crate::test_http::fake_runtime::manifest(dir, 0, None),
            },
            request: &request,
            process_env: &env,
            log_path: None,
            parent: ParentRuntimeEnvironment::rooted_at(dir),
            child: None,
        };
        let pid = steps.spawn_server().unwrap();
        let process = PathBuf::from(format!("/proc/{pid}"));
        assert!(process.exists(), "the real spawn must create a process");
        steps.stop_server();
        // Clean up even if a no-op stop mutation left the child alive.
        let gone = !process.exists();
        if !gone {
            let _ = crate::state::terminate_pid(pid, true);
            if let Some(mut child) = steps.child.take() {
                let _ = child.wait();
            }
        }
        assert!(
            gone,
            "stop_server must terminate and reap the spawned lemond"
        );
        assert!(steps.child.is_none());
    }

    /// A `lemond` that ignores SIGTERM, with a backend child that ignores it
    /// too, is still stopped and reaped: `stop_server` escalates to SIGKILL for
    /// the whole tree after the stop grace instead of waiting on the server
    /// forever. A watchdog kills both if the stop does not return in time, so a
    /// regression fails the test instead of hanging it.
    #[cfg(target_os = "linux")]
    #[test]
    fn real_router_stop_kills_a_server_tree_that_ignores_sigterm() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let request = request(dir);
        let env = LemonadeProcessEnvironment::default();
        let manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        // The backend child writes its PID once it runs, which is after the
        // trap is set in the parent and inherited (`SIG_IGN` survives `exec`).
        let backend_pid_file = dir.join("backend.pid");
        crate::test_http::fake_runtime::write_executable(
            &manifest.lemond,
            &format!(
                "#!/bin/sh\ntrap '' TERM\nsh -c 'echo $$ > \"{}\"; exec sleep 300' &\nwait\n",
                backend_pid_file.display()
            ),
        );
        let mut steps = LemondRouterSteps {
            runtime: LemonadeRuntime { manifest },
            request: &request,
            process_env: &env,
            log_path: None,
            parent: ParentRuntimeEnvironment::rooted_at(dir),
            child: None,
        };
        let server_pid = steps.spawn_server().unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let backend_pid: u32 = loop {
            if let Some(pid) = std::fs::read_to_string(&backend_pid_file)
                .ok()
                .and_then(|text| text.trim().parse().ok())
            {
                break pid;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the fake lemond never started its backend"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let backend = rocm_core::ProcessIdentity::capture(backend_pid);

        let bound = crate::STOP_GRACE * 2 + Duration::from_secs(10);
        let (watchdog_cancel, stopped) = std::sync::mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            if stopped.recv_timeout(bound).is_ok() {
                return false;
            }
            for pid in [backend_pid, server_pid] {
                let _ = std::process::Command::new("kill")
                    .args(["-KILL", &pid.to_string()])
                    .status();
            }
            true
        });
        steps.stop_server();
        let _ = watchdog_cancel.send(());
        let watchdog_fired = watchdog.join().unwrap();
        let backend_state = rocm_core::identity_state(&backend);
        if backend_state == rocm_core::IdentityState::Matches {
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &backend_pid.to_string()])
                .status();
        }

        assert!(
            !watchdog_fired,
            "stop_server did not return within {bound:?} for a server ignoring SIGTERM"
        );
        assert!(steps.child.is_none());
        assert!(
            !Path::new(&format!("/proc/{server_pid}")).exists(),
            "the server must be killed and reaped"
        );
        assert!(
            matches!(
                backend_state,
                rocm_core::IdentityState::Gone | rocm_core::IdentityState::Recycled
            ),
            "the backend under the server must be killed too, got {backend_state:?}"
        );
    }

    /// Backend selection runs `lemonade backends` through the serve request's
    /// confined parent environment, never the host's: the child must see the
    /// confined runtime directory, and the answer must come from its listing.
    #[cfg(target_os = "linux")]
    #[test]
    fn real_backend_selection_runs_under_the_confined_parent() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let request = request(dir);
        let env = LemonadeProcessEnvironment::default();
        let mut manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        manifest.lemonade = dir.join("lemonade-backends");
        rocm_core::fake_executable::write_fake_executable(
            &manifest.lemonade,
            r#"#!/bin/sh
printf '%s' "$XDG_RUNTIME_DIR" > "$(dirname "$0")/xdg.txt"
printf 'Recipe  Backend  Status  Message  Action
llamacpp  vulkan  installed  ok  none
'
"#,
        )
        .unwrap();
        let mut steps = LemondRouterSteps {
            runtime: LemonadeRuntime { manifest },
            request: &request,
            process_env: &env,
            log_path: None,
            parent: ParentRuntimeEnvironment::rooted_at(dir),
            child: None,
        };
        assert_eq!(steps.select_backend().unwrap(), "vulkan");
        assert_eq!(
            std::fs::read_to_string(dir.join("xdg.txt")).unwrap(),
            dir.join("xdg-runtime").to_string_lossy()
        );
        // The listing said `installed`, so nothing was installed.
        assert_eq!(steps.runtime.manifest.backend_name, "vulkan");
    }

    /// The backend test run on this route has to follow the selection, not the
    /// manifest it started from. `select_backend` asks `lemond` live and
    /// rewrites `manifest.backend_name`, so a serve that arrives holding `rocm`
    /// can go on to load `vulkan` -- and a probe taken before the selection
    /// would have run the `rocm` binary, passed, and left the crashing `vulkan`
    /// one that is actually loaded unchecked (ROCMAI-545).
    ///
    /// Staged so that only the right answer can produce it: the stale backend's
    /// server works and records that it ran, the selected one crashes. A probe
    /// of the stale backend returns `Ok` and leaves a marker; a probe of the
    /// selected one fails naming its own binary.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_router_test_runs_the_backend_it_selected_rather_than_the_one_it_arrived_with() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let request = request(dir);
        let env = LemonadeProcessEnvironment::default();
        let mut manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        manifest.backend_name = crate::ROCM_BACKEND_NAME.to_owned();
        manifest.lemonade = dir.join("lemonade-backends");
        rocm_core::fake_executable::write_fake_executable(
            &manifest.lemonade,
            "#!/bin/sh\nprintf 'Recipe  Backend  Status  Message  Action\n\
             llamacpp  vulkan  installed  ok  none\n'\n",
        )
        .unwrap();

        let stale_marker = dir.join("stale-backend-ran");
        let stale = manifest.runtime_dir.join("bin/llamacpp/rocm/llama-server");
        std::fs::create_dir_all(stale.parent().unwrap()).unwrap();
        rocm_core::fake_executable::write_fake_executable(
            &stale,
            format!(
                "#!/bin/sh\ntouch '{}'\n\
                 case \"$1\" in\n\
                 --version) echo 'version: 0 (stale)'; exit 0 ;;\n\
                 --list-devices) echo 'Available devices:'; \
                 echo '  ROCm0: Stale GPU (16384 MiB, 16384 MiB free)'; exit 0 ;;\n\
                 esac\nexit 0\n",
                stale_marker.display()
            ),
        )
        .unwrap();
        let selected = manifest
            .runtime_dir
            .join("bin/llamacpp/vulkan/llama-server");
        std::fs::create_dir_all(selected.parent().unwrap()).unwrap();
        rocm_core::fake_executable::write_fake_executable(&selected, "#!/bin/sh\nexit 134\n")
            .unwrap();

        let mut steps = LemondRouterSteps {
            runtime: LemonadeRuntime { manifest },
            request: &request,
            process_env: &env,
            log_path: None,
            parent: ParentRuntimeEnvironment::rooted_at(dir),
            child: None,
        };
        let error = format!(
            "{:#}",
            steps
                .select_backend()
                .expect_err("the selected backend will not run, so the serve cannot go on")
        );

        assert_eq!(steps.runtime.manifest.backend_name, "vulkan");
        assert!(error.contains("will not run"), "{error}");
        assert!(
            error.contains(&selected.display().to_string()),
            "the refusal must name the backend that was selected: {error}"
        );
        assert!(
            error.contains("exit code 134 (0x00000086)"),
            "the selected backend's own exit code, not the stale one's: {error}"
        );
        assert!(
            !stale_marker.exists(),
            "the backend the manifest arrived with was test-run instead of the selected one"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn real_steps_send_the_router_name_not_the_requested_alias() {
        use crate::test_http::{Reply, fake_runtime, spawn_fixture};
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        // A name the alias `qwen-smoke` does not normalize to, so a step that used
        // the requested text could not pass by matching it.
        let router_name = "Registered-Model-GGUF";
        let (port, server) = spawn_fixture(Duration::from_secs(10), move |recorded| {
            let chat = recorded.method == "POST";
            Reply {
                status: 200,
                body: if chat {
                    json!({"choices": [{"message": {"content": "ok"}}]})
                } else {
                    json!({"all_models_loaded": [{"model_name": router_name, "recipe_options": {"llamacpp_backend": "vulkan"}}]})
                }
                .to_string(),
                last: chat,
            }
        });
        let mut request = request(dir);
        request.port = port;
        assert_eq!(request.model_ref, "qwen-smoke");
        let env = LemonadeProcessEnvironment::default();
        let mut steps = LemondRouterSteps {
            runtime: LemonadeRuntime {
                manifest: fake_runtime::manifest(dir, 0, None),
            },
            request: &request,
            process_env: &env,
            log_path: None,
            parent: ParentRuntimeEnvironment::rooted_at(dir),
            child: None,
        };
        steps.load_model(router_name, "vulkan").unwrap();
        assert!(steps.model_loaded(router_name, "vulkan").unwrap());
        assert!(steps.chat_smoke(router_name).unwrap());

        let load = fake_runtime::calls(dir);
        assert_eq!(
            load,
            [format!(
                "--host 127.0.0.1 --port {port} load {router_name} --llamacpp vulkan --save-options"
            )]
        );
        let seen = server.join().unwrap();
        let chat = seen.iter().find(|r| r.method == "POST").expect("chat sent");
        assert_eq!(chat.path, "/v1/chat/completions");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&chat.body).unwrap()["model"],
            router_name
        );
    }
}
