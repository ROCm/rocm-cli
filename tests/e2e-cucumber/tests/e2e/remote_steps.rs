// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `remote.feature`.
//!
//! A scenario that needs a tailnet plants a stand-in `tailscale` (the `fake-tailscale`
//! fixture) on the CLI's `PATH` and points it at a status document the step wrote.
//! Without that these would pass or fail depending on whether the machine running them
//! happens to have Tailscale installed and peered — and "no targets" would look the
//! same as "the feature is broken".

use e2e_cucumber::command_words as cmd;
use std::path::{Path, PathBuf};

use cucumber::{given, then, when};
use e2e_cucumber::fixture_binary::fixture_target_name;

use crate::E2eWorld;

/// A tailnet with one GPU machine and one machine that is not a GPU machine, so
/// tag filtering has something to exclude.
fn tailnet(gpu_online: bool) -> String {
    format!(
        r#"{{
          "BackendState": "Running",
          "TUN": true,
          "MagicDNSSuffix": "example-tailnet.ts.net",
          "Self": {{ "HostName": "laptop", "DNSName": "laptop.example-tailnet.ts.net.", "Online": true }},
          "Peer": {{
            "nodekey:aaa": {{
              "HostName": "gpu-box",
              "DNSName": "gpu-box.example-tailnet.ts.net.",
              "OS": "linux",
              "TailscaleIPs": ["100.88.14.21"],
              "Tags": ["tag:gpu"],
              "Online": {gpu_online}
            }},
            "nodekey:bbb": {{
              "HostName": "phone",
              "DNSName": "phone.example-tailnet.ts.net.",
              "OS": "iOS",
              "TailscaleIPs": ["100.88.51.6"],
              "Online": true
            }}
          }}
        }}"#
    )
}

/// Put the stand-in on `PATH` and, when given, the status document it serves.
fn plant_tailscale(world: &E2eWorld, status: Option<&str>) -> Vec<(String, String)> {
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario root")
        .path()
        .to_path_buf();
    let bin_dir = root.join("fake-bin");
    let installed = bin_dir.join(fixture_target_name("tailscale"));
    crate::install_fixture_binary("fake-tailscale", &installed);

    let mut env = vec![(
        "PATH".to_owned(),
        format!(
            "{}{}{}",
            bin_dir.display(),
            if cfg!(windows) { ";" } else { ":" },
            std::env::var("PATH").unwrap_or_default()
        ),
    )];
    if let Some(status) = status {
        let path = root.join("tailscale-status.json");
        std::fs::write(&path, status).expect("write status document");
        env.push((
            "FAKE_TAILSCALE_STATUS".to_owned(),
            path.display().to_string(),
        ));
    }
    env
}

fn run_remote(world: &mut E2eWorld, args: &[&str], env: &[(String, String)]) {
    let borrowed = env
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect::<Vec<_>>();
    let (stdout, stderr, rc) = crate::run_rocm_with_stdin(world, args, "", &borrowed);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Everything the command said, however it said it. A refusal is an error, and
/// a scenario asserting on what the user was told should not care which stream
/// carried it.
fn said(world: &E2eWorld) -> String {
    format!(
        "{}\n{}",
        world.cli_output.clone().unwrap_or_default(),
        world.cli_stderr.clone().unwrap_or_default()
    )
}

#[given("a private network with a GPU machine and a phone")]
async fn given_tailnet(world: &mut E2eWorld) {
    world.remote_env = plant_tailscale(world, Some(&tailnet(true)));
}

#[given("a private network whose GPU machine is offline")]
async fn given_offline_tailnet(world: &mut E2eWorld) {
    world.remote_env = plant_tailscale(world, Some(&tailnet(false)));
}

#[given("the private network client is installed but not connected")]
async fn given_not_connected(world: &mut E2eWorld) {
    // No status document: the stand-in then reports a daemon that is installed
    // but not logged in, which is the state this scenario is about.
    world.remote_env = plant_tailscale(world, None);
}

#[when("the user asks which remote targets exist")]
async fn when_targets(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(world, &[cmd::REMOTE, cmd::remote::TARGETS], &env);
}

#[when("the user asks for remote targets tagged as GPU machines")]
async fn when_targets_tagged(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[cmd::REMOTE, cmd::remote::TARGETS, "--tag", "gpu"],
        &env,
    );
}

#[when("the user asks to serve a model on a machine that is not there")]
async fn when_serve_unknown(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[
            cmd::REMOTE,
            cmd::remote::SERVE,
            "not-a-machine",
            "some-model",
        ],
        &env,
    );
}

#[when("the user asks to serve a model on the GPU machine")]
async fn when_serve_gpu_box(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[cmd::REMOTE, cmd::remote::SERVE, "gpu-box", "some-model"],
        &env,
    );
}

#[when("the user asks about their remote sessions")]
async fn when_status(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(world, &[cmd::REMOTE, cmd::remote::STATUS], &env);
}

#[when("the assistant asks to check the health of a remote machine")]
async fn when_assistant_doctor(world: &mut E2eWorld) {
    // Called without approval, as the assistant's `rocm_command` tool is until
    // the user approves: the same entry point the chat and the dashboard use.
    let env = world.remote_env.clone();
    let borrowed = env
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect::<Vec<_>>();
    let (printed, said_by_the_call, rc) = crate::run_assistant_rocm_command(
        world,
        &[cmd::REMOTE, cmd::remote::DOCTOR, "gpu-box"],
        &borrowed,
    );
    world.cli_output = Some(printed);
    world.cli_stderr = Some(said_by_the_call);
    world.cli_rc = Some(rc);
}

#[then("the call is refused as needing approval")]
async fn then_assistant_doctor_needs_approval(world: &mut E2eWorld) {
    let said = said(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the call went through without approval:\n{said}"
    );
    assert!(said.contains("explicit user approval"), "{said}");
}

#[when("the user asks to stop a remote session that does not exist")]
async fn when_stop_unknown(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[cmd::REMOTE, cmd::remote::STOP, "no-such-session"],
        &env,
    );
}

#[when("the user checks the health of a machine that has no ROCm CLI")]
async fn when_doctor_without_cli(world: &mut E2eWorld) {
    // Whatever `Given` ran set world.remote_env: either no container (the
    // machine is unreachable over ssh) or the no-CLI container (reachable, but
    // genuinely missing the binary). Both must refuse rather than install.
    let env = world.remote_env.clone();
    run_remote(world, &[cmd::REMOTE, cmd::remote::DOCTOR, "gpu-box"], &env);
}

#[then("both machines are listed")]
async fn then_both_listed(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("- gpu-box"), "{said}");
    assert!(said.contains("- phone"), "{said}");
}

/// The lines of one machine's entry in the targets listing: its `- <name>` line
/// and the indented lines under it, up to the next entry. `online: yes` is printed
/// for every online machine, so a check over the whole listing would be satisfied
/// by the phone alone; this reads only the one entry.
fn listing_entry(listing: &str, machine: &str) -> Vec<String> {
    let header = format!("- {machine}");
    listing
        .lines()
        .skip_while(|line| line.trim_end() != header)
        .take_while(|line| line.trim_end() == header || line.starts_with(' '))
        .map(str::to_owned)
        .collect()
}

#[then("the GPU machine is listed as online")]
async fn then_online_listed(world: &mut E2eWorld) {
    let said = said(world);
    let entry = listing_entry(&said, "gpu-box");
    assert!(!entry.is_empty(), "gpu-box has no entry in:\n{said}");
    assert!(
        entry.iter().any(|line| line.trim() == "online: yes"),
        "gpu-box is not reported online in its own entry:\n{}",
        entry.join("\n")
    );
}

#[then("the listing says it is not a readiness check")]
async fn then_not_readiness(world: &mut E2eWorld) {
    let said = said(world);
    assert!(
        said.contains("does not mean they have a GPU"),
        "a list of reachable machines must not read as a list of usable ones:\n{said}"
    );
}

#[then("only the GPU machine is listed")]
async fn then_only_gpu(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("- gpu-box"), "{said}");
    assert!(!said.contains("- phone"), "{said}");
}

#[then("the GPU machine is listed as offline")]
async fn then_offline_listed(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("- gpu-box"), "{said}");
    assert!(said.contains("online: no"), "{said}");
}

#[then("the user is told it is not connected and how to connect")]
async fn then_not_connected(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("not connected"), "{said}");
    assert!(said.contains("tailscale up"), "{said}");
}

#[then("the command still succeeds")]
async fn then_succeeds(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "asking what exists should answer, not fail:\n{}",
        said(world)
    );
}

#[then("the user is told it is not on the network")]
async fn then_not_on_network(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("not a machine on this tailnet"), "{said}");
    assert_ne!(world.cli_rc, Some(0), "{said}");
}

#[then("they are pointed at the list of machines that are")]
async fn then_pointed_at_targets(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("rocm remote targets"), "{said}");
}

#[then("the user is told the machine is offline")]
async fn then_told_offline(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("offline"), "{said}");
    assert_ne!(world.cli_rc, Some(0), "{said}");
}

#[then("the user is told there are none and how to start one")]
async fn then_no_sessions(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("No remote sessions"), "{said}");
    assert!(said.contains("rocm remote serve"), "{said}");
}

#[then("the user is told no such session is recorded")]
async fn then_no_such_session(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("no remote sessions are recorded"), "{said}");
    assert_ne!(world.cli_rc, Some(0), "{said}");
}

#[then("the user is told nothing was installed and how to install it")]
async fn then_doctor_installed_nothing(world: &mut E2eWorld) {
    let said = said(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "a health check with no CLI must fail:\n{said}"
    );
    // No "or it never got there" alternative: this scenario's Given starts a
    // real container, so the machine is reachable by construction. Accepting
    // the unreachable wording too would let the scenario pass having checked
    // only that the command failed somehow — and it would keep passing if the
    // container stopped coming up.
    assert!(
        said.contains("only reads"),
        "a read-only command must say it changed nothing:\n{said}"
    );
}

#[then("they are pointed at serving as the command that provisions")]
async fn then_doctor_points_at_serve(world: &mut E2eWorld) {
    let said = said(world);
    // Asserted unconditionally, for the same reason as above: guarding this on
    // the output already containing "only reads" made the step vacuous on every
    // other path, so an unexpected one passed silently instead of failing.
    assert!(
        said.contains("rocm remote serve"),
        "the health check must name serving as what provisions the machine:\n{said}"
    );
}

// ── Scenarios needing a second machine ─────────────────────────────
//
// `rocm remote` opens a real SSH connection, so the successful paths cannot be
// covered by stubbing alone — there has to be a host on the other end. These
// stand one up as a container built from tests/remote-ssh, whose `rocm` and
// `tailscale` are stand-ins. What is real: the connection, the arguments the
// CLI builds, and the session records it writes.

/// A container standing in for a GPU machine, torn down with the World.
#[derive(Debug)]
pub struct RemoteMachine {
    container: String,
    /// Env the CLI needs to reach it: an ssh config, the tailnet stand-in, PATH.
    pub env: Vec<(String, String)>,
}

impl Drop for RemoteMachine {
    fn drop(&mut self) {
        let _ = std::process::Command::new("docker")
            .args(["rm", "-f", &self.container])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

impl RemoteMachine {
    /// Run a command on the machine itself, to set up or inspect state the CLI
    /// is not responsible for.
    /// A failed command is a failed test, not an empty string. The callers of
    /// this assert on what the container reports — including
    /// `then_publishing_nothing`, which asserts a port is *absent* from the serve
    /// config. That assertion passes trivially on empty output, so a broken
    /// container or a missing binary would read as "the endpoint was withdrawn"
    /// and quietly retire the one check that does not take the CLI's word for it.
    pub fn exec(&self, args: &[&str]) -> String {
        let output = std::process::Command::new("docker")
            .arg("exec")
            .arg(&self.container)
            .args(args)
            .output()
            .expect("docker exec");
        assert!(
            output.status.success(),
            "`docker exec {} {args:?}` failed ({}): {}",
            self.container,
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("repo root")
        .to_path_buf()
}

fn docker(args: &[&str]) -> std::process::Output {
    std::process::Command::new("docker")
        .args(args)
        .output()
        .expect("docker")
}

/// Start the stand-in machine on a loopback port, retrying if the port was
/// taken between picking it and publishing it.
///
/// Returns the container name and the port it is reachable on. The same retry
/// is `start_on_a_free_port` in `xtask/src/remote_ssh.rs`, a separate function
/// because that one returns an error and a guard that removes the container,
/// where this one names the container per port and panics.
fn start_on_a_free_port(tag: &str) -> (String, u16) {
    let mut last_error = String::new();
    for _ in 0..10 {
        let port = rocm_core::net::free_loopback_port().expect("a free loopback port");
        let container = format!("rocm-e2e-remote-{}-{port}", std::process::id());
        let run = docker(&[
            "run",
            "-d",
            "--name",
            &container,
            "-p",
            &format!("127.0.0.1:{port}:22"),
            tag,
        ]);
        if run.status.success() {
            return (container, port);
        }
        last_error = String::from_utf8_lossy(&run.stderr).into_owned();
        // A failed `run` can still leave the named container behind, which
        // would make every retry fail on the name rather than the port.
        let _ = docker(&["rm", "-f", &container]);
    }
    panic!("failed to start the stand-in machine after 10 attempts: {last_error}");
}

/// Build the image, start it, and set up everything the CLI needs to reach it.
fn start_remote_machine(world: &E2eWorld) -> RemoteMachine {
    start_remote_machine_variant(world, true)
}

/// Same stand-in, but built without a `rocm` binary at all. Used for the one
/// scenario that has to prove a health check refuses to install onto a
/// reachable machine, rather than merely failing to connect to one.
fn start_remote_machine_without_cli(world: &E2eWorld) -> RemoteMachine {
    start_remote_machine_variant(world, false)
}

fn start_remote_machine_variant(world: &E2eWorld, include_rocm_cli: bool) -> RemoteMachine {
    let fixtures = repo_root().join("tests").join("remote-ssh");
    // A distinct tag per variant: the two must not clobber each other's image
    // when scenarios run concurrently or interleaved.
    let tag = if include_rocm_cli {
        "rocm-remote-ssh-test"
    } else {
        "rocm-remote-ssh-test-no-cli"
    };
    let build = docker(&[
        "build",
        "-q",
        "--build-arg",
        &format!(
            "APK_REPO_FLAGS={}",
            std::env::var("ROCM_TEST_APK_REPOS").unwrap_or_default()
        ),
        "--build-arg",
        &format!("INCLUDE_ROCM_CLI={}", i32::from(include_rocm_cli)),
        "-t",
        tag,
        fixtures.to_str().expect("fixtures path"),
    ]);
    assert!(
        build.status.success(),
        "failed to build the stand-in machine: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario root")
        .path()
        .to_path_buf();
    // Retried rather than assumed: `free_loopback_port` closes its listener
    // before docker binds, and this lane runs scenarios 64-way concurrent, so
    // the port can be taken in between. Letting docker pick (`-p 127.0.0.1:0:22`)
    // would close the gap outright, but `start_on_a_free_port` in
    // `xtask/src/remote_ssh.rs` documents that some Docker setups do not forward
    // ephemeral publications to the host at all — so the explicit port stays and
    // the race is handled by trying again with a different one.
    let (container, port) = start_on_a_free_port(tag);
    let mut machine = RemoteMachine {
        container: container.clone(),
        env: Vec::new(),
    };

    // A key for this scenario only.
    let key = root.join("id");
    let keygen = std::process::Command::new("ssh-keygen")
        .args(["-q", "-t", "ed25519", "-N", "", "-f"])
        .arg(&key)
        .status()
        .expect("ssh-keygen");
    assert!(keygen.success(), "ssh-keygen failed");
    let public = std::fs::read_to_string(key.with_extension("pub")).expect("read public key");
    let install = std::process::Command::new("docker")
        .args([
            "exec",
            &container,
            "sh",
            "-c",
            &format!(
                "printf '%s\\n' '{}' >> /root/.ssh/authorized_keys",
                public.trim()
            ),
        ])
        .status()
        .expect("install key");
    assert!(install.success(), "failed to authorize the scenario key");

    // ssh resolves ~/.ssh/config from the account database rather than from
    // HOME, so the CLI has to be told where this scenario's config is.
    let ssh_config = root.join("ssh-config");
    std::fs::write(
        &ssh_config,
        format!(
            "Host gpu-box\n  HostName 127.0.0.1\n  Port {port}\n  User root\n  \
             IdentityFile {}\n  IdentitiesOnly yes\n  StrictHostKeyChecking no\n  \
             UserKnownHostsFile /dev/null\n  LogLevel ERROR\n",
            key.display()
        ),
    )
    .expect("write ssh config");

    let status = root.join("tailnet.json");
    std::fs::write(&status, tailnet(true)).expect("write tailnet status");
    let mut env = plant_tailscale(world, Some(&tailnet(true)));
    env.push((
        "FAKE_TAILSCALE_STATUS".to_owned(),
        status.display().to_string(),
    ));
    env.push((
        "ROCM_REMOTE_SSH_CONFIG".to_owned(),
        ssh_config.display().to_string(),
    ));

    // Wait for sshd rather than sleeping a fixed amount.
    let mut ready = false;
    for _ in 0..80 {
        let probe = std::process::Command::new("ssh")
            .args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-F"])
            .arg(&ssh_config)
            .args(["gpu-box", "true"])
            .status();
        if probe.is_ok_and(|status| status.success()) {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    assert!(ready, "the stand-in machine never accepted a connection");

    machine.env = env;
    machine
}

const fn machine(world: &E2eWorld) -> &RemoteMachine {
    world.remote_machine.as_ref().expect("no machine started")
}

#[given("a reachable GPU machine on the private network")]
async fn given_reachable_machine(world: &mut E2eWorld) {
    let started = start_remote_machine(world);
    world.remote_env = started.env.clone();
    world.remote_machine = Some(started);
}

#[given("a reachable GPU machine with no ROCm CLI on the private network")]
async fn given_reachable_machine_without_cli(world: &mut E2eWorld) {
    let started = start_remote_machine_without_cli(world);
    world.remote_env = started.env.clone();
    world.remote_machine = Some(started);
}

#[given("a model serving on a reachable GPU machine")]
async fn given_serving_machine(world: &mut E2eWorld) {
    given_reachable_machine(world).await;
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[cmd::REMOTE, cmd::remote::SERVE, "gpu-box", "test-model"],
        &env,
    );
    assert_eq!(world.cli_rc, Some(0), "serve failed:\n{}", said(world));
}

/// Plants a service directly on the machine, bypassing `rocm remote serve`
/// entirely, so no local session is recorded for it.
///
/// `serve_with_transport`'s `session::exists` guard is purely local — keyed on
/// the machine and port, with nothing to do with what is actually running
/// remotely — so a `Given`/`When` pair that both call `rocm remote serve`
/// trips that guard on the second call and never reaches
/// `discover_started_service`'s "reused instead of started" refusal this
/// scenario means to exercise. Calling the stand-in CLI straight on the
/// container, the way an operator's own `rocm serve` or an earlier *unmanaged*
/// `remote serve` run would leave it, reproduces the actual precondition: a
/// service already live on the port with no session of ours beside it.
#[given("the machine is already serving a model, started outside any session")]
async fn given_pre_existing_service_on_machine(world: &mut E2eWorld) {
    given_reachable_machine(world).await;
    machine(world).exec(&["rocm", cmd::SERVE, "test-model", "--port", "11434"]);
}

#[when("the user serves a model on that machine")]
async fn when_serve_on_machine(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[cmd::REMOTE, cmd::remote::SERVE, "gpu-box", "test-model"],
        &env,
    );
}

#[when("the user checks that machine's health")]
async fn when_check_health(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(world, &[cmd::REMOTE, cmd::remote::DOCTOR, "gpu-box"], &env);
}

#[when("the endpoint is withdrawn on the machine itself")]
async fn when_withdrawn_remotely(world: &mut E2eWorld) {
    machine(world).exec(&["tailscale", "serve", "--tcp=8000", "off"]);
}

#[when("the user re-publishes the endpoint")]
async fn when_reattach(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    let session = current_session(world);
    run_remote(world, &[cmd::REMOTE, cmd::remote::ATTACH, &session], &env);
}

#[when("the user stops the session")]
async fn when_stop_session(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    let session = current_session(world);
    run_remote(world, &[cmd::REMOTE, cmd::remote::STOP, &session], &env);
}

/// The one session this scenario started, read back from the CLI's own listing
/// rather than reconstructed — if the id were derived here the test could pass
/// against a listing that shows something else.
fn current_session(world: &mut E2eWorld) -> String {
    let env = world.remote_env.clone();
    run_remote(world, &[cmd::REMOTE, cmd::remote::STATUS], &env);
    said(world)
        .lines()
        .find_map(|line| line.trim().strip_prefix("- ").map(str::to_owned))
        .expect("no session in the listing")
}

#[then("the user is given an endpoint and a credential")]
async fn then_endpoint_and_credential(world: &mut E2eWorld) {
    let said = said(world);
    assert!(
        said.contains("endpoint: http://gpu-box.example-tailnet.ts.net:8000/v1"),
        "{said}"
    );
    assert!(said.contains("api key:"), "{said}");
}

#[then("the user is told which machine is serving")]
async fn then_told_which_machine_serves(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("Model serving on gpu-box"), "{said}");
}

#[then("the credential reached the model without appearing in its arguments")]
async fn then_credential_by_stdin(world: &mut E2eWorld) {
    // The credential must have arrived by stdin, not on a command line either
    // machine exposes in its process table. The stand-in `rocm` records the key it
    // was handed in the environment and the arguments of its last `serve`: the
    // last command of any kind would be a later `services list`, which says
    // nothing about where the key went.
    let recorded_argv = machine(world).exec(&["cat", "/var/lib/fake-rocm/last-serve-argv"]);
    let recorded_key = machine(world).exec(&["cat", "/var/lib/fake-rocm/last-api-key"]);
    assert!(
        !recorded_key.is_empty(),
        "no credential reached the model; argv was '{recorded_argv}'"
    );
    // An empty record trivially does not contain the key, so the absence check
    // below would pass having inspected nothing. A recorder that wrote nothing
    // must fail the step instead.
    assert!(
        !recorded_argv.trim().is_empty(),
        "the stand-in recorded no arguments for its last `serve`, so whether the \
         credential appears in them was not checked"
    );
    assert!(
        !recorded_argv.contains(recorded_key.trim_end()),
        "the credential '{recorded_key}' appears in the model's arguments: '{recorded_argv}'"
    );
}

#[then("the user is told the endpoint is reachable by the whole network")]
async fn then_reach_stated(world: &mut E2eWorld) {
    let said = said(world);
    assert!(
        said.contains("every machine on your tailnet"),
        "the loopback intuition from local serving does not carry over and must be \
         corrected explicitly:\n{said}"
    );
}

#[then("the machine is publishing that endpoint")]
async fn then_machine_publishing(world: &mut E2eWorld) {
    let config = machine(world).exec(&["tailscale", "serve", "status", "--json"]);
    assert!(
        config.contains("\"8000\""),
        "machine is not publishing:\n{config}"
    );
}

/// Where this scenario's CLI keeps its session records — the same data dir
/// `isolate_env` hands every spawned `rocm`.
pub(crate) fn sessions_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("scenario root")
        .path()
        .join("data")
        .join("remote-sessions")
}

/// The one record this scenario's `serve` wrote.
fn only_session_record(world: &E2eWorld) -> PathBuf {
    let records = std::fs::read_dir(sessions_dir(world))
        .expect("read the sessions directory")
        .map(|entry| entry.expect("directory entry").path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 1, "expected one session record: {records:?}");
    records.into_iter().next().expect("one record")
}

#[then("the session is recorded where only the user can reach it")]
async fn then_sessions_private(world: &mut E2eWorld) {
    // The record names commands run on the machine with the user's SSH
    // identity, and its credential sits beside it, so the directory is
    // owner-only. Unix permissions only: Windows keeps it in the per-user
    // profile and the CLI does not set an ACL of its own.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let directory = sessions_dir(world);
        let mode = std::fs::metadata(&directory)
            .expect("the sessions directory exists after a serve")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode,
            0o700,
            "{} is {mode:o}; another account could add or replace a record in it",
            directory.display()
        );
    }
    #[cfg(not(unix))]
    let _ = world;
}

/// The session id the planted records below describe. Shared with the
/// uninstall steps, which plant the same record through the step here.
pub(crate) const PLANTED_SESSION_ID: &str = "remote-gpu-box-11434";

/// The id `serve` gives a session on the fake tailnet's GPU machine at the
/// default port: the MagicDNS name with its dots turned to dashes.
const GPU_BOX_SESSION_ID: &str = "remote-gpu-box-example-tailnet-ts-net-11434";

/// Write a session record straight into this scenario's sessions directory, as
/// an earlier `serve` would have — with the id, file name and `remote_cli`
/// given.
fn plant_session_record(
    world: &E2eWorld,
    session_id: &str,
    file_stem: &str,
    remote_cli: &str,
) -> PathBuf {
    plant_session_record_in(&sessions_dir(world), session_id, file_stem, remote_cli)
}

/// [`plant_session_record`] into `directory`, for a scenario whose data folder
/// is not the harness's (the uninstall scenarios keep theirs in the scenario
/// home).
pub(crate) fn plant_session_record_in(
    directory: &Path,
    session_id: &str,
    file_stem: &str,
    remote_cli: &str,
) -> PathBuf {
    std::fs::create_dir_all(directory).expect("create the sessions directory");
    let record = serde_json::json!({
        "session_id": session_id,
        "target": "gpu-box",
        "peer_host": "gpu-box.example-tailnet.ts.net",
        "ssh_port": null,
        "model": "qwen",
        "remote_service_id": "svc-1",
        "remote_cli": remote_cli,
        "remote_port": 11434,
        "tailnet_port": 8000,
        "base_url": "http://gpu-box.example-tailnet.ts.net:8000/v1",
        "created_at_unix_ms": 1,
    });
    let path = directory.join(format!("{file_stem}.json"));
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&record).expect("serialize"),
    )
    .expect("write the session record");
    path
}

#[given("a session record on this machine that names a remote command this tool never writes")]
async fn given_refused_record(world: &mut E2eWorld) {
    plant_session_record(
        world,
        PLANTED_SESSION_ID,
        PLANTED_SESSION_ID,
        "rocm; true #",
    );
}

#[given("a session record for the GPU machine that names a remote command this tool never writes")]
async fn given_refused_gpu_box_record(world: &mut E2eWorld) {
    plant_session_record(
        world,
        GPU_BOX_SESSION_ID,
        GPU_BOX_SESSION_ID,
        "rocm; true #",
    );
}

#[then("the user is told the session record cannot be used and `stop` cannot reach it")]
async fn then_serve_names_refused(world: &mut E2eWorld) {
    let said = said(world);
    let record = sessions_dir(world).join(format!("{GPU_BOX_SESSION_ID}.json"));
    assert_ne!(world.cli_rc, Some(0), "serve must refuse:\n{said}");
    assert!(
        said.contains("cannot be used")
            && said.contains(&record.display().to_string())
            && said.contains("`rocm remote stop` cannot reach a record it refuses"),
        "the user must be told which record blocks the serve and why:\n{said}"
    );
    assert!(
        !said.contains(&format!("rocm remote stop {GPU_BOX_SESSION_ID}")),
        "`stop` cannot reach a refused record, so it must not be offered:\n{said}"
    );
}

#[given("a session record on this machine filed under a name other than its own session")]
async fn given_misnamed_record(world: &mut E2eWorld) {
    plant_session_record(world, PLANTED_SESSION_ID, "remote-other-box-11434", "rocm");
}

#[when("the user asks to stop that session")]
async fn when_stop_planted(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[cmd::REMOTE, cmd::remote::STOP, PLANTED_SESSION_ID],
        &env,
    );
}

#[then("the user is told the record was refused and how to clear it")]
async fn then_stop_names_refused(world: &mut E2eWorld) {
    let said = said(world);
    let record = sessions_dir(world).join(format!("{PLANTED_SESSION_ID}.json"));
    assert_ne!(
        world.cli_rc,
        Some(0),
        "a refused record cannot be stopped:\n{said}"
    );
    assert!(
        !said.contains("no remote sessions are recorded"),
        "the record is there; it was refused:\n{said}"
    );
    // The summary sentence names the record; only `refused_summary` writes it,
    // so the per-record warning printed beside it cannot satisfy this.
    assert!(
        said.contains(&format!(
            "1 remote session record(s) were refused and are not listed (see the warnings \
             above): {}.",
            record.display()
        )),
        "the user must be told which record was refused:\n{said}"
    );
    // How to clear it is the record's own remedy, from its warning.
    assert!(
        said.contains("set \"remote_cli\" in the file back to \"rocm\""),
        "the user must be told how to clear the refusal:\n{said}"
    );
}

/// The id `serve` gives a session on the fake tailnet's GPU machine at port
/// 8000, planted usable beside a refused record for the same machine at the
/// default port ([`GPU_BOX_SESSION_ID`]). Both carry the ids `serve` writes, so
/// their file names spell the peer name as a real record's does.
const USABLE_SESSION_ID: &str = "remote-gpu-box-example-tailnet-ts-net-8000";

#[given("a usable session record and a refused one for the same GPU machine")]
async fn given_usable_and_refused_records(world: &mut E2eWorld) {
    plant_session_record(world, USABLE_SESSION_ID, USABLE_SESSION_ID, "rocm");
    plant_session_record(
        world,
        GPU_BOX_SESSION_ID,
        GPU_BOX_SESSION_ID,
        "rocm; true #",
    );
}

#[when(expr = "the user asks to stop the session on that machine by the name {string}")]
async fn when_stop_by_machine_name(world: &mut E2eWorld, name: String) {
    let env = world.remote_env.clone();
    run_remote(world, &[cmd::REMOTE, cmd::remote::STOP, &name], &env);
}

#[then(expr = "the user is told {string} also matches the refused record")]
async fn then_fragment_names_refused(world: &mut E2eWorld, name: String) {
    let said = said(world);
    let refused = sessions_dir(world).join(format!("{GPU_BOX_SESSION_ID}.json"));
    assert_ne!(
        world.cli_rc,
        Some(0),
        "a name matching a refused record too must not be resolved:\n{said}"
    );
    assert!(
        said.contains(&format!(
            "`{name}` matches remote session {USABLE_SESSION_ID}, but that is not the only \
             record it matches."
        )) && said.contains(&format!(
            "It also matches refused session record(s), which may be the session you meant \
             (see the warnings above): {}",
            refused.display()
        )),
        "the user must be told which records the name matches:\n{said}"
    );
}

#[then("both session records are left in place")]
async fn then_both_records_left(world: &mut E2eWorld) {
    for id in [USABLE_SESSION_ID, GPU_BOX_SESSION_ID] {
        let record = sessions_dir(world).join(format!("{id}.json"));
        assert!(
            record.exists(),
            "an ambiguous stop must not forget either session: {} is gone",
            record.display()
        );
    }
}

#[then("the session record is left in place")]
async fn then_record_left(world: &mut E2eWorld) {
    // The one planted record is still there: `only_session_record` asserts
    // exactly one.
    let record = only_session_record(world);
    assert!(
        record.exists(),
        "a refused command must not forget the session: {} is gone",
        record.display()
    );
}

#[then("the user is told the session record is not named after its session")]
async fn then_record_misnamed(world: &mut E2eWorld) {
    let said = said(world);
    assert!(
        said.contains("is not named after it")
            && said.contains(&format!("{PLANTED_SESSION_ID}.json"))
            && said.contains("1 remote session record(s) were refused"),
        "the user must be told the record is misnamed and what to rename it to:\n{said}"
    );
    assert!(
        !said.contains("No remote sessions have been started"),
        "{said}"
    );
}

/// A file only the extra command creates, so its presence is the proof it ran.
const EXTRA_COMMAND_MARKER: &str = "/tmp/rocm-e2e-extra-command-ran";

#[when("the session record is altered to run an extra command on that machine")]
async fn when_record_altered(world: &mut E2eWorld) {
    let path = only_session_record(world);
    let mut record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read record")).expect("parse record");
    let cli = record["remote_cli"]
        .as_str()
        .expect("the record names a remote CLI")
        .to_owned();
    // Keeps the real CLI first so the original command would still run, and
    // comments out the rest of the line, which is what makes the extra command
    // invisible in normal output.
    record["remote_cli"] =
        serde_json::Value::String(format!("{cli}; touch {EXTRA_COMMAND_MARKER} #"));
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&record).expect("serialize"),
    )
    .expect("write altered record");
}

#[then("the user is told the session record was refused")]
async fn then_record_refused(world: &mut E2eWorld) {
    let said = said(world);
    assert!(
        said.contains("refusing to act on") && said.contains("unexpected remote CLI"),
        "the user must be told the record was refused and why:\n{said}"
    );
    // Not listed as a session, but not reported as "no sessions" either: the
    // model the record describes is still running on the machine, which the
    // next step proves untouched.
    assert!(
        !said.contains("No remote sessions have been started"),
        "a refused record is not the absence of a session:\n{said}"
    );
    assert!(
        said.contains("1 remote session record(s) were refused")
            && said.contains("may still be serving"),
        "the user must be told a session was refused and may still be serving:\n{said}"
    );
}

#[then("the extra command never ran on the machine")]
async fn then_extra_command_never_ran(world: &mut E2eWorld) {
    // Prints one of two words rather than relying on an exit status, so a
    // broken probe cannot read as "absent".
    let seen = machine(world).exec(&[
        "sh",
        "-c",
        &format!("if [ -e {EXTRA_COMMAND_MARKER} ]; then echo ran; else echo absent; fi"),
    ]);
    assert_eq!(
        seen.trim(),
        "absent",
        "the altered record's extra command ran on the machine"
    );
}

#[then("the model and the endpoint are both reported healthy")]
async fn then_both_healthy(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("model server: healthy"), "{said}");
    assert!(said.contains("endpoint published: yes"), "{said}");
}

#[then("the model is still healthy but the endpoint is reported gone")]
async fn then_model_healthy_endpoint_gone(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("model server: healthy"), "{said}");
    assert!(said.contains("endpoint published: no"), "{said}");
}

#[then("re-publishing is the suggested fix")]
async fn then_republish_suggested(world: &mut E2eWorld) {
    const HINT: &str = "fix: rocm remote attach ";
    let said = said(world);
    let after = said
        .split_once(HINT)
        .unwrap_or_else(|| {
            panic!(
                "a withdrawn endpoint must be reported with the command that restores it:\n{said}"
            )
        })
        .1;
    let printed = after.split_whitespace().next().unwrap_or_default();
    // The id the hint names has to be the session the CLI lists, or running the
    // printed command would repair the wrong one. Read after the hint is parsed:
    // `current_session` runs `rocm remote status` again and replaces the output.
    let listed = current_session(world);
    assert_eq!(
        printed, listed,
        "the printed fix must name the listed session:\n{said}"
    );
}

#[then("the endpoint is restored without restarting the model")]
async fn then_endpoint_restored(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("Endpoint re-published"), "{said}");
    assert!(said.contains("not restarted"), "{said}");
}

#[then("the endpoint and the model are both reported stopped")]
async fn then_both_stopped(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("endpoint withdrawn: yes"), "{said}");
    assert!(said.contains("model server stopped: yes"), "{said}");
}

#[then("the machine is publishing nothing")]
async fn then_publishing_nothing(world: &mut E2eWorld) {
    let config = machine(world).exec(&["tailscale", "serve", "status", "--json"]);
    assert!(
        !config.contains("\"8000\""),
        "an endpoint was left published:\n{config}"
    );
}

#[then("the session is no longer listed")]
async fn then_session_gone(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(world, &[cmd::REMOTE, cmd::remote::STATUS], &env);
    let said = said(world);
    assert!(said.contains("No remote sessions"), "{said}");
}

#[then("the report names that machine")]
async fn then_report_names_machine(world: &mut E2eWorld) {
    let said = said(world);
    assert!(
        said.contains("Health of gpu-box"),
        "a remote report indistinguishable from a local one gets acted on against the \
         wrong computer:\n{said}"
    );
}

/// Pulls the directly-runnable `rocm services stop <id> --yes` command out of a
/// refusal message, the same copy-pasteable form `discover_started_service`
/// prints. Panics with the full message on either boundary missing, so a
/// malformed or missing hint fails loudly rather than silently matching
/// nothing.
fn extract_remote_stop_hint(output: &str) -> String {
    const START: &str = "rocm services stop ";
    const END: &str = " --yes";
    let start = output
        .find(START)
        .unwrap_or_else(|| panic!("refusal did not contain a `{START}` hint:\n{output}"));
    let after_start = &output[start..];
    let end = after_start
        .find(END)
        .unwrap_or_else(|| panic!("refusal's stop hint did not end in `{END}`:\n{output}"));
    after_start[..end + END.len()].to_owned()
}

#[then("the user is told it is already serving and given the exact command to stop it")]
async fn then_already_serving_with_stop_hint(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no remote serve rc recorded");
    let said = said(world);
    assert!(
        rc != 0,
        "serving again on an already-serving machine must be refused, but it exited 0:\n{said}"
    );
    assert!(
        said.contains("already serving"),
        "the refusal must say what it found: {said}"
    );
    // Only asserts the hint is well-formed and present here; the next step
    // proves it is also correct by actually running it.
    extract_remote_stop_hint(&said);
}

#[then("running that command on the machine stops it")]
async fn then_stop_hint_clears_the_service(world: &mut E2eWorld) {
    let hint = extract_remote_stop_hint(&said(world));
    let args: Vec<&str> = hint.split_whitespace().collect();
    let stop_output = machine(world).exec(&args);
    assert!(
        stop_output.contains("stopped"),
        "running the printed hint `{hint}` must report success:\n{stop_output}"
    );
    let listing = machine(world).exec(&["rocm", cmd::SERVICES, cmd::services::LIST, "--json"]);
    assert_eq!(
        args.len(),
        5,
        "hint must be `rocm services stop <id> --yes`, got `{hint}`"
    );
    let service_id = args[3];
    assert!(
        !listing.contains(service_id),
        "the service must be gone from the remote's own listing after running the hint:\n{listing}"
    );
}

// ── The Funnel guard ───────────────────────────────────────────────

#[given("Tailscale Funnel is allowed on port 443 of that machine")]
async fn given_funnel_allowed(world: &mut E2eWorld) {
    // Written by the machine's own Tailscale stand-in, which keys `AllowFunnel`
    // the way the daemon does, so the CLI has to read the real shape.
    machine(world).exec(&["tailscale", "funnel", "--tcp=443", "on"]);
}

#[when("the user serves a model on that machine over port 443")]
async fn when_serve_over_funnel_port(world: &mut E2eWorld) {
    let env = world.remote_env.clone();
    run_remote(
        world,
        &[
            cmd::REMOTE,
            cmd::remote::SERVE,
            "gpu-box",
            "test-model",
            "--tailnet-port",
            "443",
        ],
        &env,
    );
}

#[then("the user is told publishing is refused because Funnel is allowed on that port")]
async fn then_refused_over_funnel(world: &mut E2eWorld) {
    let said = said(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "publishing over a Funnel-exposed port went through:\n{said}"
    );
    assert!(said.contains("Tailscale Funnel allowed"), "{said}");
}

#[then("the way to turn Funnel off is named")]
async fn then_funnel_way_out_named(world: &mut E2eWorld) {
    let said = said(world);
    assert!(said.contains("tailscale funnel --tcp=443 off"), "{said}");
}

#[then("nothing was published on the machine")]
async fn then_nothing_published_on_machine(world: &mut E2eWorld) {
    // `TCPForward` is what a forward looks like in the serve config, so its
    // absence says nothing was published, whichever port it was meant for.
    let config = machine(world).exec(&["tailscale", "serve", "status", "--json"]);
    assert!(
        !config.contains("\"TCPForward\""),
        "an endpoint was published in spite of the refusal:\n{config}"
    );
}
