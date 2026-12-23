// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A loopback HTTPS file server whose certificate the machine does not trust,
//! for the scenario that shows what the CLI says when a network re-signs HTTPS.
//!
//! The certificates are made by the `openssl` command-line tool and the server
//! is `openssl s_server -WWW`, run as a child process, so the suite gains no
//! TLS crate. The server certificate is a leaf issued by a private CA, as a
//! TLS-inspecting proxy presents one: a CA certificate used directly as the
//! server certificate fails with a different error (`CaUsedAsEndEntity`), not
//! the `UnknownIssuer` this fixture exists to produce. The CA's PEM file is what
//! `SSL_CERT_FILE` names to make the leaf trusted.
//!
//! `s_server -WWW` answers a request for a folder (a URL ending in `/`) with
//! a line saying it is a folder, never with the folder's `index.html`, so a
//! client that reads folder URLs gets no page from it. What the server proves is
//! the handshake: it logs the alert a client sends when it refuses the
//! certificate, and [`TlsFixtureServer::certificate_rejections`] counts them.
//!
//! A host without `openssl` fails the scenario that asks for it, naming the
//! tool; nothing skips silently. The unit tests of the command lines need no
//! `openssl`; the tests that run the real tool return early, with a message on
//! stderr, when it cannot be run.

use std::ffi::OsString;
use std::fs::File;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const OPENSSL: &str = "openssl";
const CA_KEY: &str = "ca.key";
const CA_PEM: &str = "ca.pem";
const LEAF_KEY: &str = "leaf.key";
const LEAF_REQUEST: &str = "leaf.csr";
const LEAF_EXTENSIONS: &str = "leaf.ext";
const LEAF_PEM: &str = "leaf.pem";
const SERVER_LOG: &str = "tls-server.log";

/// How long the server gets to accept its first connection.
const READY_TIMEOUT: Duration = Duration::from_secs(5);
const READY_POLL: Duration = Duration::from_millis(50);
/// How long a reader waits for the server to log an alert it was sent.
pub const REJECTION_LOG_TIMEOUT: Duration = Duration::from_secs(3);

/// What the leaf certificate carries: the loopback address the CLI connects to
/// and a server-auth usage, with no CA rights.
const LEAF_EXTENSION_LINES: &str = "subjectAltName=IP:127.0.0.1,DNS:localhost\nbasicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n";

/// A running `openssl s_server` serving a directory over HTTPS. The child is
/// killed on drop, which also runs when a scenario step panics.
#[derive(Debug)]
pub struct TlsFixtureServer {
    child: Child,
    port: u16,
    ca_pem: PathBuf,
    log: PathBuf,
}

impl TlsFixtureServer {
    /// Makes a CA and a leaf certificate under `dir`, then serves `served` over
    /// HTTPS on loopback `port` until dropped.
    ///
    /// `port` is a candidate the caller found free a moment ago, so a failure to
    /// start can mean it was taken: the caller retries with another.
    ///
    /// Blocks: it runs subprocesses and polls for readiness, so an async caller
    /// runs it under `spawn_blocking`, as `build_gzip_tarball` in
    /// `paced_download.rs` does for `tar`.
    ///
    /// # Errors
    /// Names the step that failed: `openssl` missing or failing, the server not
    /// starting, or not accepting a connection within [`READY_TIMEOUT`].
    pub fn start(dir: &Path, served: &Path, port: u16) -> Result<Self, String> {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
        let ca_key = dir.join(CA_KEY);
        let ca_pem = dir.join(CA_PEM);
        let leaf_key = dir.join(LEAF_KEY);
        let leaf_request = dir.join(LEAF_REQUEST);
        let leaf_extensions = dir.join(LEAF_EXTENSIONS);
        let leaf_pem = dir.join(LEAF_PEM);
        std::fs::write(&leaf_extensions, LEAF_EXTENSION_LINES)
            .map_err(|e| format!("failed to write {}: {e}", leaf_extensions.display()))?;

        for args in [
            ca_args(&ca_key, &ca_pem),
            leaf_request_args(&leaf_key, &leaf_request),
            leaf_signing_args(&leaf_request, &ca_pem, &ca_key, &leaf_extensions, &leaf_pem),
        ] {
            run_tool(OPENSSL, &args, dir)?;
        }

        let log_path = dir.join(SERVER_LOG);
        let log = File::create(&log_path)
            .map_err(|e| format!("failed to create {}: {e}", log_path.display()))?;
        let log_for_stderr = log
            .try_clone()
            .map_err(|e| format!("failed to share {}: {e}", log_path.display()))?;
        // `-WWW` serves files relative to the working directory.
        let child = Command::new(OPENSSL)
            .args(server_args(port, &leaf_pem, &leaf_key))
            .current_dir(served)
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(log_for_stderr)
            .spawn()
            .map_err(|e| missing_tool_message(OPENSSL, &e))?;
        let mut server = Self {
            child,
            port,
            ca_pem,
            log: log_path.clone(),
        };
        server.wait_until_accepting(&log_path)?;
        Ok(server)
    }

    /// `https://127.0.0.1:<port>`, with no trailing slash.
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("https://127.0.0.1:{}", self.port)
    }

    /// The PEM file of the CA that issued the server certificate.
    #[must_use]
    pub fn ca_pem(&self) -> &Path {
        &self.ca_pem
    }

    /// How many clients have refused the server's certificate, which each tell
    /// the server by an `unknown ca` alert it writes to its log.
    #[must_use]
    pub fn certificate_rejections(&self) -> usize {
        rejections_in(&read_log(&self.log))
    }

    /// [`Self::certificate_rejections`], once it reaches `at_least` or `timeout`
    /// passes: the server logs an alert a moment after the client that sent it
    /// has given up, so a reader that follows the client at once can be early.
    #[must_use]
    pub async fn wait_for_certificate_rejections(
        &self,
        at_least: usize,
        timeout: Duration,
    ) -> usize {
        let deadline = Instant::now() + timeout;
        loop {
            let seen = self.certificate_rejections();
            if seen >= at_least || Instant::now() >= deadline {
                return seen;
            }
            tokio::time::sleep(READY_POLL).await;
        }
    }

    fn wait_until_accepting(&mut self, log_path: &Path) -> Result<(), String> {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let deadline = Instant::now() + READY_TIMEOUT;
        loop {
            self.fail_if_exited(log_path)?;
            if TcpStream::connect_timeout(&address, READY_POLL).is_ok() {
                // Another process holding the candidate port would also accept:
                // a server that lost the bind exits within moments of starting.
                std::thread::sleep(READY_POLL);
                return self.fail_if_exited(log_path);
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "the HTTPS test server did not accept a connection on {address} within {READY_TIMEOUT:?}; its log:\n{}",
                    read_log(log_path)
                ));
            }
            std::thread::sleep(READY_POLL);
        }
    }

    fn fail_if_exited(&mut self, log_path: &Path) -> Result<(), String> {
        match self.child.try_wait() {
            Ok(None) => Ok(()),
            Ok(Some(status)) => Err(format!(
                "the HTTPS test server exited with {status} before serving; its log:\n{}",
                read_log(log_path)
            )),
            Err(e) => Err(format!("failed to check the HTTPS test server: {e}")),
        }
    }
}

impl Drop for TlsFixtureServer {
    fn drop(&mut self) {
        // Already gone is fine: this only has to leave no server behind.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The lines of a server log that report a client's `unknown ca` alert.
fn rejections_in(log: &str) -> usize {
    log.lines()
        .filter(|line| line.contains("alert unknown ca"))
        .count()
}

fn read_log(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| format!("(unreadable: {e})"))
}

fn missing_tool_message(tool: &str, error: &std::io::Error) -> String {
    format!(
        "this scenario needs the `{tool}` command-line tool to make a test certificate authority and serve HTTPS, and it could not be run: {error}"
    )
}

/// Runs `program` in `cwd`, returning an error that names the tool when it
/// cannot be started and quotes its stderr when it fails.
fn run_tool(program: &str, args: &[OsString], cwd: &Path) -> Result<(), String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| missing_tool_message(program, &e))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "`{program} {}` exited with {}:\n{}",
        args.iter()
            .map(|arg| arg.to_string_lossy())
            .collect::<Vec<_>>()
            .join(" "),
        output.status,
        String::from_utf8_lossy(&output.stderr)
    ))
}

fn os(text: &str) -> OsString {
    OsString::from(text)
}

/// A self-signed CA certificate that may sign others and does nothing else.
fn ca_args(key: &Path, pem: &Path) -> Vec<OsString> {
    vec![
        os("req"),
        os("-x509"),
        os("-newkey"),
        os("ec"),
        os("-pkeyopt"),
        os("ec_paramgen_curve:prime256v1"),
        os("-nodes"),
        os("-keyout"),
        key.into(),
        os("-out"),
        pem.into(),
        os("-subj"),
        os("/CN=Test Inspection CA"),
        os("-days"),
        os("2"),
        os("-addext"),
        os("basicConstraints=critical,CA:TRUE"),
        os("-addext"),
        os("keyUsage=critical,keyCertSign,cRLSign"),
    ]
}

fn leaf_request_args(key: &Path, request: &Path) -> Vec<OsString> {
    vec![
        os("req"),
        os("-newkey"),
        os("ec"),
        os("-pkeyopt"),
        os("ec_paramgen_curve:prime256v1"),
        os("-nodes"),
        os("-keyout"),
        key.into(),
        os("-out"),
        request.into(),
        os("-subj"),
        os("/CN=localhost"),
    ]
}

fn leaf_signing_args(
    request: &Path,
    ca_pem: &Path,
    ca_key: &Path,
    extensions: &Path,
    out: &Path,
) -> Vec<OsString> {
    vec![
        os("x509"),
        os("-req"),
        os("-in"),
        request.into(),
        os("-CA"),
        ca_pem.into(),
        os("-CAkey"),
        ca_key.into(),
        os("-CAcreateserial"),
        os("-out"),
        out.into(),
        os("-days"),
        os("2"),
        os("-extfile"),
        extensions.into(),
    ]
}

fn server_args(port: u16, cert: &Path, key: &Path) -> Vec<OsString> {
    vec![
        os("s_server"),
        os("-accept"),
        // A bare port makes `s_server` listen on every interface, which would expose the
        // fixture's files to other machines that can reach the runner.
        format!("127.0.0.1:{port}").into(),
        os("-cert"),
        cert.into(),
        os("-key"),
        key.into(),
        os("-WWW"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(args: &[OsString]) -> Vec<String> {
        args.iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
    }

    fn value_after<'a>(args: &'a [String], flag: &str) -> &'a str {
        let at = args
            .iter()
            .position(|arg| arg == flag)
            .unwrap_or_else(|| panic!("{flag} is not in {args:?}"));
        &args[at + 1]
    }

    #[test]
    fn the_authority_may_sign_and_the_leaf_may_not() {
        // A CA certificate served directly fails with `CaUsedAsEndEntity`, not
        // `UnknownIssuer`, so the two roles must stay apart.
        let ca = texts(&ca_args(Path::new("ca.key"), Path::new("ca.pem")));
        assert!(ca.contains(&"basicConstraints=critical,CA:TRUE".to_owned()));
        assert_eq!(value_after(&ca, "-out"), "ca.pem");
        assert!(LEAF_EXTENSION_LINES.contains("basicConstraints=CA:FALSE"));
        assert!(!LEAF_EXTENSION_LINES.contains("CA:TRUE"));
        assert!(LEAF_EXTENSION_LINES.contains("IP:127.0.0.1"));
    }

    #[test]
    fn the_leaf_is_signed_by_the_authority_and_not_by_itself() {
        let signing = texts(&leaf_signing_args(
            Path::new("leaf.csr"),
            Path::new("ca.pem"),
            Path::new("ca.key"),
            Path::new("leaf.ext"),
            Path::new("leaf.pem"),
        ));
        assert_eq!(value_after(&signing, "-CA"), "ca.pem");
        assert_eq!(value_after(&signing, "-CAkey"), "ca.key");
        assert_eq!(value_after(&signing, "-out"), "leaf.pem");
    }

    #[test]
    fn the_server_listens_on_the_given_port_and_serves_files() {
        let server = texts(&server_args(
            4433,
            Path::new("leaf.pem"),
            Path::new("leaf.key"),
        ));
        assert_eq!(value_after(&server, "-accept"), "127.0.0.1:4433");
        assert_eq!(value_after(&server, "-cert"), "leaf.pem");
        assert_eq!(value_after(&server, "-key"), "leaf.key");
        assert!(server.contains(&"-WWW".to_owned()));
    }

    #[test]
    fn a_rejection_is_the_unknown_ca_alert_line_of_the_log() {
        let log = "ACCEPT\n\
            80:error:0A000126:SSL routines:ssl3_read_n:unexpected eof while reading:x.c:316:\n\
            80:error:0A000418:SSL routines:ssl3_read_bytes:tlsv1 alert unknown ca:x.c:1599:SSL alert number 48\n\
            FILE:current/page.txt\n";
        assert_eq!(rejections_in(log), 1);
        assert_eq!(rejections_in("ACCEPT\nFILE:current/page.txt\n"), 0);
    }

    #[test]
    fn a_missing_tool_is_named() {
        let error = run_tool("no-such-tool-for-the-tls-fixture", &[], Path::new("."))
            .expect_err("a tool that does not exist cannot run");
        assert!(
            error.contains("no-such-tool-for-the-tls-fixture")
                && error.contains("could not be run"),
            "{error}"
        );
    }

    #[test]
    fn a_failing_tool_has_its_arguments_and_stderr_quoted() {
        if Command::new(OPENSSL).arg("version").output().is_err() {
            eprintln!("skipped: the openssl command-line tool is not available on this host");
            return;
        }
        let args = [os("x509"), os("-in"), os("no-such-certificate.pem")];
        let error = run_tool(OPENSSL, &args, Path::new("."))
            .expect_err("openssl cannot read a certificate that is not there");
        assert!(
            error.contains("x509 -in no-such-certificate.pem"),
            "{error}"
        );
        assert!(error.contains("exited with"), "{error}");
    }

    /// An IPv4 address of this host that is not loopback, found by asking the
    /// kernel which source it would use for a documentation address (nothing is
    /// sent); `None` on a host with no route.
    fn non_loopback_local_address() -> Option<Ipv4Addr> {
        let socket = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
        socket.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
        match socket.local_addr().ok()?.ip() {
            std::net::IpAddr::V4(address) if !address.is_loopback() => Some(address),
            _ => None,
        }
    }

    /// Runs the real tool; returns early where it is absent.
    #[test]
    fn a_started_server_accepts_connections_issues_its_leaf_from_the_authority_and_stops_on_drop() {
        if Command::new(OPENSSL).arg("version").output().is_err() {
            eprintln!("skipped: the openssl command-line tool is not available on this host");
            return;
        }
        let dir = tempfile::tempdir().expect("failed to create temp dir");
        let served = dir.path().join("served");
        std::fs::create_dir_all(&served).expect("failed to create served dir");
        let port = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("failed to find a free port")
            .local_addr()
            .expect("no local address")
            .port();

        let server = TlsFixtureServer::start(&dir.path().join("certs"), &served, port)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(server.base_url(), format!("https://127.0.0.1:{port}"));
        let ca = std::fs::read_to_string(server.ca_pem()).expect("no CA file");
        assert!(ca.starts_with("-----BEGIN CERTIFICATE-----"), "{ca}");

        // The proof that `server_args` binds loopback only, which the argument test
        // pins as a string: a bare port listens on every interface and accepts here.
        match non_loopback_local_address() {
            Some(address) => assert!(
                TcpStream::connect_timeout(&SocketAddr::from((address, port)), READY_POLL).is_err(),
                "the server accepted a connection on {address}, which is not loopback"
            ),
            None => eprintln!("skipped the loopback-only check: no non-loopback address"),
        }

        let verified = Command::new(OPENSSL)
            .arg("verify")
            .arg("-CAfile")
            .arg(server.ca_pem())
            .arg(dir.path().join("certs").join(LEAF_PEM))
            .output()
            .expect("failed to run openssl verify");
        assert!(
            verified.status.success(),
            "the leaf is not issued by the authority: {}",
            String::from_utf8_lossy(&verified.stdout)
        );

        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        drop(server);
        let deadline = Instant::now() + Duration::from_secs(2);
        while TcpStream::connect_timeout(&address, READY_POLL).is_ok() {
            assert!(
                Instant::now() < deadline,
                "the server still accepted connections after it was dropped"
            );
            std::thread::sleep(READY_POLL);
        }
    }

    /// Runs the real tool; returns early where it is absent.
    #[tokio::test]
    async fn a_client_trusting_the_authority_reads_a_file_and_one_that_does_not_is_refused() {
        if Command::new(OPENSSL).arg("version").output().is_err() {
            eprintln!("skipped: the openssl command-line tool is not available on this host");
            return;
        }
        let dir = tempfile::tempdir().expect("failed to create temp dir");
        let served = dir.path().join("served");
        std::fs::create_dir_all(served.join("current")).expect("failed to create served dir");
        std::fs::write(served.join("current").join("page.txt"), "served-file")
            .expect("failed to write the page");
        let port = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("failed to find a free port")
            .local_addr()
            .expect("no local address")
            .port();
        let server = TlsFixtureServer::start(&dir.path().join("certs"), &served, port)
            .unwrap_or_else(|e| panic!("{e}"));
        let url = format!("{}/current/page.txt", server.base_url());

        let untrusting = reqwest::get(&url).await;
        assert!(
            untrusting.is_err(),
            "a client with no extra certificate read the page"
        );
        assert_eq!(
            server
                .wait_for_certificate_rejections(1, REJECTION_LOG_TIMEOUT)
                .await,
            1,
            "the server never logged the client refusing its certificate"
        );
        let authority =
            reqwest::Certificate::from_pem(&std::fs::read(server.ca_pem()).expect("no CA file"))
                .expect("the CA file is not a certificate");
        let body = reqwest::Client::builder()
            .add_root_certificate(authority)
            .build()
            .expect("failed to build the client")
            .get(&url)
            .send()
            .await
            .unwrap_or_else(|e| panic!("a client trusting the authority was refused: {e:?}"))
            .text()
            .await
            .expect("no body");
        assert_eq!(body, "served-file");
        assert_eq!(
            server.certificate_rejections(),
            1,
            "a client that trusts the authority was logged as refusing the certificate"
        );
    }
}
