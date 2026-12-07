// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Central serve-port policy for the user-facing `rocm serve` verb.
//!
//! `--port` is an explicit-or-automatic *request*, not a concrete default. This
//! module turns that request into one concrete, leased port before any manifest,
//! log, endpoint key, or child process exists:
//!
//! - **Automatic** (`--port` omitted) is accepted only on the canonical default
//!   loopback host `127.0.0.1`, and scans [`AUTO_PORT_FIRST`]..=[`AUTO_PORT_LAST`]
//!   for a candidate that is neither reserved by a live managed service nor
//!   occupied on the OS.
//! - **Explicit on canonical loopback** goes through the same reservation and
//!   OS preflight, so a collision fails immediately with a clear message instead
//!   of surfacing as an engine bind error minutes into startup.
//! - **Explicit on a custom host** (`localhost`, `::1`, `0.0.0.0`, any other
//!   IPv4/IPv6 address) is passed through untouched: bind success or failure
//!   stays engine-owned, because an IPv4-loopback probe proves nothing about
//!   those addresses. Automatic is refused there rather than guessing.
//!
//! Everything downstream of this module — engine requests, service records,
//! readiness, supervision, recovery — keeps its concrete `u16` contract.

use crate::service_hints;
use anyhow::{Result, bail};
use rocm_core::{DEFAULT_LOCAL_HOST, DEFAULT_LOCAL_PORT, LoopbackPortLease};
use std::io;

/// First automatic candidate. Also the legacy well-known local endpoint, so an
/// otherwise-idle machine keeps serving on the port users already know.
pub(crate) const AUTO_PORT_FIRST: u16 = DEFAULT_LOCAL_PORT;
/// Number of candidates *after* the first one. The scanned range is inclusive on
/// both ends: `11435..=11535`, 101 candidates.
pub(crate) const AUTO_PORT_SPAN: u16 = 100;
/// Last automatic candidate.
pub(crate) const AUTO_PORT_LAST: u16 = AUTO_PORT_FIRST + AUTO_PORT_SPAN;

/// The one phrase used wherever a port must be described *before* it is
/// resolved. Defined in `rocm-dash-core`, which the Dash approval card also
/// reads, so the CLI plan output and the wizard can never drift apart in wording.
pub(crate) use rocm_dash_core::AUTO_PORT_NOTE as AUTOMATIC_PORT_DISCLOSURE;

/// What the user asked for on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PortRequest {
    /// `--port` omitted: choose an available local port.
    Auto,
    /// `--port N`: use exactly this port.
    Explicit(u16),
}

impl PortRequest {
    #[must_use]
    pub(crate) const fn from_flag(port: Option<u16>) -> Self {
        match port {
            Some(port) => Self::Explicit(port),
            None => Self::Auto,
        }
    }

    #[must_use]
    pub(crate) const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// The concrete port, when the user named one.
    #[must_use]
    pub(crate) const fn explicit(self) -> Option<u16> {
        match self {
            Self::Auto => None,
            Self::Explicit(port) => Some(port),
        }
    }
}

/// A port a live managed service still owns. Carried with its service id so a
/// collision names the thing actually holding the port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReservedPort {
    pub(crate) port: u16,
    /// The host the holding service recorded.
    pub(crate) host: String,
    pub(crate) service_id: String,
    pub(crate) status: String,
}

/// clap value parser for every user-facing `--port`.
///
/// Rejects `0` explicitly: the OS reads it as "any ephemeral port", which would
/// silently produce an endpoint nobody asked for.
///
/// # Errors
/// Returns a user-facing message for anything outside 1-65535.
pub(crate) fn parse_serve_port(value: &str) -> Result<u16, String> {
    match value.trim().parse::<u16>() {
        Ok(0) | Err(_) => Err(format!(
            "port must be a number between 1 and 65535, got '{value}'"
        )),
        Ok(port) => Ok(port),
    }
}

/// Reject an automatic request on a host this policy cannot preflight, before
/// any engine resolution or side effect happens.
///
/// # Errors
/// Fails when `--port` was omitted for anything but the canonical loopback host.
pub(crate) fn validate_port_request(host: &str, request: PortRequest) -> Result<()> {
    if request.is_auto() && !rocm_core::is_canonical_loopback_host(host) {
        bail!(
            "`rocm serve --host {host}` needs an explicit `--port <1-65535>`. Automatic port \
             selection is supported only on the default host {DEFAULT_LOCAL_HOST}, where ROCm \
             can prove a port is free before launching; on any other address the engine owns \
             the bind."
        );
    }
    Ok(())
}

/// Production bind probe: take a real `127.0.0.1:<port>` lease.
///
/// # Errors
/// Propagates the OS bind error verbatim so the caller can distinguish
/// "occupied" from "not permitted"/"not available".
pub(crate) fn loopback_bind_probe(port: u16) -> io::Result<LoopbackPortLease> {
    rocm_core::lease_loopback_port(port)
}

/// Whether two bind hosts can contend for the same port.
///
/// Hosts are compared as addresses, not spellings: whitespace, brackets and case
/// are ignored, `localhost` covers both loopback addresses, and a wildcard
/// listener covers every address it can serve — `0.0.0.0` the IPv4 ones, `::`
/// all of them (dual-stack). An IPv4 wildcard and an IPv6 address do not overlap.
fn hosts_overlap(a: &str, b: &str) -> bool {
    use std::net::IpAddr;

    fn parse(host: &str) -> Option<IpAddr> {
        host.trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse()
            .ok()
    }
    fn is_localhost(host: &str) -> bool {
        host.trim().eq_ignore_ascii_case("localhost")
    }
    fn covers(wildcard: IpAddr, other: &str) -> bool {
        match (wildcard, parse(other)) {
            (IpAddr::V6(_), _) => true,
            (IpAddr::V4(_), Some(IpAddr::V4(_))) => true,
            (IpAddr::V4(_), Some(IpAddr::V6(_))) => false,
            // A name such as `localhost` resolves to IPv4 loopback among others.
            (IpAddr::V4(_), None) => true,
        }
    }

    let (pa, pb) = (parse(a), parse(b));
    if let Some(wildcard) = pa.filter(IpAddr::is_unspecified)
        && covers(wildcard, b)
    {
        return true;
    }
    if let Some(wildcard) = pb.filter(IpAddr::is_unspecified)
        && covers(wildcard, a)
    {
        return true;
    }
    match (pa, pb) {
        (Some(x), Some(y)) => x == y,
        (Some(ip), None) if is_localhost(b) => ip.is_loopback(),
        (None, Some(ip)) if is_localhost(a) => ip.is_loopback(),
        (None, None) => a.trim().eq_ignore_ascii_case(b.trim()),
        _ => false,
    }
}

fn reserved_message(host: &str, port: u16, owner: &ReservedPort) -> String {
    format!(
        "{host}:{port} is already reserved by managed service {} ({}). Stop it with `{}`, or \
         pass a different `--port`.",
        owner.service_id,
        owner.status,
        service_hints::service_stop_hint(&owner.service_id)
    )
}

/// Turn a [`PortRequest`] into one concrete, leased port.
///
/// Callers must hold the shared managed-service allocation lock across this call
/// *and* the record publication that follows it, so a concurrent launch cannot
/// pick the same candidate between the probe and the spawn.
///
/// `probe` is injected so tests can drive deterministic OS outcomes; production
/// passes [`loopback_bind_probe`].
///
/// # Errors
/// Fails when an explicit port is reserved or occupied, when the automatic range
/// is exhausted, or when the OS reports anything other than "address in use" —
/// a permission or address-availability error must never be papered over by
/// quietly choosing a different port.
pub(crate) fn resolve_serve_port(
    host: &str,
    request: PortRequest,
    reserved: &[ReservedPort],
    probe: &mut dyn FnMut(u16) -> io::Result<LoopbackPortLease>,
) -> Result<LoopbackPortLease> {
    if !rocm_core::is_canonical_loopback_host(host) {
        // Custom host: an explicit port passes through untouched so bind success
        // or failure stays engine-owned. Automatic is refused here as well as in
        // `serve()`, because this is the shared choke point every caller reaches
        // — and it is refused by returning an error, never by panicking.
        validate_port_request(host, request)?;
        let Some(port) = request.explicit() else {
            bail!("automatic port selection is not available on host {host}");
        };
        // Bind success stays engine-owned, but a live managed service already on
        // this port on an overlapping host is refused here, not after the model
        // load. The OS probe stays canonical-only.
        if let Some(owner) = reserved
            .iter()
            .find(|entry| entry.port == port && hosts_overlap(&entry.host, host))
        {
            bail!("{}", reserved_message(host, port, owner));
        }
        return Ok(LoopbackPortLease::engine_owned(port));
    }

    match request {
        PortRequest::Explicit(port) => {
            if let Some(owner) = reserved.iter().find(|entry| entry.port == port) {
                // The "stop it" advice below is proven, not just worded: see
                // `stopping_the_reserving_record_frees_its_explicit_port_for_reuse`
                // in `service_launch/launch_transaction.rs`, which recreates the exact
                // on-disk status transition `rocm services stop` performs and confirms
                // the same explicit port then resolves. A full CLI-level E2E for this needs
                // a real GPU, since reaching this branch requires a completed
                // model/engine resolution first.
                bail!("{}", reserved_message(DEFAULT_LOCAL_HOST, port, owner));
            }
            probe(port).map_err(|error| explicit_bind_error(port, &error))
        }
        PortRequest::Auto => {
            for port in AUTO_PORT_FIRST..=AUTO_PORT_LAST {
                if reserved.iter().any(|entry| entry.port == port) {
                    continue;
                }
                match probe(port) {
                    Ok(lease) => return Ok(lease),
                    // Occupied is the only outcome that advances the scan. On
                    // Windows, a port inside an excluded range (Hyper-V, WSL,
                    // Docker) or held with exclusive-address-use fails with
                    // WSAEACCES, which Rust reports as `PermissionDenied`, not
                    // `AddrInUse` — treat it the same as occupied there.
                    Err(error) if error.kind() == io::ErrorKind::AddrInUse => {}
                    #[cfg(windows)]
                    Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {}
                    Err(error) => bail!(
                        "failed to reserve {DEFAULT_LOCAL_HOST}:{port} while choosing an \
                         automatic port: {error}"
                    ),
                }
            }
            bail!(
                "no free TCP port for {DEFAULT_LOCAL_HOST} in {AUTO_PORT_FIRST}-{AUTO_PORT_LAST}; \
                 every candidate is reserved by a live managed service or already in use. Stop an \
                 unused server with `{}`, or pass an explicit `--port`.",
                service_hints::service_action_hint("stop", "<service-id>")
            );
        }
    }
}

fn explicit_bind_error(port: u16, error: &io::Error) -> anyhow::Error {
    if error.kind() == io::ErrorKind::AddrInUse {
        return anyhow::anyhow!(
            "{DEFAULT_LOCAL_HOST}:{port} is already in use by another process. Choose a free \
             `--port`, stop the process holding it, or omit `--port` to let ROCm pick an \
             available port starting at {AUTO_PORT_FIRST}."
        );
    }
    anyhow::anyhow!("failed to reserve {DEFAULT_LOCAL_HOST}:{port}: {error}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn reserved(port: u16, service_id: &str, status: &str) -> ReservedPort {
        ReservedPort {
            port,
            host: DEFAULT_LOCAL_HOST.to_owned(),
            service_id: service_id.to_owned(),
            status: status.to_owned(),
        }
    }

    /// A probe driven by a table of scripted per-port failures. Any port absent
    /// from the table binds successfully.
    fn scripted(
        outcomes: Vec<(u16, io::ErrorKind)>,
    ) -> impl FnMut(u16) -> io::Result<LoopbackPortLease> {
        move |port| match outcomes.iter().find(|(candidate, _)| *candidate == port) {
            Some((_, kind)) => Err(io::Error::new(*kind, "scripted")),
            None => Ok(LoopbackPortLease::engine_owned(port)),
        }
    }

    #[test]
    fn port_request_distinguishes_omitted_from_explicit() {
        assert_eq!(PortRequest::from_flag(None), PortRequest::Auto);
        assert!(PortRequest::from_flag(None).is_auto());
        assert_eq!(PortRequest::from_flag(None).explicit(), None);
        assert_eq!(
            PortRequest::from_flag(Some(8000)),
            PortRequest::Explicit(8000)
        );
        assert!(!PortRequest::from_flag(Some(8000)).is_auto());
        assert_eq!(PortRequest::from_flag(Some(8000)).explicit(), Some(8000));
    }

    #[test]
    fn port_parser_rejects_zero_and_out_of_range_values() {
        assert_eq!(parse_serve_port("8000"), Ok(8000));
        assert_eq!(parse_serve_port(" 11435 "), Ok(11_435));
        assert_eq!(parse_serve_port("65535"), Ok(65_535));
        for bad in ["0", "65536", "-1", "eleven", ""] {
            let error = parse_serve_port(bad).expect_err("must be rejected");
            assert!(
                error.contains("between 1 and 65535"),
                "unexpected message for {bad:?}: {error}"
            );
        }
    }

    #[test]
    fn automatic_range_is_exactly_the_documented_window() {
        assert_eq!(AUTO_PORT_FIRST, 11_435);
        assert_eq!(AUTO_PORT_LAST, 11_535);
        assert_eq!((AUTO_PORT_FIRST..=AUTO_PORT_LAST).count(), 101);
    }

    #[test]
    fn automatic_is_refused_on_every_custom_host() {
        validate_port_request(DEFAULT_LOCAL_HOST, PortRequest::Auto).expect("canonical host is ok");
        for host in ["localhost", "::1", "0.0.0.0", "127.0.0.2", "10.0.0.5"] {
            let error = validate_port_request(host, PortRequest::Auto)
                .expect_err("automatic must be refused on a custom host");
            let message = format!("{error:#}");
            assert!(message.contains("explicit `--port"), "{message}");
            assert!(message.contains(host), "{message}");
            // An explicit port is always accepted there.
            validate_port_request(host, PortRequest::Explicit(8000))
                .expect("explicit port is valid on a custom host");
        }
    }

    #[test]
    fn custom_host_explicit_port_bypasses_the_loopback_preflight() {
        let mut probe = |_port: u16| -> io::Result<LoopbackPortLease> {
            panic!("custom hosts must not be preflighted against IPv4 loopback")
        };
        // A port reserved only on a different, specific host is passed straight
        // through: the engine owns bind on that address.
        let mut other = reserved(11_435, "svc-a", "running");
        other.host = "192.168.1.5".to_owned();
        let lease = resolve_serve_port(
            "10.0.0.7",
            PortRequest::Explicit(11_435),
            &[other],
            &mut probe,
        )
        .expect("custom host explicit port is engine-owned");
        assert_eq!(lease.port(), 11_435);
        assert!(!lease.is_held());
    }

    #[test]
    fn custom_host_explicit_port_held_on_an_overlapping_host_is_refused() {
        let mut probe = |_port: u16| -> io::Result<LoopbackPortLease> {
            panic!("custom hosts must not be preflighted against IPv4 loopback")
        };
        for (holder, requested) in [("localhost", "localhost"), ("0.0.0.0", "localhost")] {
            let mut owner = reserved(11_435, "svc-a", "running");
            owner.host = holder.to_owned();
            let error = resolve_serve_port(
                requested,
                PortRequest::Explicit(11_435),
                &[owner],
                &mut probe,
            )
            .expect_err("an overlapping live holder must refuse the port");
            let text = error.to_string();
            assert!(text.contains("svc-a"), "{holder}/{requested}: {text}");
            assert!(text.contains(&format!("{requested}:11435")), "{text}");
        }
    }

    #[test]
    fn hosts_overlap_compares_addresses_not_spellings() {
        let overlapping = [
            ("127.0.0.1", "localhost"),
            ("localhost", "127.0.0.1"),
            ("::1", "localhost"),
            ("::1", "[::1]"),
            ("[::1]", "::1"),
            ("LOCALHOST", "localhost"),
            (" localhost ", "localhost"),
            ("0.0.0.0", "10.0.0.7"),
            ("10.0.0.7", "0.0.0.0"),
            ("0.0.0.0", "localhost"),
            ("::", "10.0.0.7"),
            ("::", "::1"),
            ("[::]", "10.0.0.7"),
            ("10.0.0.7", "[::]"),
            ("0:0:0:0:0:0:0:0", "10.0.0.7"),
            ("::0", "::1"),
            ("0.0.0.0", "0.0.0.0"),
            ("0.0.0.0", "::"),
            ("::", "0.0.0.0"),
            ("::", "example.test"),
            ("example.test", "EXAMPLE.test"),
        ];
        for (a, b) in overlapping {
            assert!(hosts_overlap(a, b), "{a} should overlap {b}");
        }
        let disjoint = [
            ("192.168.1.5", "10.0.0.7"),
            ("0.0.0.0", "::1"),
            ("::1", "0.0.0.0"),
            ("10.0.0.7", "localhost"),
            ("example.test", "other.test"),
            ("127.0.0.1", "::1"),
            ("10.0.0.7", "example.test"),
            ("example.test", "10.0.0.7"),
        ];
        for (a, b) in disjoint {
            assert!(!hosts_overlap(a, b), "{a} should not overlap {b}");
        }
    }

    #[test]
    fn resolving_auto_on_a_custom_host_errors_instead_of_panicking() {
        // The choke point must refuse Auto on its own, even when a caller skipped
        // the earlier `validate_port_request` gate — as a Result, never a panic.
        let mut probe = |_port: u16| -> io::Result<LoopbackPortLease> {
            panic!("a custom host must never be preflighted")
        };
        for host in ["localhost", "::1", "0.0.0.0", "10.0.0.5"] {
            let error = resolve_serve_port(host, PortRequest::Auto, &[], &mut probe)
                .expect_err("automatic selection is not supported on a custom host");
            let message = format!("{error:#}");
            assert!(message.contains("explicit `--port"), "{message}");
            assert!(message.contains(host), "{message}");
        }
    }

    /// Dash accepts exactly the hosts the CLI treats as non-public, so a form
    /// Dash approves is never refused by the CLI for lacking
    /// `--allow-public-bind`.
    #[test]
    fn dash_loopback_hosts_match_the_clis_non_public_hosts() {
        use rocm_dash_tui::ui::serve_wizard::{LOOPBACK_HOSTS, is_loopback_host};
        for host in LOOPBACK_HOSTS {
            assert!(!rocm_core::is_public_bind_host(host), "{host}");
        }
        for host in ["LOCALHOST", "[::1]", "127.0.0.2", "0.0.0.0", "::"] {
            assert_eq!(
                is_loopback_host(host),
                !rocm_core::is_public_bind_host(host),
                "{host}"
            );
        }
    }

    /// The dashboard cannot depend on `rocm-core`, so it spells `rocm serve`'s
    /// default endpoint as a literal. It must stay the CLI's default port. The
    /// literals are asserted as well, so changing both sides together is caught
    /// and has to be a deliberate edit here.
    #[test]
    fn dash_serve_endpoint_carries_the_cli_default_port() {
        assert_eq!(
            rocm_dash_tui::llm::ROCM_SERVE_ENDPOINT,
            format!(
                "{}/v1",
                rocm_core::format_http_base_url("localhost", DEFAULT_LOCAL_PORT)
            )
        );
        assert_eq!(DEFAULT_LOCAL_PORT, 11435);
        assert_eq!(
            rocm_dash_tui::llm::ROCM_SERVE_ENDPOINT,
            "http://localhost:11435/v1"
        );
    }

    /// The serve wizard's host and custom-port text start at the CLI's
    /// defaults (the constants behind them are private to the dashboard, so
    /// this reads them through `ServeWizardState::default()`). The literals
    /// are asserted too so a change to both sides at once is caught.
    #[test]
    fn dash_serve_wizard_defaults_are_the_cli_defaults() {
        use rocm_dash_tui::ui::serve_wizard::ServeWizardState;
        let wizard = ServeWizardState::default();
        assert_eq!(wizard.host, DEFAULT_LOCAL_HOST);
        assert_eq!(wizard.port, DEFAULT_LOCAL_PORT.to_string());
        assert_eq!(wizard.host, "127.0.0.1");
        assert_eq!(wizard.port, "11435");
    }

    #[test]
    fn explicit_loopback_port_outside_the_auto_range_is_retained() {
        let mut probe = scripted(vec![]);
        let lease = resolve_serve_port(
            DEFAULT_LOCAL_HOST,
            PortRequest::Explicit(8000),
            &[],
            &mut probe,
        )
        .expect("a free explicit port is kept");
        assert_eq!(lease.port(), 8000);
    }

    #[test]
    fn explicit_loopback_port_that_is_occupied_is_rejected() {
        let mut probe = scripted(vec![(8000, io::ErrorKind::AddrInUse)]);
        let error = resolve_serve_port(
            DEFAULT_LOCAL_HOST,
            PortRequest::Explicit(8000),
            &[],
            &mut probe,
        )
        .expect_err("an occupied explicit port must fail");
        let message = format!("{error:#}");
        assert!(message.contains("127.0.0.1:8000"), "{message}");
        assert!(message.contains("already in use"), "{message}");
    }

    #[test]
    fn explicit_loopback_port_reserved_by_a_live_service_names_that_service() {
        let mut probe = |_port: u16| -> io::Result<LoopbackPortLease> {
            panic!("a reserved port must be rejected before probing")
        };
        let error = resolve_serve_port(
            DEFAULT_LOCAL_HOST,
            PortRequest::Explicit(11_435),
            &[reserved(11_435, "vllm-qwen-1", "starting")],
            &mut probe,
        )
        .expect_err("a reserved explicit port must fail");
        let message = format!("{error:#}");
        assert!(message.contains("vllm-qwen-1"), "{message}");
        assert!(message.contains("starting"), "{message}");
    }

    #[test]
    fn automatic_takes_the_first_candidate_when_it_is_free() {
        let mut probe = scripted(vec![]);
        let lease = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut probe)
            .expect("first candidate is free");
        assert_eq!(lease.port(), AUTO_PORT_FIRST);
    }

    #[test]
    fn automatic_skips_occupied_candidates_until_one_binds() {
        let mut probe = scripted(vec![
            (11_435, io::ErrorKind::AddrInUse),
            (11_436, io::ErrorKind::AddrInUse),
            (11_437, io::ErrorKind::AddrInUse),
        ]);
        let lease = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut probe)
            .expect("scan advances past occupied candidates");
        assert_eq!(lease.port(), 11_438);
    }

    #[test]
    fn automatic_skips_ports_reserved_by_live_records_without_probing_them() {
        let mut probed: Vec<u16> = Vec::new();
        let lease = {
            let mut probe = |port: u16| -> io::Result<LoopbackPortLease> {
                probed.push(port);
                Ok(LoopbackPortLease::engine_owned(port))
            };
            resolve_serve_port(
                DEFAULT_LOCAL_HOST,
                PortRequest::Auto,
                &[
                    reserved(11_435, "svc-ready", "ready"),
                    reserved(11_436, "svc-recovering", "recovering"),
                ],
                &mut probe,
            )
            .expect("scan skips reserved candidates")
        };
        assert_eq!(lease.port(), 11_437);
        assert_eq!(probed, vec![11_437]);
    }

    #[test]
    fn automatic_stops_immediately_on_a_non_collision_bind_error() {
        // `PermissionDenied` is excluded here: on Windows it is how a reserved
        // range or an exclusive-address-use holder reports occupied, so it
        // advances the scan there (see the Windows-only test below). On every
        // other platform it means what it says, and the other-platform half
        // of that behavior is covered by
        // `permission_denied_does_not_advance_the_scan_off_windows`.
        let mut probe = scripted(vec![(11_435, io::ErrorKind::AddrNotAvailable)]);
        let error = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut probe)
            .expect_err("only AddrInUse (or, on Windows, PermissionDenied) may advance the scan");
        let message = format!("{error:#}");
        assert!(message.contains("127.0.0.1:11435"), "{message}");
    }

    #[test]
    #[cfg(not(windows))]
    fn permission_denied_does_not_advance_the_scan_off_windows() {
        let mut probe = scripted(vec![(11_435, io::ErrorKind::PermissionDenied)]);
        let error = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut probe)
            .expect_err("a permission error must not be papered over by choosing another port");
        let message = format!("{error:#}");
        assert!(message.contains("127.0.0.1:11435"), "{message}");
    }

    #[test]
    #[cfg(windows)]
    fn permission_denied_advances_the_scan_on_windows() {
        // WSAEACCES (reserved range or exclusive-address-use) surfaces as
        // `PermissionDenied`, not `AddrInUse`; one such candidate must not
        // abort automatic selection on a platform #239 asks to support.
        let mut probe = scripted(vec![(11_435, io::ErrorKind::PermissionDenied)]);
        let lease = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut probe)
            .expect("the scan advances past a Windows-reserved candidate");
        assert_eq!(lease.port(), 11_436);
    }

    #[test]
    fn explicit_non_collision_bind_error_reports_host_port_and_os_detail() {
        let mut probe = |_port: u16| -> io::Result<LoopbackPortLease> {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "permission denied",
            ))
        };
        let error = resolve_serve_port(
            DEFAULT_LOCAL_HOST,
            PortRequest::Explicit(80),
            &[],
            &mut probe,
        )
        .expect_err("a privileged port must fail");
        let message = format!("{error:#}");
        assert!(message.contains("127.0.0.1:80"), "{message}");
        assert!(message.contains("permission denied"), "{message}");
    }

    #[test]
    fn automatic_exhaustion_reports_the_exact_scanned_range() {
        let probe = |_port: u16| -> io::Result<LoopbackPortLease> {
            Err(io::Error::new(io::ErrorKind::AddrInUse, "occupied"))
        };
        let mut probes = 0usize;
        let mut counting = |port: u16| {
            probes += 1;
            probe(port)
        };
        let error = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut counting)
            .expect_err("an exhausted range must fail");
        let message = format!("{error:#}");
        assert!(message.contains("11435-11535"), "{message}");
        assert_eq!(probes, 101, "every port in the inclusive window is probed");
    }

    #[test]
    fn automatic_reaches_the_last_port_of_the_window() {
        let occupied = (AUTO_PORT_FIRST..AUTO_PORT_LAST)
            .map(|port| (port, io::ErrorKind::AddrInUse))
            .collect();
        let mut probe = scripted(occupied);
        let lease = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut probe)
            .expect("the final port of the window is still tried");
        assert_eq!(lease.port(), AUTO_PORT_LAST);
    }

    #[test]
    fn automatic_selects_against_real_loopback_listeners() {
        // Real sockets, not a script: two live listeners hold the first two
        // candidates and the production probe must walk past them. The
        // candidates are remapped onto ephemeral ports so a real `rocm serve`
        // sitting in 11435-11535 on this machine can neither fail nor
        // vacuously skip the test.
        let first = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let second = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let free = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let targets = [
            first.local_addr().expect("addr").port(),
            second.local_addr().expect("addr").port(),
            free.local_addr().expect("addr").port(),
        ];
        drop(free);
        let mut probe = |candidate: u16| {
            let index = usize::from(candidate - AUTO_PORT_FIRST);
            loopback_bind_probe(targets[index.min(targets.len() - 1)])
        };
        let lease = resolve_serve_port(DEFAULT_LOCAL_HOST, PortRequest::Auto, &[], &mut probe)
            .expect("the third candidate is free");
        assert_eq!(lease.port(), targets[2], "must walk past both held ports");
        assert!(lease.is_held(), "the production probe must hold the socket");
        drop((first, second));
    }
}
