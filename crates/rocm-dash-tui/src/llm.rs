// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Chat LLM configuration: a pure precedence resolver plus a std-only TCP liveness probe.
//!
//! No HTTP client here — the Rig-built `AgentClient`
//! lives in `agent/clients.rs`. Keeping detection in the TUI crate preserves the
//! core's render/async-free boundary.
//!
//! Also owns the pure gates (`is_http_endpoint`, `is_local_http_endpoint`) that decide which
//! configured endpoint the Chat tab's liveness check may ask.

use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// Probed-default endpoint: the local OpenAI-compatible serving endpoint the
/// dashboard already watches. Used only when no URL is configured anywhere.
///
/// The `/v1` suffix is required: the Rig OpenAI client appends `chat/completions`
/// directly to `base_url` (`base_url + "/" + path`), so a base without `/v1`
/// POSTs to `/chat/completions` and a vLLM/Lemonade server answers `404 Not
/// Found`. Matches the `/v1` convention of `VLLM_ENDPOINT` / `LEMONADE_ENDPOINT`
/// (those use `localhost`; `127.0.0.1` is the unambiguous IPv4 loopback and
/// matches the live endpoint asserted in `agent/clients.rs`).
pub const DEFAULT_CHAT_BASE_URL: &str = "http://127.0.0.1:8000/v1";

/// Fallback model name when none is configured. Many local endpoints ignore
/// the model field or expose a single model, so a neutral default is safe.
pub const DEFAULT_CHAT_MODEL: &str = "local-model";

/// Short, one-shot probe budget so detection never stalls TUI startup.
pub const PROBE_TIMEOUT: Duration = Duration::from_millis(300);

/// Fully-resolved chat endpoint configuration. `api_key` is sourced from the
/// environment only — never from TOML/CLI/source (see `main.rs`).
#[derive(Clone, PartialEq, Eq)]
pub struct LlmConfig {
    pub base_url: String,
    pub model: String,
    /// Whether something actually named `model`.
    ///
    /// True when the user configured it or the endpoint reported it; false
    /// when [`DEFAULT_CHAT_MODEL`] stands in for one nobody supplied.
    ///
    /// Carried rather than recovered by comparing `model` against the constant:
    /// a server may legitimately serve a model called `local-model`, and the
    /// comparison cannot tell that apart from the stand-in. The Chat tab
    /// captions an unnamed model differently, so getting this wrong misreports
    /// the session.
    pub model_named: bool,
    pub api_key: Option<String>,
    /// Custom auth header NAME (e.g. `Ocp-Apim-Subscription-Key`). When set, the
    /// `api_key` value is sent in this header instead of `Authorization: Bearer`.
    pub auth_header: Option<String>,
}

impl std::fmt::Debug for LlmConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("model_named", &self.model_named)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("auth_header", &self.auth_header)
            .finish()
    }
}

/// Resolve the chat endpoint by precedence: **CLI > config > env > probed
/// default**, returning `None` when nothing is available (no URL from any tier
/// and the default endpoint is not reachable).
///
/// Pure — all I/O (env reads, the TCP probe) happens at the call site and is
/// passed in. This is the single source of precedence truth and the unit-test
/// anchor. `cli_*` carries the CLI value already merged over config in the
/// `rocm` binary (so `cfg_*` is typically `None` at runtime); the separate
/// `cfg_*` params keep every tier independently testable.
#[allow(clippy::too_many_arguments)]
pub fn resolve_llm_config(
    cli_url: Option<&str>,
    cli_model: Option<&str>,
    cfg_url: Option<&str>,
    cfg_model: Option<&str>,
    env_key: Option<&str>,
    env_url: Option<&str>,
    auth_header: Option<&str>,
    probe_ok: bool,
) -> Option<LlmConfig> {
    // base_url precedence: CLI > config > env > probed-default (gated by probe).
    let base_url = cli_url
        .or(cfg_url)
        .or(env_url)
        .map(str::to_string)
        .or_else(|| probe_ok.then(|| DEFAULT_CHAT_BASE_URL.to_string()))?;

    // model precedence: CLI > config > built-in default.
    let named = cli_model.or(cfg_model);
    let model = named.map_or_else(|| DEFAULT_CHAT_MODEL.to_string(), str::to_string);

    // Loopback base_urls talk to a local server that needs no gateway auth;
    // never attach a cloud subscription-key header/api_key to them (prevents a
    // startup-configured local endpoint from leaking a cloud credential).
    //
    // `may_be_loopback_host`, not `is_loopback_host`: this gate has to be wrong
    // in the other direction from the liveness probe's. Missing a loopback
    // spelling here *sends* the credential, so every numeric form a resolver
    // expands into 127.0.0.0/8 counts, `127.1` included.
    let may_be_loopback =
        parse_host_port(&base_url).is_some_and(|(host, _)| may_be_loopback_host(&host));

    // Make the stripping debuggable: a user pointing at an authenticating local
    // proxy will otherwise see 401s with no on-host signal. Only warn when there
    // was actually a credential to discard.
    if may_be_loopback && (env_key.is_some() || auth_header.is_some()) {
        tracing::warn!(
            %base_url,
            "loopback endpoint: discarding configured api_key/auth_header (local servers use no gateway auth)"
        );
    }

    Some(LlmConfig {
        base_url,
        model,
        model_named: named.is_some(),
        api_key: if may_be_loopback {
            None
        } else {
            env_key.map(str::to_string)
        },
        auth_header: if may_be_loopback {
            None
        } else {
            auth_header.map(str::to_string)
        },
    })
}

/// Parse `host` and `port` out of an OpenAI-style base URL. Tolerates a
/// missing scheme and trailing path; defaults the port from the scheme
/// (`https` → 443, otherwise 80). Pure — no DNS, no connection.
pub fn parse_host_port(base_url: &str) -> Option<(String, u16)> {
    let trimmed = base_url.trim();
    let (scheme, rest) = match trimmed.split_once("://") {
        Some((s, r)) => (s, r),
        None => ("http", trimmed),
    };
    // Drop any path/query after the authority.
    let authority = rest.split(['/', '?']).next().unwrap_or(rest);
    if authority.is_empty() {
        return None;
    }
    let default_port = if scheme.eq_ignore_ascii_case("https") {
        443
    } else {
        80
    };
    // Bracketed IPv6 authority: `[host]` or `[host]:port`. Must be handled
    // before the `rsplit_once(':')` fallback, which would otherwise split
    // *inside* the address (e.g. `[::1]` → host `[:`, port `1]`) and fail,
    // making a portless `[::1]` look like a non-loopback host.
    if let Some(after_open) = authority.strip_prefix('[') {
        let (host, after_close) = after_open.split_once(']')?;
        if host.is_empty() {
            return None;
        }
        let port = match after_close.strip_prefix(':') {
            Some(port_str) => port_str.parse::<u16>().ok()?,
            None if after_close.is_empty() => default_port,
            None => return None,
        };
        return Some((host.to_string(), port));
    }
    match authority.rsplit_once(':') {
        Some((host, port_str)) if !host.is_empty() => {
            let port = port_str.parse::<u16>().ok()?;
            Some((host.to_string(), port))
        }
        _ => Some((authority.to_string(), default_port)),
    }
}

/// True when `host` is a loopback address.
///
/// Expects a bare host as returned by [`parse_host_port`], which strips the
/// brackets from a bracketed IPv6 authority. Matches `localhost`
/// (case-insensitive) and anything that parses as an IP address which
/// [`std::net::IpAddr::is_loopback`] accepts — `127.0.0.0/8` and `::1` — plus
/// the IPv4-mapped spelling of a v4 loopback, `::ffff:127.0.0.1`.
///
/// That last one has to be spelled out because `Ipv6Addr::is_loopback` matches
/// only the literal `::1`: the mapped form parses as a valid, *distinct* v6
/// address, while its traffic reaches 127.0.0.1 like every other spelling of
/// it. Both consumers would otherwise answer the wrong way about a host that
/// genuinely is this machine — the probe would skip an endpoint it could have
/// asked, and [`resolve_llm_config`] would leave a cloud credential pointed at
/// the user's own loopback service.
///
/// Not the same question as
/// [`is_loopback_host`](crate::ui::serve_wizard::is_loopback_host), and so
/// deliberately not the same answer: that one is an exact-string allowlist
/// pinned to the CLI's `--allow-public-bind` spellings, deciding what the
/// serve form may bind without confirmation, where this one parses the address
/// because it gates outbound traffic. `127.0.0.2` is loopback here and not
/// there.
///
/// **The parse is what makes this safe to gate outbound traffic on.** A
/// `starts_with("127.")` test also matches `127.0.0.1.evil.com`: an ordinary
/// registrable name whose owner decides what it resolves to, and nothing about
/// it is local. [`is_local_http_endpoint`] turns this answer into a real HTTP
/// request, so a false positive there is a request to somebody else's server.
/// Shorthand spellings a resolver would expand (`127.1`) are not loopback here
/// either: for an outbound consumer that is the conservative direction, since
/// the check is withheld rather than aimed at something unverified. **That is
/// only conservative for a consumer whose false negative costs a request.** The
/// credential rule in [`resolve_llm_config`] is the mirror image and uses
/// [`may_be_loopback_host`] instead — see there.
pub(crate) fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<std::net::IpAddr>().is_ok_and(|ip| match ip {
            std::net::IpAddr::V4(v4) => v4.is_loopback(),
            std::net::IpAddr::V6(v6) => {
                v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
            }
        })
}

/// True when `host` *could* be a loopback address: the gate for **withholding
/// a credential**, which fails in the opposite direction from
/// [`is_loopback_host`].
///
/// A host [`is_loopback_host`] misses is simply not probed — a missed request.
/// A host the credential rule in [`resolve_llm_config`] misses keeps its
/// configured `api_key`/`auth_header`, and that credential is then attached to
/// every chat turn with the engine on this machine. So the two gates cannot be
/// the same function, and `127.1` is the case that separates them:
/// `IpAddr::from_str` rejects it (std requires the full dotted quad) while
/// `getaddrinfo` expands it to `127.0.0.1`, so a user who spells their local
/// endpoint that way is talking to loopback and must not have a cloud key sent
/// there.
///
/// This therefore accepts, on top of everything [`is_loopback_host`] does, the
/// historical `inet_aton` numeric forms that land in `127.0.0.0/8` — `127.1`,
/// `127.0.1`, `2130706433`, `0x7f000001`, `0177.0.0.1`. Every label must be
/// numeric, so a registrable name merely *spelled* like one
/// (`127.0.0.1.evil.com`, `127.1.evil.com`) stays remote and keeps the
/// credential that was configured for it. Pure — no DNS.
///
/// A single trailing dot is the DNS root and is dropped first: `localhost.`
/// and `127.0.0.1.` reach the same server as the undotted spellings, so the
/// credential has to come off for them too.
pub(crate) fn may_be_loopback_host(host: &str) -> bool {
    let host = host.strip_suffix('.').unwrap_or(host);
    is_loopback_host(host) || inet_aton_ipv4(host).is_some_and(|ip| ip.is_loopback())
}

/// Parse the historical `inet_aton` IPv4 spellings that `IpAddr::from_str`
/// rejects: one to four numeric parts, where the final part spans whatever
/// octets the leading parts left, each part decimal, octal (leading `0`) or
/// hex (leading `0x`).
///
/// Returns `None` for anything carrying a non-numeric label, so it can never
/// widen a *name* into an address.
fn inet_aton_ipv4(host: &str) -> Option<std::net::Ipv4Addr> {
    let mut parts: Vec<u32> = Vec::with_capacity(4);
    for label in host.split('.') {
        if parts.len() == 4 {
            return None;
        }
        parts.push(parse_c_integer(label)?);
    }
    let last = parts.pop()?;
    if parts.iter().any(|leading| *leading > 255) {
        return None;
    }
    // The last part fills every octet the leading ones did not: `127.1` is
    // `127.0.0.1`, and a lone `2130706433` is the whole address.
    let addr = match parts.as_slice() {
        [] => last,
        [a] if last <= 0x00ff_ffff => (a << 24) | last,
        [a, b] if last <= 0x0000_ffff => (a << 24) | (b << 16) | last,
        [a, b, c] if last <= 0xff => (a << 24) | (b << 16) | (c << 8) | last,
        _ => return None,
    };
    Some(std::net::Ipv4Addr::from(addr))
}

/// Parse one `inet_aton` label: `0x`-prefixed hex, `0`-prefixed octal, or
/// decimal. Empty is `None`, so `127..1` is not an address.
fn parse_c_integer(label: &str) -> Option<u32> {
    let (radix, digits) = match label
        .strip_prefix("0x")
        .or_else(|| label.strip_prefix("0X"))
    {
        Some(hex) => (16, hex),
        None => match label.strip_prefix('0') {
            Some(octal) if !octal.is_empty() => (8, octal),
            _ => (10, label),
        },
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    u32::from_str_radix(digits, radix).ok()
}

/// Whether `base_url` names something an HTTP request could reach.
///
/// Not every configured chat backend is an HTTP endpoint. The offline demo
/// backend (`--chat-mock`) is configured with `mock://offline-demo`, which
/// names no server at all, so a request to it cannot fail for any reason worth
/// reporting — a liveness rule that asked it anyway would read the failure as
/// the served model having stopped.
///
/// A missing scheme counts as HTTP, matching [`parse_host_port`], so an
/// endpoint a user configured as `127.0.0.1:8000/v1` is still checked rather
/// than silently exempted. Pure — no DNS, no connection; whether anything is
/// *listening* is [`probe_endpoint`]'s question.
pub(crate) fn is_http_endpoint(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    let scheme_is_http = match trimmed.split_once("://") {
        Some((scheme, _)) => {
            scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
        }
        None => true,
    };
    scheme_is_http && parse_host_port(trimmed).is_some()
}

/// Whether `base_url` names an HTTP endpoint served by this machine.
///
/// [`is_http_endpoint`] plus [`is_loopback_host`]: the liveness check sends no
/// credential, so it is scoped to an endpoint the dashboard can ask without
/// putting unsolicited, unauthenticated traffic on somebody else's server. A
/// remote gateway configured under the `Local` provider slot is a supported
/// setup, and it is deliberately *not* asked.
///
/// Pure — no DNS, so a hostname that happens to resolve to a loopback address
/// does not count, and neither does one merely *spelled* like one
/// (`127.0.0.1.evil.com`): [`is_loopback_host`] parses rather than prefix-matches
/// for exactly that reason. That is the conservative direction: it withholds the
/// check from an endpoint rather than probing one it should not.
pub(crate) fn is_local_http_endpoint(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    is_http_endpoint(trimmed)
        && parse_host_port(trimmed).is_some_and(|(host, _)| is_loopback_host(&host))
}

/// Best-effort TCP liveness probe for a candidate endpoint.
///
/// Returns `true` only if a connection to the parsed host:port succeeds within `timeout`.
/// Never panics; any parse/DNS/connect failure yields `false`.
pub fn probe_endpoint(base_url: &str, timeout: Duration) -> bool {
    let Some((host, port)) = parse_host_port(base_url) else {
        return false;
    };
    let Ok(addrs) = (host.as_str(), port).to_socket_addrs() else {
        return false;
    };
    for addr in addrs {
        if TcpStream::connect_timeout(&addr, timeout).is_ok() {
            return true;
        }
    }
    false
}

/// Probe `candidates` (in priority order) concurrently and return the
/// highest-priority one that answered.
///
/// Split out from [`detect_local_endpoint`] so priority-order behavior is
/// testable against OS-assigned ephemeral ports instead of the real
/// well-known ports, which may be occupied by an unrelated ambient listener
/// on the machine running the test. Probing all candidates in parallel
/// (rather than sequentially) bounds the worst case (no server listening) to
/// one [`PROBE_TIMEOUT`] instead of one per candidate. TCP-only (no HTTP);
/// never blocks longer than [`PROBE_TIMEOUT`] total.
fn probe_first_reachable<'a, P>(candidates: &[&'a str], probe: P) -> Option<&'a str>
where
    P: Fn(&str, Duration) -> bool + Sync,
{
    std::thread::scope(|scope| {
        // The collect is load-bearing, not needless: every probe must be
        // *spawned* before any is *joined*, or they run one at a time and the
        // whole point (bounding total latency to one PROBE_TIMEOUT) is lost.
        #[allow(clippy::needless_collect)]
        let handles: Vec<_> = candidates
            .iter()
            .map(|ep| (*ep, scope.spawn(|| probe(ep, PROBE_TIMEOUT))))
            .collect();
        handles
            .into_iter()
            .find_map(|(ep, handle)| handle.join().unwrap_or(false).then_some(ep))
    })
}

/// Lemonade's default OpenAI-compatible endpoint.
const LEMONADE_ENDPOINT: &str = "http://localhost:13305/v1";
/// vLLM's conventional OpenAI-compatible endpoint.
const VLLM_ENDPOINT: &str = "http://localhost:8000/v1";
/// `rocm serve`'s (non-managed) default vLLM endpoint.
///
/// The port mirrors `rocm_core::DEFAULT_LOCAL_PORT`; duplicated as a literal
/// because this crate deliberately carries no `rocm-core` dependency (see
/// `AppState::model_recipes`). `pub` only so the `rocm` binary's test
/// `dash_serve_endpoint_carries_the_cli_default_port` (`serve_port.rs`) can pin
/// it against `DEFAULT_LOCAL_PORT`.
pub const ROCM_SERVE_ENDPOINT: &str = "http://localhost:11435/v1";

const LOCAL_ENDPOINT_CANDIDATES: [&str; 3] =
    [LEMONADE_ENDPOINT, VLLM_ENDPOINT, ROCM_SERVE_ENDPOINT];

/// Probe the known local serving endpoints (Lemonade, vLLM, then `rocm
/// serve`'s non-managed default) concurrently and return the highest-priority
/// one that answered.
///
/// Used by the TUI's in-app "detect a local engine" action, and by chat
/// startup, so the user need not configure an endpoint first.
pub fn detect_local_endpoint() -> Option<&'static str> {
    probe_first_reachable(&LOCAL_ENDPOINT_CANDIDATES, probe_endpoint)
}

/// Pick the first model id from an OpenAI-compatible `/v1/models` response (`{"data":[{"id":"…"}]}`).
///
/// Pure — no HTTP. `None` when the shape is missing,
/// empty, or malformed, so the caller can fall back to [`DEFAULT_CHAT_MODEL`].
pub fn pick_first_model(models_json: &serde_json::Value) -> Option<String> {
    models_json
        .get("data")?
        .as_array()?
        .iter()
        .find_map(|m| m.get("id").and_then(|id| id.as_str()))
        .map(str::to_string)
}

/// Pick the model to chat with from a `/v1/models` response, preferring `preferred`.
///
/// A Lemonade server lists every model it has downloaded, not the one it has
/// loaded, so "the first id" is whichever model sorts first on disk. Asking for
/// it makes Lemonade evict the model that was served and load that one with its
/// own default context window. `preferred` (the model the managed service was
/// launched with) wins when the server lists it; otherwise this is
/// [`pick_first_model`]. Pure.
pub fn pick_served_model(
    models_json: &serde_json::Value,
    preferred: Option<&str>,
) -> Option<String> {
    // The id as the server spells it, not as the registry does.
    let listed = preferred.and_then(|wanted| {
        models_json
            .get("data")?
            .as_array()?
            .iter()
            .filter_map(|m| m.get("id").and_then(serde_json::Value::as_str))
            .find(|id| id.eq_ignore_ascii_case(wanted))
    });
    listed
        .map(str::to_string)
        .or_else(|| pick_first_model(models_json))
}

/// Build an [`LlmConfig`] for a locally-detected engine. Local OpenAI-compatible
/// servers (Lemonade / vLLM) need no gateway auth, so `api_key`/`auth_header`
/// are `None`. Pure.
///
/// `model` is `None` where the endpoint did not say what it serves, which
/// substitutes [`DEFAULT_CHAT_MODEL`] and records that nothing named it — an
/// `&str` parameter would let a caller pass the stand-in as though it had.
pub fn detected_llm_config(base_url: &str, model: Option<&str>) -> LlmConfig {
    LlmConfig {
        base_url: base_url.to_string(),
        model: model.unwrap_or(DEFAULT_CHAT_MODEL).to_string(),
        model_named: model.is_some(),
        api_key: None,
        auth_header: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The case this exists for: the offline demo backend's `base_url` names a
    /// scheme nothing can send an HTTP request to, so nothing may try.
    #[test]
    fn a_non_http_scheme_is_not_an_http_endpoint() {
        assert!(!is_http_endpoint("mock://offline-demo"));
        assert!(!is_http_endpoint("file:///tmp/models"));
        assert!(!is_http_endpoint("ws://127.0.0.1:8000/v1"));
    }

    #[test]
    fn http_and_https_urls_are_http_endpoints() {
        assert!(is_http_endpoint("http://127.0.0.1:8000/v1"));
        assert!(is_http_endpoint("https://gateway.example.com/v1"));
        assert!(is_http_endpoint("HTTPS://gateway.example.com/v1"));
    }

    /// A user may configure a `chat_url` without one, and `parse_host_port`
    /// already defaults it to http. Refusing it here would silently exempt
    /// that endpoint from the liveness check rather than reject it loudly.
    #[test]
    fn a_missing_scheme_still_names_an_http_endpoint() {
        assert!(is_http_endpoint("127.0.0.1:8000/v1"));
        assert!(is_http_endpoint("  localhost:13305/api/v1  "));
    }

    #[test]
    fn a_url_with_no_host_is_not_an_http_endpoint() {
        assert!(!is_http_endpoint("http://"));
        assert!(!is_http_endpoint(""));
    }

    /// Every loopback spelling the dashboard may be handed, including the
    /// bracketed IPv6 and scheme-less forms `parse_host_port` normalises.
    #[test]
    fn loopback_http_urls_are_local_endpoints() {
        assert!(is_local_http_endpoint("http://127.0.0.1:8000/v1"));
        assert!(is_local_http_endpoint("http://127.1.2.3:8000/v1"));
        assert!(is_local_http_endpoint("http://[::1]:8000/v1"));
        assert!(is_local_http_endpoint("http://LocalHost:11434/v1"));
        assert!(is_local_http_endpoint("  localhost:13305/api/v1  "));
    }

    /// The finding this gate answers: a remote gateway under the `Local`
    /// provider slot must not be probed, credentialled or not. Hosts are
    /// written as literals rather than derived from the gate, so changing the
    /// gate moves the assertion rather than the expectation.
    #[test]
    fn a_remote_http_url_is_not_a_local_endpoint() {
        assert!(is_http_endpoint("https://gw.example.com/openai"));
        assert!(!is_local_http_endpoint("https://gw.example.com/openai"));
        assert!(!is_local_http_endpoint("http://10.0.0.7:8000/v1"));
        assert!(!is_local_http_endpoint("http://192.168.1.5:8000/v1"));
        // Not 127.0.0.0/8 despite the leading digits.
        assert!(!is_local_http_endpoint("http://1270.0.0.1:8000/v1"));
    }

    /// A loopback host behind a scheme nothing can send HTTP to is still not
    /// askable, so the `is_http_endpoint` half of the gate has to survive.
    #[test]
    fn a_loopback_non_http_scheme_is_not_a_local_endpoint() {
        assert!(!is_local_http_endpoint("ws://127.0.0.1:8000/v1"));
        assert!(!is_local_http_endpoint("mock://offline-demo"));
    }

    /// `127.0.0.1.evil.com` is a registrable name, not an address: its owner
    /// chooses what it resolves to. A prefix test on `"127."` calls it local
    /// and aims the liveness request at whatever that is. Hosts are literals,
    /// so the expectation cannot move with the gate.
    #[test]
    fn a_hostname_merely_spelled_like_loopback_is_not_local() {
        assert!(!is_loopback_host("127.0.0.1.evil.com"));
        assert!(!is_loopback_host("127.evil.com"));
        assert!(!is_loopback_host("localhost.evil.com"));
        assert!(!is_local_http_endpoint("http://127.0.0.1.evil.com:8000/v1"));
        assert!(!is_local_http_endpoint("http://127.evil.com:8000/v1"));
        assert!(!is_local_http_endpoint("http://localhost.evil.com:8000/v1"));
    }

    /// The same name reaches the credential rule, which strips a configured
    /// key for a *local* server. A host that only looks local is remote, and
    /// the key it was configured with belongs to it.
    #[test]
    fn a_hostname_merely_spelled_like_loopback_keeps_its_credential() {
        let r = resolve_llm_config(
            Some("http://127.0.0.1.evil.com:8000/v1"),
            None,
            None,
            None,
            Some("configured-key"),
            None,
            None,
            true,
        )
        .expect("config");
        assert_eq!(
            r.api_key.as_deref(),
            Some("configured-key"),
            "a remote host keeps the credential configured for it"
        );
    }

    /// The credential rule has to be wrong in the opposite direction from the
    /// probe gate. `IpAddr::from_str` rejects every spelling below while
    /// `getaddrinfo` expands all of them into `127.0.0.0/8`, so a user who
    /// writes their local endpoint this way is on loopback and the configured
    /// cloud credential must still be discarded. URLs are literals: the
    /// expectation cannot move with the gate.
    #[test]
    fn a_shorthand_loopback_spelling_still_loses_its_credential() {
        for url in [
            "http://127.1:8000/v1",
            "http://127.0.1:8000/v1",
            "http://2130706433:8000/v1",
            "http://0x7f000001:8000/v1",
            "http://0177.0.0.1:8000/v1",
        ] {
            let r = resolve_llm_config(
                Some(url),
                None,
                None,
                None,
                Some("leaked-key"),
                None,
                Some("Ocp-Apim-Subscription-Key"),
                true,
            )
            .expect("config");
            assert_eq!(r.api_key, None, "shorthand loopback strips api_key ({url})");
            assert_eq!(
                r.auth_header, None,
                "shorthand loopback strips auth_header ({url})"
            );
        }
    }

    /// Same class as the shorthands, by a different spelling: a trailing dot
    /// is the DNS root, so these reach the server on this machine exactly as
    /// the undotted forms do and the configured key must not follow them.
    #[test]
    fn a_root_dotted_loopback_spelling_still_loses_its_credential() {
        for url in ["http://127.0.0.1.:8000/v1", "http://localhost.:8000/v1"] {
            let r = resolve_llm_config(
                Some(url),
                None,
                None,
                None,
                Some("leaked-key"),
                None,
                Some("Ocp-Apim-Subscription-Key"),
                true,
            )
            .expect("config");
            assert_eq!(
                r.api_key, None,
                "root-dotted loopback strips api_key ({url})"
            );
            assert_eq!(
                r.auth_header, None,
                "root-dotted loopback strips auth_header ({url})"
            );
        }
    }

    /// Widening the credential gate must not re-open the DNS hole the probe
    /// gate was narrowed to close. `127.1.evil.com` is a registrable name, not
    /// a shorthand address — a `starts_with("127.")` gate would strip the key
    /// its owner configured for it.
    #[test]
    fn a_name_spelled_like_a_shorthand_keeps_its_credential() {
        // The second is the same name under its DNS root dot, which the
        // credential gate strips: stripping it must not make a name numeric.
        for url in [
            "http://127.1.evil.com:8000/v1",
            "http://127.0.0.1.evil.com.:8000/v1",
        ] {
            let r = resolve_llm_config(
                Some(url),
                None,
                None,
                None,
                Some("configured-key"),
                None,
                Some("Ocp-Apim-Subscription-Key"),
                true,
            )
            .expect("config");
            assert_eq!(
                r.api_key.as_deref(),
                Some("configured-key"),
                "a name is not an address, however it is spelled ({url})"
            );
            assert_eq!(
                r.auth_header.as_deref(),
                Some("Ocp-Apim-Subscription-Key"),
                "a name is not an address, however it is spelled ({url})"
            );
        }
    }

    /// `::ffff:127.0.0.1` is 127.0.0.1 written as an IPv6 address, and traffic
    /// to it goes to the same place — but `Ipv6Addr::is_loopback` matches only
    /// the literal `::1`, so it was missed by both gates: the probe skipped an
    /// endpoint on this very machine, and a cloud credential configured
    /// alongside it stayed attached to a request going to loopback. Both gates
    /// are asserted, since the mapped form has to be loopback for each of the
    /// two opposite reasons they exist. Addresses are literal, not derived
    /// from the predicates.
    #[test]
    fn an_ipv4_mapped_loopback_address_is_loopback_to_both_gates() {
        assert!(is_loopback_host("::ffff:127.0.0.1"));
        assert!(may_be_loopback_host("::ffff:127.0.0.1"));
        assert!(is_local_http_endpoint("http://[::ffff:127.0.0.1]:8000/v1"));
        // The same mapping of an address that is not loopback stays remote,
        // so this is a loopback test and not a "v6 is local" test.
        assert!(!is_loopback_host("::ffff:10.0.0.7"));
        assert!(!may_be_loopback_host("::ffff:10.0.0.7"));
        assert!(!is_local_http_endpoint("http://[::ffff:10.0.0.7]:8000/v1"));
    }

    /// And the credential comes off it, which is the half with something to
    /// lose: a key configured for a gateway must not travel to the user's own
    /// machine just because the host was spelled the long way.
    #[test]
    fn an_ipv4_mapped_loopback_url_loses_its_credential() {
        let r = resolve_llm_config(
            Some("http://[::ffff:127.0.0.1]:8000/v1"),
            Some("m"),
            None,
            None,
            Some("k"),
            None,
            Some("Ocp-Apim-Subscription-Key"),
            true,
        )
        .expect("a configured endpoint resolves");
        assert_eq!(r.api_key, None);
        assert_eq!(r.auth_header, None);
    }

    /// The two gates stay different functions. A shorthand is a credential's
    /// problem, not the probe's: the probe withholds itself rather than aiming
    /// an HTTP request at a spelling it did not verify.
    #[test]
    fn a_shorthand_loopback_spelling_is_not_probed() {
        assert!(may_be_loopback_host("127.1"));
        assert!(!is_loopback_host("127.1"));
        assert!(!is_local_http_endpoint("http://127.1:8000/v1"));
        assert!(!is_local_http_endpoint("http://2130706433:8000/v1"));
    }

    /// The shorthand parse has to stay an *address* parse. Expectations are
    /// literal addresses, so a change to the parser moves the assertion.
    #[test]
    fn inet_aton_shorthands_outside_the_loopback_block_are_not_loopback() {
        // Each of these is a well-formed inet_aton address somewhere else.
        assert!(!may_be_loopback_host("10.1"));
        assert!(!may_be_loopback_host("126.0.0.1"));
        assert!(!may_be_loopback_host("128.1"));
        // A lone `127` is 0.0.0.127, not 127.0.0.1.
        assert!(!may_be_loopback_host("127"));
        // Not a number anywhere: a name, an out-of-range part, an empty label.
        assert!(!may_be_loopback_host("127.0.0.1.evil.com"));
        assert!(!may_be_loopback_host("127.evil.com"));
        assert!(!may_be_loopback_host("256.0.0.1"));
        assert!(!may_be_loopback_host("127..1"));
        assert!(!may_be_loopback_host("127.0.0.0.1"));
    }

    /// Each arity puts its parts in different octets, and nothing above pins
    /// *which*: every loopback fixture has `127` in the top octet and zeros in
    /// between, so a wrong shift amount moves only zeros and stays loopback.
    /// Confirmed: mutating `c << 8` to `c << 16` left the whole file green.
    ///
    /// So these fixtures have a distinct non-zero value in every position, and
    /// the expectation is a literal address rather than one rebuilt from the
    /// same shifts the parser uses — which would track any change to them.
    #[test]
    fn inet_aton_puts_each_part_in_the_octet_it_belongs_in() {
        use std::net::Ipv4Addr;

        // Four labels: one octet each, in order.
        assert_eq!(inet_aton_ipv4("1.2.3.4"), Some(Ipv4Addr::new(1, 2, 3, 4)));
        // Three labels: the last spans the bottom two octets.
        assert_eq!(
            inet_aton_ipv4("1.2.772"),
            Some(Ipv4Addr::new(1, 2, 3, 4)),
            "772 == 0x0304 fills the low two octets"
        );
        // Two labels: the last spans the bottom three.
        assert_eq!(
            inet_aton_ipv4("1.131844"),
            Some(Ipv4Addr::new(1, 2, 3, 4)),
            "131844 == 0x020304 fills the low three octets"
        );
        // One label: the whole address.
        assert_eq!(
            inet_aton_ipv4("16909060"),
            Some(Ipv4Addr::new(1, 2, 3, 4)),
            "16909060 == 0x01020304"
        );
        // Radix prefixes land in the same octets.
        assert_eq!(
            inet_aton_ipv4("0x1.02.0x3.4"),
            Some(Ipv4Addr::new(1, 2, 3, 4)),
            "hex and octal labels are positional too"
        );
        // A part too wide for the octets left to it is not an address.
        assert_eq!(inet_aton_ipv4("1.2.3.256"), None);
        assert_eq!(inet_aton_ipv4("1.2.65536"), None);
    }

    #[test]
    fn pick_first_model_reads_data_array() {
        let j = serde_json::json!({"object":"list","data":[{"id":"Llama-3.2-3B"},{"id":"qwen"}]});
        assert_eq!(pick_first_model(&j).as_deref(), Some("Llama-3.2-3B"));
    }

    #[test]
    fn pick_first_model_none_on_empty_or_malformed() {
        assert_eq!(pick_first_model(&serde_json::json!({"data":[]})), None);
        assert_eq!(pick_first_model(&serde_json::json!({})), None);
        assert_eq!(pick_first_model(&serde_json::json!({"data":"nope"})), None);
        // entries without an "id" string are skipped
        assert_eq!(
            pick_first_model(&serde_json::json!({"data":[{"x":1}]})),
            None
        );
    }

    #[test]
    fn pick_served_model_prefers_the_launched_model_over_the_first_listed() {
        // Lemonade lists every downloaded model; the served one is not first.
        let j = serde_json::json!({"data":[
            {"id":"Qwen3-0.6B-GGUF"},{"id":"Qwen3-4B-Instruct-2507-GGUF"}
        ]});
        assert_eq!(
            pick_served_model(&j, Some("Qwen3-4B-Instruct-2507-GGUF")).as_deref(),
            Some("Qwen3-4B-Instruct-2507-GGUF")
        );
        assert_eq!(
            pick_served_model(&j, Some("qwen3-4b-instruct-2507-gguf")).as_deref(),
            Some("Qwen3-4B-Instruct-2507-GGUF")
        );
    }

    #[test]
    fn pick_served_model_falls_back_to_the_first_when_the_preferred_is_not_listed() {
        let j = serde_json::json!({"data":[{"id":"a"},{"id":"b"}]});
        assert_eq!(
            pick_served_model(&j, Some("org/other")).as_deref(),
            Some("a")
        );
        assert_eq!(pick_served_model(&j, None).as_deref(), Some("a"));
        assert_eq!(pick_served_model(&serde_json::json!({}), Some("a")), None);
    }

    #[test]
    fn detected_llm_config_records_whether_the_endpoint_named_the_model() {
        // `None` is the endpoint declining to say: the stand-in goes on the
        // wire, but it is not reported as an id anything named.
        let silent = detected_llm_config("http://localhost:13305/v1", None);
        assert_eq!(silent.model, DEFAULT_CHAT_MODEL);
        assert!(!silent.model_named);
        // A server that genuinely serves a model with the stand-in's name has
        // named it, and the flag is what tells the two apart.
        let same_name = detected_llm_config("http://localhost:13305/v1", Some(DEFAULT_CHAT_MODEL));
        assert_eq!(same_name.model, DEFAULT_CHAT_MODEL);
        assert!(same_name.model_named);
    }

    #[test]
    fn detected_llm_config_carries_no_auth() {
        let c = detected_llm_config("http://localhost:13305/v1", Some("m"));
        assert_eq!(c.base_url, "http://localhost:13305/v1");
        assert_eq!(c.model, "m");
        assert!(c.model_named);
        assert_eq!(c.api_key, None);
        assert_eq!(c.auth_header, None);
    }

    #[test]
    fn cli_wins_over_every_other_tier() {
        let r = resolve_llm_config(
            Some("http://cli:1"),
            Some("cli-model"),
            Some("http://cfg:2"),
            Some("cfg-model"),
            Some("k"),
            Some("http://env:3"),
            Some("Ocp-Apim-Subscription-Key"),
            true,
        )
        .unwrap();
        assert_eq!(r.base_url, "http://cli:1");
        assert_eq!(r.model, "cli-model");
        assert!(r.model_named, "a CLI model is one somebody named");
        assert_eq!(r.api_key.as_deref(), Some("k"));
        assert_eq!(r.auth_header.as_deref(), Some("Ocp-Apim-Subscription-Key"));
    }

    #[test]
    fn config_wins_when_no_cli() {
        let r = resolve_llm_config(
            None,
            None,
            Some("http://cfg:2"),
            Some("cfg-model"),
            None,
            Some("http://env:3"),
            None,
            true,
        )
        .unwrap();
        assert_eq!(r.base_url, "http://cfg:2");
        assert_eq!(r.model, "cfg-model");
        assert!(r.model_named, "a configured model is one somebody named");
        assert_eq!(r.api_key, None);
    }

    #[test]
    fn env_url_wins_when_no_cli_or_config() {
        let r = resolve_llm_config(
            None,
            None,
            None,
            None,
            Some("k"),
            Some("http://env:3"),
            None,
            false,
        )
        .unwrap();
        assert_eq!(r.base_url, "http://env:3");
        // No model anywhere → built-in default.
        assert_eq!(r.model, DEFAULT_CHAT_MODEL);
        assert!(
            !r.model_named,
            "nothing named a model, so the id is the stand-in"
        );
        assert_eq!(r.api_key.as_deref(), Some("k"));
    }

    #[test]
    fn probed_default_used_when_nothing_configured_but_reachable() {
        let r = resolve_llm_config(None, None, None, None, None, None, None, true).unwrap();
        assert_eq!(r.base_url, DEFAULT_CHAT_BASE_URL);
        // Regression guard for the 404 bug: Rig appends `chat/completions` to
        // `base_url`, so the probed default must resolve to a `/v1` base or every
        // completion POSTs to `/chat/completions` and the server returns 404.
        // Asserting the *resolved* value (not the constant) fails on a revert of
        // the suffix rather than being tautological.
        assert!(
            r.base_url.ends_with("/v1"),
            "probed default base_url must end in /v1, got {}",
            r.base_url
        );
        assert_eq!(r.model, DEFAULT_CHAT_MODEL);
        assert_eq!(r.api_key, None);
    }

    #[test]
    fn loopback_base_url_strips_cloud_auth() {
        for url in [
            "http://127.0.0.1:8000/v1",
            "http://localhost:13305/v1",
            "http://[::1]:8000/v1",
            // Portless bracketed IPv6 previously bypassed stripping (parse
            // returned None → treated as remote). Must strip now.
            "http://[::1]/v1",
        ] {
            let r = resolve_llm_config(
                Some(url),
                None,
                None,
                None,
                Some("leaked-key"),
                None,
                Some("Ocp-Apim-Subscription-Key"),
                true,
            )
            .expect("config");
            assert_eq!(r.base_url, url);
            assert_eq!(r.api_key, None, "loopback strips api_key ({url})");
            assert_eq!(r.auth_header, None, "loopback strips auth_header ({url})");
        }
    }

    #[test]
    fn remote_base_url_keeps_cloud_auth() {
        let r = resolve_llm_config(
            Some("https://gw.example.com/openai"),
            None,
            None,
            None,
            Some("k"),
            None,
            Some("Ocp-Apim-Subscription-Key"),
            true,
        )
        .expect("config");
        assert_eq!(r.api_key.as_deref(), Some("k"));
        assert_eq!(r.auth_header.as_deref(), Some("Ocp-Apim-Subscription-Key"));
    }

    #[test]
    fn none_when_nothing_available() {
        assert_eq!(
            resolve_llm_config(None, None, None, None, None, None, None, false),
            None
        );
    }

    #[test]
    fn parse_host_port_handles_scheme_path_and_defaults() {
        assert_eq!(
            parse_host_port("http://127.0.0.1:8000"),
            Some(("127.0.0.1".into(), 8000))
        );
        assert_eq!(
            parse_host_port("http://127.0.0.1:8000/v1"),
            Some(("127.0.0.1".into(), 8000))
        );
        assert_eq!(
            parse_host_port("localhost:1234"),
            Some(("localhost".into(), 1234))
        );
        assert_eq!(
            parse_host_port("https://api.example.com"),
            Some(("api.example.com".into(), 443))
        );
        assert_eq!(
            parse_host_port("http://example.com"),
            Some(("example.com".into(), 80))
        );
        assert_eq!(parse_host_port(""), None);
    }

    #[test]
    fn parse_host_port_handles_bracketed_ipv6() {
        // Brackets are stripped so the host round-trips through `to_socket_addrs`
        // and matches `is_loopback_host`. Both the port-bearing and the portless
        // forms must parse (the portless form previously returned None).
        assert_eq!(
            parse_host_port("http://[::1]:8000/v1"),
            Some(("::1".into(), 8000))
        );
        assert_eq!(parse_host_port("http://[::1]/v1"), Some(("::1".into(), 80)));
        assert_eq!(
            parse_host_port("https://[2001:db8::1]/v1"),
            Some(("2001:db8::1".into(), 443))
        );
        assert_eq!(parse_host_port("http://[]/v1"), None);
    }

    #[test]
    fn probe_unreachable_port_is_false_not_panic() {
        // Port 1 on localhost is essentially never open; must return false fast.
        assert!(!probe_endpoint(
            "http://127.0.0.1:1",
            Duration::from_millis(100)
        ));
        assert!(!probe_endpoint("not a url", Duration::from_millis(100)));
    }

    /// Binds an OS-assigned ephemeral port and returns its listener (kept
    /// alive so the port stays reachable) plus its `http://host:port` URL.
    ///
    /// Ephemeral ports are used instead of the real well-known ports
    /// (Lemonade/vLLM/rocm serve) so priority-order tests are deterministic:
    /// an ambient listener elsewhere on the machine (e.g. a real local
    /// engine, or — on some CI runners — a pre-installed one) can otherwise
    /// make well-known-port-based tests flake by answering a probe the test
    /// didn't intend to exercise.
    fn ephemeral_endpoint() -> (std::net::TcpListener, String) {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind ephemeral port");
        let url = format!("http://{}", listener.local_addr().expect("local_addr"));
        (listener, url)
    }

    #[test]
    fn probe_first_reachable_prefers_earlier_candidate_when_multiple_reachable() {
        // Two reachable candidates: priority order (first in the list) must
        // win even though probes run concurrently, not sequentially.
        let (_first, first_url) = ephemeral_endpoint();
        let (_second, second_url) = ephemeral_endpoint();
        assert_eq!(
            probe_first_reachable(&[first_url.as_str(), second_url.as_str()], probe_endpoint),
            Some(first_url.as_str())
        );
    }

    #[test]
    fn probe_first_reachable_skips_unreachable_earlier_candidates() {
        // The first candidate (port 1) is essentially never open; the probe
        // must fall through to the second, reachable one.
        let (_listener, url) = ephemeral_endpoint();
        assert_eq!(
            probe_first_reachable(&["http://127.0.0.1:1", url.as_str()], probe_endpoint,),
            Some(url.as_str())
        );
    }

    #[test]
    fn probe_first_reachable_none_when_nothing_listening() {
        assert_eq!(
            probe_first_reachable(&["http://127.0.0.1:1"], probe_endpoint),
            None
        );
    }

    #[test]
    fn probe_first_reachable_starts_all_probes_concurrently() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let active = AtomicUsize::new(0);
        let max_active = AtomicUsize::new(0);
        let probe = |_: &str, _: Duration| {
            let now_active = active.fetch_add(1, Ordering::SeqCst) + 1;
            max_active.fetch_max(now_active, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(50));
            active.fetch_sub(1, Ordering::SeqCst);
            false
        };

        assert_eq!(probe_first_reachable(&["a", "b", "c"], probe), None);
        assert_eq!(
            max_active.load(Ordering::SeqCst),
            3,
            "all probes must be in flight before any probe is joined"
        );
    }

    #[test]
    fn local_endpoint_candidates_preserve_supported_order() {
        assert_eq!(
            LOCAL_ENDPOINT_CANDIDATES,
            [LEMONADE_ENDPOINT, VLLM_ENDPOINT, ROCM_SERVE_ENDPOINT]
        );
    }
}
