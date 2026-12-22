// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Recognises a TLS failure caused by an untrusted issuing certificate and
//! says how to clear it.
//!
//! Behind a proxy or security product that re-signs HTTPS traffic with its own
//! root, `uv` and the CLI's own downloads fail with
//! `invalid peer certificate: UnknownIssuer` and nothing says what to do.
//! [`reports_untrusted_certificate`] is the one classifier; the guidance is
//! appended to a message the caller words by [`with_untrusted_certificate_guidance`]
//! and to an error the caller only relays by [`guide_untrusted_certificate_failure`],
//! so the advice always follows the same decision the caller relied on.
//!
//! Only `UnknownIssuer` qualifies. An expired certificate or one issued for
//! another name is not cleared by trusting an extra root, so advising
//! `SSL_CERT_FILE` for those would be wrong.

/// Which program's certificate verification failed, since each trusts a
/// different set of certificates and reads different environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertificateClient {
    /// A `uv` subprocess.
    Uv,
    /// The CLI's own downloads.
    RocmCli,
}

/// Whether `text` (a command's diagnostic output or an error chain) reports an
/// issuer certificate the client does not trust.
///
/// Matches the rustls wording that both `uv` and the CLI's HTTP client print.
pub fn reports_untrusted_certificate(text: &str) -> bool {
    text.to_lowercase()
        .contains("invalid peer certificate: unknownissuer")
}

/// The opening words of `client`'s guidance. [`untrusted_certificate_guidance`]
/// starts with them and [`carries_untrusted_certificate_guidance`] looks for
/// them, so the two cannot drift apart.
const fn guidance_opening(client: CertificateClient) -> &'static str {
    match client {
        CertificateClient::Uv => "uv could not verify a server's certificate (UnknownIssuer).",
        CertificateClient::RocmCli => {
            "The ROCm CLI could not verify the server's certificate (UnknownIssuer)."
        }
    }
}

/// Whether `text` already contains the guidance of either client, so a caller
/// that relays a failure text does not append a second copy.
pub fn carries_untrusted_certificate_guidance(text: &str) -> bool {
    [CertificateClient::Uv, CertificateClient::RocmCli]
        .into_iter()
        .any(|client| text.contains(guidance_opening(client)))
}

/// Instructions for trusting the organization's root certificate, for `client`.
///
/// `windows` selects PowerShell syntax over `export`; it is a parameter so
/// both forms are testable on any platform.
pub fn untrusted_certificate_guidance(client: CertificateClient, windows: bool) -> String {
    let (bundle_line, system_store_line) = if windows {
        (
            r#"  $env:SSL_CERT_FILE = "C:\path\to\bundle.pem""#,
            r#"  $env:UV_SYSTEM_CERTS = "true""#,
        )
    } else {
        (
            "  export SSL_CERT_FILE=/path/to/bundle.pem",
            "  export UV_SYSTEM_CERTS=true",
        )
    };
    let opening = guidance_opening(client);
    let first_line = match client {
        CertificateClient::Uv => format!("{opening} A proxy or security product on your"),
        CertificateClient::RocmCli => format!("{opening} A proxy or security"),
    };
    let lines = match client {
        CertificateClient::Uv => vec![
            first_line.as_str(),
            "network is probably re-signing HTTPS traffic with its own root certificate. Run the command again",
            "with one of these set.",
            "",
            "SSL_CERT_FILE names a PEM file with your system's CA bundle plus your organization's root",
            "certificate; it replaces the certificates uv trusts:",
            bundle_line,
            "",
            "UV_SYSTEM_CERTS makes uv trust the operating system's certificate store, where that root is",
            "usually installed (uv older than 0.11: UV_NATIVE_TLS=true):",
            system_store_line,
        ],
        CertificateClient::RocmCli => vec![
            first_line.as_str(),
            "product on your network is probably re-signing HTTPS traffic with its own root certificate.",
            "",
            "Add your organization's root certificate to the operating system's certificate store, or run the",
            "command again with SSL_CERT_FILE set. It names a PEM file with your system's CA bundle plus your",
            "organization's root certificate:",
            bundle_line,
        ],
    };
    lines.join("\n")
}

/// `message` followed by a blank line and the guidance, when `text` reports an
/// untrusted issuer; `message` unchanged otherwise.
///
/// The guidance goes last as flattened text rather than as an error context:
/// `rocm` prints `Error: {e:?}`, which puts a context before its cause.
pub fn with_untrusted_certificate_guidance(
    message: String,
    text: &str,
    client: CertificateClient,
) -> String {
    if !reports_untrusted_certificate(text) {
        return message;
    }
    format!(
        "{message}\n\n{}",
        untrusted_certificate_guidance(client, cfg!(windows))
    )
}

/// `error` with the guidance for `client` as the last thing its text says, when
/// the error reports an untrusted issuer and does not carry guidance already;
/// the error unchanged otherwise.
///
/// The error is flattened for the reason [`with_untrusted_certificate_guidance`]
/// gives. A caller that relays an error it did not raise, as the CLI's own
/// downloads do, uses this one where a caller that words its own message uses
/// that one.
pub fn guide_untrusted_certificate_failure(
    error: anyhow::Error,
    client: CertificateClient,
) -> anyhow::Error {
    let chain_text = format!("{error:#}");
    if !reports_untrusted_certificate(&chain_text)
        || carries_untrusted_certificate_guidance(&chain_text)
    {
        return error;
    }
    anyhow::anyhow!(
        "{}",
        with_untrusted_certificate_guidance(chain_text.clone(), &chain_text, client)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const UV_CHAIN: &str = "error: Failed to fetch: `https://pypi.org/simple/numpy/`\n  \
        Caused by: error sending request for url (https://pypi.org/simple/numpy/)\n  \
        Caused by: client error (Connect)\n  \
        Caused by: invalid peer certificate: UnknownIssuer\n";

    #[test]
    fn classifier_accepts_only_an_unknown_issuer() {
        for text in [
            UV_CHAIN,
            "tls connection init failed: invalid peer certificate: UnknownIssuer",
            "Invalid Peer Certificate: UNKNOWNISSUER",
        ] {
            assert!(reports_untrusted_certificate(text), "{text}");
        }
        for text in [
            "operation timed out",
            "No solution found when resolving dependencies",
            "HTTP status client error (404 Not Found) for url (https://example.com/x)",
            "write error: No space left on device",
            "invalid peer certificate: Expired",
            "invalid peer certificate: NotValidForName",
        ] {
            assert!(!reports_untrusted_certificate(text), "{text}");
        }
    }

    const CLI_CERTIFICATE_TEXT: &str = "HTTP request failed for https://example.test/simple/: \
         tls connection init failed: invalid peer certificate: UnknownIssuer";

    #[test]
    fn a_certificate_failure_ends_with_the_clients_guidance_once() {
        let guided = guide_untrusted_certificate_failure(
            anyhow::anyhow!(CLI_CERTIFICATE_TEXT),
            CertificateClient::RocmCli,
        );
        let message = format!("{guided:#}");

        assert_eq!(
            message,
            format!(
                "{CLI_CERTIFICATE_TEXT}\n\n{}",
                untrusted_certificate_guidance(CertificateClient::RocmCli, cfg!(windows))
            ),
            "the failure, a blank line, then the guidance"
        );

        let twice = guide_untrusted_certificate_failure(guided, CertificateClient::RocmCli);
        assert_eq!(
            format!("{twice:#}"),
            message,
            "the guidance is not repeated"
        );
    }

    #[test]
    fn a_failure_that_is_not_a_certificate_one_is_returned_unchanged() {
        let error = anyhow::anyhow!("HTTP 404 while fetching https://example.test/simple/")
            .context("failed to fetch https://example.test/simple/");
        let before = format!("{error:?}");
        let guided = guide_untrusted_certificate_failure(error, CertificateClient::RocmCli);
        assert_eq!(format!("{guided:?}"), before);
    }

    #[test]
    fn a_failure_that_already_carries_the_other_clients_guidance_is_returned_unchanged() {
        let uv_failure = with_untrusted_certificate_guidance(
            "uv failed: invalid peer certificate: UnknownIssuer".to_owned(),
            "invalid peer certificate: UnknownIssuer",
            CertificateClient::Uv,
        );
        let guided = guide_untrusted_certificate_failure(
            anyhow::anyhow!("{uv_failure}"),
            CertificateClient::RocmCli,
        );
        assert_eq!(format!("{guided:#}"), uv_failure, "left as it was");
    }

    #[test]
    fn uv_guidance_uses_export_on_linux_and_powershell_on_windows() {
        let linux = untrusted_certificate_guidance(CertificateClient::Uv, false);
        assert!(linux.contains("export SSL_CERT_FILE"));
        assert!(linux.contains("export UV_SYSTEM_CERTS=true"));

        let windows = untrusted_certificate_guidance(CertificateClient::Uv, true);
        assert!(windows.contains("$env:SSL_CERT_FILE"));
        assert!(windows.contains("$env:UV_SYSTEM_CERTS"));
        assert!(!windows.contains("export "));
    }

    #[test]
    fn uv_guidance_names_the_older_uv_variable_on_both_platforms() {
        for windows in [false, true] {
            let text = untrusted_certificate_guidance(CertificateClient::Uv, windows);
            assert!(text.contains("UV_NATIVE_TLS=true"), "windows={windows}");
        }
    }

    #[test]
    fn every_guidance_line_is_short_and_carries_no_trailing_comment() {
        for client in [CertificateClient::Uv, CertificateClient::RocmCli] {
            for windows in [false, true] {
                let text = untrusted_certificate_guidance(client, windows);
                for line in text.lines() {
                    assert!(
                        line.chars().count() <= 100,
                        "{client:?} windows={windows}: a guidance line is over 100 characters"
                    );
                    assert!(
                        !line.contains(" #"),
                        "{client:?} windows={windows}: a guidance line has a trailing comment"
                    );
                }
            }
        }
    }

    #[test]
    fn rocm_cli_guidance_never_names_the_uv_variable() {
        for windows in [false, true] {
            let text = untrusted_certificate_guidance(CertificateClient::RocmCli, windows);
            assert!(text.contains("SSL_CERT_FILE"), "windows={windows}");
            assert!(!text.contains("UV_SYSTEM_CERTS"), "windows={windows}");
            assert!(!text.contains("UV_NATIVE_TLS"), "windows={windows}");
            assert_eq!(text.contains("export "), !windows, "windows={windows}");
        }
    }

    #[test]
    fn the_guidance_check_recognises_each_clients_own_guidance_and_nothing_else() {
        for client in [CertificateClient::Uv, CertificateClient::RocmCli] {
            for windows in [false, true] {
                let guided = format!(
                    "failed\n\n{}",
                    untrusted_certificate_guidance(client, windows)
                );
                assert!(
                    carries_untrusted_certificate_guidance(&guided),
                    "{client:?} windows={windows}"
                );
            }
        }
        assert!(!carries_untrusted_certificate_guidance(UV_CHAIN));
        assert!(!carries_untrusted_certificate_guidance(
            "tls connection init failed: invalid peer certificate: UnknownIssuer"
        ));
    }

    #[test]
    fn guidance_follows_the_message_only_for_a_certificate_failure() {
        let message = "uv pip install failed".to_string();
        let guided =
            with_untrusted_certificate_guidance(message.clone(), UV_CHAIN, CertificateClient::Uv);
        let guidance = untrusted_certificate_guidance(CertificateClient::Uv, cfg!(windows));
        assert_eq!(guided, format!("{message}\n\n{guidance}"));

        let plain = with_untrusted_certificate_guidance(
            message.clone(),
            "operation timed out",
            CertificateClient::Uv,
        );
        assert_eq!(plain, message);
    }
}
