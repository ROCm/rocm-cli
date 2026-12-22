// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! How a failed wheel resolution is worded: the headline every failure starts
//! with, the channel and format advice a failure gets unless it is a
//! certificate failure (`canonical_wheel_resolution_hint`), and the guidance a
//! certificate failure of the CLI's own download of `uv` ends with
//! (`guided_cli_download_failure`). `wheel_resolution_error` wraps the error of
//! the resolution proper and `headline_index_fetch_failure` the earlier fetch of
//! the aggregate root, whose guidance `download_text_cached` in `fetch` added;
//! `wheel` calls both for those two failures. The `uv pip compile` metadata
//! failure words its own certificate case in `resolve_published_pip_package_versions`.

use super::super::source::TheRockChannel;
use rocm_core::{
    CertificateClient, carries_untrusted_certificate_guidance, reports_untrusted_certificate,
    runtime_is_windows, with_untrusted_certificate_guidance,
};

pub(super) fn wheel_resolution_headline(channel: TheRockChannel, index_url: &str) -> String {
    format!(
        "failed to resolve TheRock {} wheel runtime from canonical source {index_url}",
        channel.as_str()
    )
}

/// A certificate failure gets no channel or format hint: neither clears it.
fn wheel_resolution_failure_message(
    channel: TheRockChannel,
    index_url: &str,
    chain_text: &str,
) -> String {
    let headline = wheel_resolution_headline(channel, index_url);
    if reports_untrusted_certificate(chain_text) {
        return headline;
    }
    format!("{headline}\n\n{}", canonical_wheel_resolution_hint(channel))
}

/// A certificate failure of the CLI's own download of `uv`, flattened so the
/// guidance comes last. That download is `ensure_uv_binary` in rocm-core's
/// `uv.rs`, reached through `uv_for_compile`; it goes through
/// `download_file_to_path`, which adds no guidance, unlike the index fetches
/// `download_text_cached` guides. `None` for any other failure, and for one that
/// already carries guidance, as a `uv` failure does.
fn guided_cli_download_failure(chain_text: &str, headline: &str) -> Option<anyhow::Error> {
    if !reports_untrusted_certificate(chain_text)
        || carries_untrusted_certificate_guidance(chain_text)
    {
        return None;
    }
    Some(anyhow::anyhow!(
        "{}",
        with_untrusted_certificate_guidance(
            format!("{headline}: {chain_text}"),
            chain_text,
            CertificateClient::RocmCli,
        )
    ))
}

pub(super) fn wheel_resolution_error(
    error: anyhow::Error,
    channel: TheRockChannel,
    index_url: &str,
) -> anyhow::Error {
    let chain_text = format!("{error:#}");
    guided_cli_download_failure(&chain_text, &wheel_resolution_headline(channel, index_url))
        .unwrap_or_else(|| {
            error.context(wheel_resolution_failure_message(
                channel,
                index_url,
                &chain_text,
            ))
        })
}

/// The fetch made before the resolution above names the same headline for a
/// certificate failure and is otherwise returned unchanged. The fetch has
/// already put the guidance last, so the headline goes in front of the whole
/// text.
pub(super) fn headline_index_fetch_failure(
    error: anyhow::Error,
    channel: TheRockChannel,
    index_url: &str,
) -> anyhow::Error {
    let chain_text = format!("{error:#}");
    if !reports_untrusted_certificate(&chain_text) {
        return error;
    }
    anyhow::anyhow!(
        "{}: {chain_text}",
        wheel_resolution_headline(channel, index_url)
    )
}

/// Advice appended to a failed resolution that is not a certificate failure. It
/// names the other channel and, off Windows, `--format tarball`; it never
/// suggests `--family`, and reads the same however the family was chosen.
fn canonical_wheel_resolution_hint(channel: TheRockChannel) -> String {
    let other_channel = match channel {
        TheRockChannel::Release => "nightly",
        TheRockChannel::Nightly => "release",
    };
    let mut hint = format!(
        "No complete compatible package stack was found in the canonical {} aggregate stream. Try `--channel {other_channel}`",
        channel.as_str()
    );
    if !runtime_is_windows() {
        hint.push_str(" or `--format tarball`");
    }
    hint.push('.');
    hint
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_wheel_resolution_hint_does_not_recommend_family_override() {
        let hint = canonical_wheel_resolution_hint(TheRockChannel::Release);
        assert!(!hint.contains("--family"));
        assert!(hint.contains("--channel nightly"));
        if !runtime_is_windows() {
            assert!(hint.contains("--format tarball"));
        }
    }

    #[test]
    fn a_certificate_failure_is_not_headlined_with_channel_or_format_advice() {
        let message = wheel_resolution_failure_message(
            TheRockChannel::Release,
            "https://example.test/simple",
            "could not read the package metadata: invalid peer certificate: UnknownIssuer",
        );
        assert!(message.contains("failed to resolve TheRock"), "{message}");
        assert!(message.contains("https://example.test/simple"), "{message}");
        assert!(
            !message.contains("No complete compatible package stack"),
            "{message}"
        );
        assert!(!message.contains("--channel"), "{message}");
    }

    #[test]
    fn any_other_failure_keeps_the_channel_and_format_advice() {
        let message = wheel_resolution_failure_message(
            TheRockChannel::Nightly,
            "https://example.test/simple",
            "No solution found when resolving dependencies",
        );
        assert_eq!(
            message,
            format!(
                "failed to resolve TheRock nightly wheel runtime from canonical source \
                 https://example.test/simple\n\n{}",
                canonical_wheel_resolution_hint(TheRockChannel::Nightly)
            )
        );
    }

    const INDEX_URL: &str = "https://example.test/simple";
    const UREQ_CERTIFICATE_TEXT: &str = "failed to GET https://example.test/simple/rocm/: \
         tls connection init failed: invalid peer certificate: UnknownIssuer";
    const UV_DOWNLOAD_CERTIFICATE_TEXT: &str = "failed to download uv from \
         https://example.test/uv/uv.tar.gz: tls connection init failed: \
         invalid peer certificate: UnknownIssuer";

    fn rocm_cli_guidance() -> String {
        rocm_core::untrusted_certificate_guidance(CertificateClient::RocmCli, cfg!(windows))
    }

    // Stands for `ensure_uv_binary`'s download failing: unlike the index fetches,
    // nothing before `wheel_resolution_error` adds guidance to it. `uv_download_url` in
    // `crates/rocm-core/src/uv.rs` takes no base override, so unlike the index fetch
    // that scenario runtime-47 stages, only a proxy forwarder could stage this one.
    #[test]
    fn a_certificate_failure_of_the_uv_binary_download_ends_with_the_cli_guidance() {
        let error = wheel_resolution_error(
            anyhow::anyhow!(UV_DOWNLOAD_CERTIFICATE_TEXT),
            TheRockChannel::Release,
            INDEX_URL,
        );
        let message = format!("{error:#}");

        assert!(
            message.starts_with("failed to resolve TheRock"),
            "starts with the headline"
        );
        assert!(
            message.contains(UV_DOWNLOAD_CERTIFICATE_TEXT),
            "keeps the download failure"
        );
        assert!(
            message.ends_with(&rocm_cli_guidance()),
            "the guidance must come last"
        );
        assert!(
            message.contains("SSL_CERT_FILE"),
            "names the variable the CLI honours"
        );
        assert!(
            !message.contains("UV_SYSTEM_CERTS"),
            "does not name the uv variable"
        );
        assert!(!message.contains("--channel"), "carries no channel advice");
        assert!(
            !message.contains("No complete compatible package stack"),
            "carries no stack hint"
        );
    }

    #[test]
    fn a_certificate_failure_that_already_carries_uv_guidance_gets_it_once() {
        let uv_failure = rocm_core::with_untrusted_certificate_guidance(
            "could not read the package metadata from the package index: \
             Caused by: invalid peer certificate: UnknownIssuer"
                .to_owned(),
            "invalid peer certificate: UnknownIssuer",
            CertificateClient::Uv,
        );
        let error = wheel_resolution_error(
            anyhow::anyhow!("{uv_failure}"),
            TheRockChannel::Release,
            INDEX_URL,
        );
        let message = format!("{error:#}");

        assert!(
            message.starts_with("failed to resolve TheRock"),
            "starts with the headline"
        );
        assert_eq!(
            message
                .matches("could not verify a server's certificate")
                .count(),
            1,
            "the uv guidance appears once"
        );
        assert!(
            !message.contains("The ROCm CLI could not verify"),
            "the CLI guidance is not added"
        );
        assert!(message.contains("UV_SYSTEM_CERTS"), "keeps the uv guidance");
    }

    // A per-package listing (`load_simple_index_versions` in `wheel.rs`) is
    // fetched by `download_text_cached`, which puts the CLI guidance last, and its
    // error reaches `wheel_resolution_error` with no context added on the way, so
    // the guidance is already there when this function words the failure.
    #[test]
    fn a_certificate_failure_of_a_package_listing_gets_the_cli_guidance_once() {
        let listing_failure = "failed to GET https://example.test/simple/torch/: \
             tls connection init failed: invalid peer certificate: UnknownIssuer";
        let guided = rocm_core::with_untrusted_certificate_guidance(
            listing_failure.to_owned(),
            listing_failure,
            CertificateClient::RocmCli,
        );
        let error = wheel_resolution_error(
            anyhow::anyhow!("{guided}"),
            TheRockChannel::Release,
            INDEX_URL,
        );
        let message = format!("{error:#}");

        assert!(
            message.starts_with(&wheel_resolution_headline(
                TheRockChannel::Release,
                INDEX_URL
            )),
            "starts with the headline: {message}"
        );
        assert!(
            message.contains(listing_failure),
            "keeps the listing failure"
        );
        assert!(
            message.ends_with(&rocm_cli_guidance()),
            "the guidance must come last"
        );
        assert_eq!(
            message.matches("The ROCm CLI could not verify").count(),
            1,
            "the CLI guidance appears once"
        );
        assert!(!message.contains("--channel"), "carries no channel advice");
        assert!(
            !message.contains("No complete compatible package stack"),
            "carries no stack hint"
        );
        assert!(
            !message.contains("UV_SYSTEM_CERTS"),
            "does not name the uv variable"
        );
    }

    #[test]
    fn a_failure_that_is_not_a_certificate_one_is_only_given_the_usual_context() {
        let error = wheel_resolution_error(
            anyhow::anyhow!("No solution found when resolving dependencies"),
            TheRockChannel::Nightly,
            INDEX_URL,
        );
        assert_eq!(
            format!("{error:#}"),
            format!(
                "{}: No solution found when resolving dependencies",
                wheel_resolution_failure_message(
                    TheRockChannel::Nightly,
                    INDEX_URL,
                    "No solution found when resolving dependencies"
                )
            )
        );
    }

    #[test]
    fn the_earlier_index_fetch_gets_the_headline_for_a_certificate_failure_only() {
        let fetched = format!("{UREQ_CERTIFICATE_TEXT}\n\n{}", rocm_cli_guidance());
        let headlined = headline_index_fetch_failure(
            anyhow::anyhow!("{fetched}"),
            TheRockChannel::Release,
            INDEX_URL,
        );
        let message = format!("{headlined:#}");
        assert!(
            message.starts_with("failed to resolve TheRock"),
            "starts with the headline"
        );
        assert!(
            message.ends_with(&rocm_cli_guidance()),
            "ends with the CLI guidance"
        );
        assert_eq!(
            message.matches("The ROCm CLI could not verify").count(),
            1,
            "the guidance appears once"
        );
        assert!(
            message.contains(UREQ_CERTIFICATE_TEXT),
            "keeps the fetch failure"
        );

        let plain = headline_index_fetch_failure(
            anyhow::anyhow!("HTTP 404 while fetching https://example.test/simple/"),
            TheRockChannel::Release,
            INDEX_URL,
        );
        assert_eq!(
            format!("{plain:#}"),
            "HTTP 404 while fetching https://example.test/simple/"
        );
    }
}
