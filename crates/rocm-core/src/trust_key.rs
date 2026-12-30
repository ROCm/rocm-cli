// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Where a signed file's trust key comes from: the one routine every signed file
//! kind resolves its key through, and the check of a signature against the result.
//!
//! A kind brings its compiled-in slots (a pinned copy of the published key, plus
//! the next key staged ahead of a rotation, either of which may be empty), what
//! its environment override holds, and whether a key is required. The precedence
//! is the installers' (`resolve_public_keys` in `install.sh`): an override
//! replaces the pinned keys rather than adding to them, a pinned `current` and
//! `next` are both trusted, and with neither the answer is no key, or an error
//! when the kind requires one.
//!
//! The kind reads its own environment variables and hands the values in, so each
//! keeps its own rule for what counts as unset. The slot constants live with the
//! kind that owns them, and `cargo xtask verify-pinned-keys` compares them with
//! the keys published under `docs/keys/`.

use crate::crypto::verify_rsa_pkcs1_sha256_signature;
use anyhow::{Context, Result, anyhow, bail};
use std::fmt;
use std::path::PathBuf;

/// The compiled-in key slots of one kind of signed file. An empty slot holds no
/// key: `current` is empty until a key is published, `next` until a rotation key
/// is staged.
#[derive(Debug, Clone, Copy)]
pub struct TrustKeySlots<'a> {
    pub current: &'a str,
    pub next: &'a str,
}

impl TrustKeySlots<'static> {
    /// A kind with no compiled-in key.
    pub const NONE: Self = Self {
        current: "",
        next: "",
    };
}

/// What one kind of signed file brings to [`resolve_trust_keys`].
#[derive(Debug, Clone)]
pub struct TrustKeyRequest<'a> {
    pub slots: TrustKeySlots<'a>,
    /// The key file the environment names. It wins over `env_pem`.
    pub env_path: Option<PathBuf>,
    /// The key text the environment holds.
    pub env_pem: Option<String>,
    /// Whether a key must resolve: with none available the routine fails instead
    /// of returning no key.
    pub required: bool,
    /// What needs the key, for the error when a required key is missing.
    pub subject: &'a str,
    /// The variables that can supply a key, for that same error. Not read here.
    pub env_vars: &'a [&'a str],
}

/// Where the resolved keys came from.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum TrustKeySource {
    /// A key file the environment names.
    EnvPath(PathBuf),
    /// Key text the environment holds.
    EnvPem,
    /// The compiled-in slots.
    Pinned,
}

impl TrustKeySource {
    /// A short name for the origin, for a cache record.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::EnvPath(_) => "path",
            Self::EnvPem => "env-pem",
            Self::Pinned => "pinned",
        }
    }
}

/// The key as a person reads it in the listing of a loaded index: the file for a
/// key file, else the origin's name.
impl fmt::Display for TrustKeySource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnvPath(path) => write!(f, "{}", path.display()),
            other => f.write_str(other.label()),
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum TrustKey {
    File(PathBuf),
    Pem(String),
}

/// The keys a signature may verify against, never empty.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TrustKeys {
    source: TrustKeySource,
    keys: Vec<TrustKey>,
}

impl TrustKeys {
    pub const fn source(&self) -> &TrustKeySource {
        &self.source
    }

    /// Check that every key file exists, before verifying. `problem` names what
    /// is wrong and leads the error, which then gives the missing path:
    /// `{problem}: {path}`.
    pub fn ensure_key_files_exist(&self, problem: &str) -> Result<()> {
        for key in &self.keys {
            if let TrustKey::File(path) = key
                && !path.is_file()
            {
                bail!("{problem}: {}", path.display());
            }
        }
        Ok(())
    }

    /// Verify `signature` over `payload` against each key and accept when any
    /// verifies, as the installers do, so a release signed by the staged `next`
    /// key verifies before it is promoted. `label` names the artifact in the
    /// errors. When none verifies the error is the first key's.
    pub fn verify(&self, payload: &[u8], signature: &[u8], label: &str) -> Result<()> {
        let mut first_error = None;
        for key in &self.keys {
            match verify_with_key(key, payload, signature, label) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        Err(first_error.unwrap_or_else(|| anyhow!("{label} has no public key to verify against")))
    }
}

fn verify_with_key(key: &TrustKey, payload: &[u8], signature: &[u8], label: &str) -> Result<()> {
    match key {
        TrustKey::Pem(pem) => verify_rsa_pkcs1_sha256_signature(pem, payload, signature, label),
        TrustKey::File(path) => {
            let pem = std::fs::read_to_string(path).with_context(|| {
                format!("failed to read {label} public key: {}", path.display())
            })?;
            verify_rsa_pkcs1_sha256_signature(&pem, payload, signature, label)
        }
    }
}

/// Resolve the trust keys for one kind of signed file.
///
/// The environment key file wins, then the environment key text, either of which
/// replaces the pinned slots; otherwise the non-empty slots, `current` then
/// `next`. With no key the answer is `Ok(None)`, the file is not verified, unless
/// `required`, which fails naming what supplies a key. This never reads a key
/// file: a caller that wants it present checks [`TrustKeys::ensure_key_files_exist`].
pub fn resolve_trust_keys(request: &TrustKeyRequest<'_>) -> Result<Option<TrustKeys>> {
    if let Some(path) = &request.env_path {
        return Ok(Some(TrustKeys {
            source: TrustKeySource::EnvPath(path.clone()),
            keys: vec![TrustKey::File(path.clone())],
        }));
    }
    if let Some(pem) = &request.env_pem {
        return Ok(Some(TrustKeys {
            source: TrustKeySource::EnvPem,
            keys: vec![TrustKey::Pem(pem.clone())],
        }));
    }
    let keys: Vec<TrustKey> = [request.slots.current, request.slots.next]
        .into_iter()
        .map(str::trim)
        .filter(|pem| !pem.is_empty())
        .map(|pem| TrustKey::Pem(pem.to_owned()))
        .collect();
    if !keys.is_empty() {
        return Ok(Some(TrustKeys {
            source: TrustKeySource::Pinned,
            keys,
        }));
    }
    if request.required {
        return Err(anyhow!(
            "{} requires {}",
            request.subject,
            request.env_vars.join(" or ")
        ));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{generate_rsa_signing_keypair, sign_rsa_pkcs1_sha256_signature};

    const PAYLOAD: &[u8] = b"version = 1\n";

    /// A keypair and its signature over [`PAYLOAD`].
    struct Signer {
        public_pem: String,
        signature: Vec<u8>,
    }

    fn signer() -> Signer {
        let (private_pem, public_pem) = generate_rsa_signing_keypair().expect("keypair");
        let signature = sign_rsa_pkcs1_sha256_signature(&private_pem, PAYLOAD).expect("signature");
        Signer {
            public_pem,
            signature,
        }
    }

    fn request(slots: TrustKeySlots<'_>, required: bool) -> TrustKeyRequest<'_> {
        TrustKeyRequest {
            slots,
            env_path: None,
            env_pem: None,
            required,
            subject: "the signed thing",
            env_vars: &["THING_KEY_PATH", "THING_KEY_PEM"],
        }
    }

    fn resolved(request: &TrustKeyRequest<'_>) -> TrustKeys {
        resolve_trust_keys(request)
            .expect("resolves")
            .expect("a key is available")
    }

    #[test]
    fn current_slot_alone_is_the_pinned_key() {
        let signer = signer();
        let keys = resolved(&request(
            TrustKeySlots {
                current: &signer.public_pem,
                next: "",
            },
            false,
        ));
        assert_eq!(keys.source(), &TrustKeySource::Pinned);
        keys.verify(PAYLOAD, &signer.signature, "thing")
            .expect("the current key verifies");
    }

    #[test]
    fn next_slot_alone_is_the_pinned_key() {
        let signer = signer();
        let keys = resolved(&request(
            TrustKeySlots {
                current: "",
                next: &signer.public_pem,
            },
            false,
        ));
        assert_eq!(keys.source(), &TrustKeySource::Pinned);
        keys.verify(PAYLOAD, &signer.signature, "thing")
            .expect("the next key verifies");
    }

    #[test]
    fn a_signature_by_either_slot_verifies_and_by_neither_does_not() {
        let current = signer();
        let next = signer();
        let stranger = signer();
        let keys = resolved(&request(
            TrustKeySlots {
                current: &current.public_pem,
                next: &next.public_pem,
            },
            false,
        ));
        keys.verify(PAYLOAD, &current.signature, "thing")
            .expect("signed by the current key");
        keys.verify(PAYLOAD, &next.signature, "thing")
            .expect("signed by the next key");
        let error = keys
            .verify(PAYLOAD, &stranger.signature, "thing")
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("thing signature verification failed"),
            "{error}"
        );
    }

    #[test]
    fn a_slot_holding_only_whitespace_is_empty() {
        let signer = signer();
        let slots = TrustKeySlots {
            current: " \n",
            next: &signer.public_pem,
        };
        let keys = resolved(&request(slots, false));
        assert_eq!(keys.keys.len(), 1);
        assert!(
            resolve_trust_keys(&request(TrustKeySlots::NONE, false))
                .expect("resolves")
                .is_none()
        );
        assert!(
            resolve_trust_keys(&request(
                TrustKeySlots {
                    current: " \n",
                    next: "\t",
                },
                false
            ))
            .expect("resolves")
            .is_none()
        );
    }

    #[test]
    fn the_environment_key_replaces_the_pinned_slots() {
        let pinned = signer();
        let env = signer();

        let mut by_pem = request(
            TrustKeySlots {
                current: &pinned.public_pem,
                next: &pinned.public_pem,
            },
            false,
        );
        by_pem.env_pem = Some(env.public_pem.clone());
        let keys = resolved(&by_pem);
        assert_eq!(keys.source(), &TrustKeySource::EnvPem);
        keys.verify(PAYLOAD, &env.signature, "thing")
            .expect("the environment key verifies");
        assert!(
            keys.verify(PAYLOAD, &pinned.signature, "thing").is_err(),
            "the pinned slots must not stay trusted next to an environment key"
        );

        let mut by_path = by_pem.clone();
        by_path.env_path = Some(PathBuf::from("/keys/thing.pem"));
        let keys = resolved(&by_path);
        assert_eq!(
            keys.source(),
            &TrustKeySource::EnvPath(PathBuf::from("/keys/thing.pem")),
            "the key file wins over the key text"
        );
    }

    #[test]
    fn key_files_must_exist_and_the_error_names_the_subject_and_path() {
        let signer = signer();
        let dir = tempfile::tempdir().expect("tempdir");
        let key_file = dir.path().join("thing.pem");
        std::fs::write(&key_file, &signer.public_pem).expect("write key");
        let mut present = request(TrustKeySlots::NONE, false);
        present.env_path = Some(key_file);
        resolved(&present)
            .ensure_key_files_exist("thing public key is missing")
            .expect("a present key file passes");

        let gone = dir.path().join("gone.pem");
        let mut missing = request(TrustKeySlots::NONE, false);
        missing.env_path = Some(gone.clone());
        let error = resolved(&missing)
            .ensure_key_files_exist("thing public key is missing")
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            format!("thing public key is missing: {}", gone.display())
        );

        let mut pem = request(TrustKeySlots::NONE, false);
        pem.env_pem = Some(signer.public_pem);
        resolved(&pem)
            .ensure_key_files_exist("thing public key is missing")
            .expect("key text has no file to miss");
    }

    #[test]
    fn a_key_file_is_read_when_verifying() {
        let signer = signer();
        let dir = tempfile::tempdir().expect("tempdir");
        let key_file = dir.path().join("thing.pem");
        std::fs::write(&key_file, &signer.public_pem).expect("write key");
        let mut with_file = request(TrustKeySlots::NONE, false);
        with_file.env_path = Some(key_file);
        let keys = resolved(&with_file);
        keys.verify(PAYLOAD, &signer.signature, "thing")
            .expect("the key file verifies");

        let mut missing = request(TrustKeySlots::NONE, false);
        missing.env_path = Some(dir.path().join("gone.pem"));
        let error = resolved(&missing)
            .verify(PAYLOAD, &signer.signature, "thing")
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with("failed to read thing public key: "),
            "{error}"
        );
    }

    #[test]
    fn required_with_nothing_available_fails_naming_the_variables() {
        let error = resolve_trust_keys(&request(TrustKeySlots::NONE, true))
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "the signed thing requires THING_KEY_PATH or THING_KEY_PEM"
        );
    }

    #[test]
    fn optional_with_nothing_available_returns_no_key() {
        assert!(
            resolve_trust_keys(&request(TrustKeySlots::NONE, false))
                .expect("not an error")
                .is_none()
        );
    }

    #[test]
    fn required_is_satisfied_by_any_source() {
        let signer = signer();
        resolved(&request(
            TrustKeySlots {
                current: &signer.public_pem,
                next: "",
            },
            true,
        ));
        let mut by_pem = request(TrustKeySlots::NONE, true);
        by_pem.env_pem = Some(signer.public_pem);
        resolved(&by_pem);
        let mut by_path = request(TrustKeySlots::NONE, true);
        by_path.env_path = Some(PathBuf::from("/keys/thing.pem"));
        resolved(&by_path);
    }
}
