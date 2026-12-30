// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The trust half of `cargo xtask verify-dist`: which signing key a release is
//! verified against, whether a run must verify signatures at all, and the
//! owner-provided production trust inputs.
//!
//! Everything here reads the environment through an injected lookup, so a test
//! drives each source and each blank value without touching the process
//! environment, and a run reports exactly the source it used.
//!
//! Verification has to fail closed. GitHub expands an unset secret to the empty
//! string, so a missing key looks the same as a deliberately absent one; a run
//! that asks for signatures but resolves no key must stop rather than fall back
//! to checking that a `.sig` file exists, which a signature from the wrong key,
//! truncated or corrupted would also satisfy.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

/// The file naming the public key releases are verified against. Read before the
/// inline PEM, as `install.sh` does for its public key and `cargo xtask package`
/// does for its private one.
pub(crate) const SIGNING_PUBLIC_KEY_PATH_ENV: &str = "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH";
/// The inline PEM that release and nightly CI wire from the signing-key secret.
pub(crate) const SIGNING_PUBLIC_KEY_ENV: &str = "ROCM_CLI_SIGNING_PUBLIC_KEY_PEM";
/// Set by the packaging steps; a truthy value makes the run require signatures.
pub(crate) const REQUIRE_SIGNATURE_ENV: &str = "ROCM_CLI_REQUIRE_SIGNATURE";
/// Set once per workflow from a repository variable; a truthy value makes the run
/// require the production trust inputs.
pub(crate) const REQUIRE_PRODUCTION_TRUST_ENV: &str = "ROCM_CLI_REQUIRE_PRODUCTION_TRUST";

const METADATA_PUBLIC_KEY_PATH_ENV: &str = "ROCM_CLI_METADATA_PUBLIC_KEY_PATH";
const METADATA_PUBLIC_KEY_ENV: &str = "ROCM_CLI_METADATA_PUBLIC_KEY_PEM";
const RECIPE_INDEX_PATH_ENV: &str = "ROCM_CLI_MODEL_RECIPE_INDEX_PATH";
const RECIPE_INDEX_SIGNATURE_PATH_ENV: &str = "ROCM_CLI_MODEL_RECIPE_INDEX_SIGNATURE_PATH";
const RECIPE_INDEX_PUBLIC_KEY_PATH_ENV: &str = "ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH";

/// A lookup of one environment variable, injected so tests supply their own.
pub(crate) type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

/// Checks one signature: the archive, its `.sig`, and the public key file, or
/// `None` for the key `ROCM_CLI_SIGNING_PUBLIC_KEY_PEM` holds. The real one is
/// [`crate::signing::verify`]; tests record what it is asked.
pub(crate) type Verify<'a> = &'a mut dyn FnMut(&Path, &Path, Option<&Path>) -> Result<()>;

/// The key a run verifies with and where it came from.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SigningKey {
    /// The key file, or `None` when the key is the inline PEM, which the verifier
    /// reads from the environment itself so no temporary key file is written.
    pub(crate) path: Option<PathBuf>,
    /// A label for the log line naming the key the run used.
    pub(crate) source: String,
}

/// Whether Python's `str.isspace` holds for `ch`. It is Unicode's `White_Space` and
/// the four ASCII separators U+001C to U+001F, which Rust's `char::is_whitespace`
/// leaves out. Every place the gate strips or splits text the way the script did
/// (an environment value here, a checksum sidecar in `verify_dist.rs`) uses this one
/// function, so the two cannot disagree about which characters are space.
pub(crate) fn is_python_space(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

/// Whether `text.strip()` is empty in Python: nothing but [`is_python_space`].
fn python_strip_is_empty(text: &str) -> bool {
    text.chars().all(is_python_space)
}

/// Whether `value.strip().lower()` is `1`, `true`, `yes` or `on`, the way the
/// CI helper script this mirrors reads it. Like [`crate::package::is_truthy`],
/// this is a fixed allow-list that reads every other value as off; it is not the
/// installers' switch parser, which refuses a value it does not know.
/// ASCII lowercasing is enough: no character outside ASCII lowercases to one of
/// those letters or digits. This is the parsing for the two triggers; the
/// `package` command's own [`crate::package::is_truthy`] trims with Rust's
/// whitespace and is left as it is for its callers.
fn python_truthy(text: &str) -> bool {
    matches!(
        text.trim_matches(is_python_space)
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Whether the value is blank as the script's `env_path` and `env_text` read it:
/// `not value.strip()`. A blank value is what an unset GitHub secret expands to.
pub(crate) fn is_blank(value: &OsStr) -> bool {
    python_strip_is_empty(&value.to_string_lossy())
}

/// The variable as a path, or `None` when it is unset or blank. A blank value is
/// what an unset GitHub secret expands to, so it counts as unset, not as a path.
fn env_path(env: Env, name: &str) -> Option<PathBuf> {
    env(name)
        .filter(|value| !is_blank(value))
        .map(PathBuf::from)
}

/// Whether the variable holds any text beyond whitespace.
fn env_has_text(env: Env, name: &str) -> bool {
    env(name).is_some_and(|value| !is_blank(&value))
}

/// Whether the variable holds a truthy value (`1`, `true`, `yes`, `on`).
pub(crate) fn env_is_truthy(env: Env, name: &str) -> bool {
    env(name).is_some_and(|value| python_truthy(&value.to_string_lossy()))
}

/// Whether this run must cryptographically verify signatures.
///
/// Requiring signatures means requiring they verify: checking only that a `.sig`
/// exists would pass an artifact signed by the wrong key. So whenever signatures
/// or production trust are required, or a key is named outright, so is
/// verification. A key that merely sits in the environment is not a trigger: a
/// run that asks for neither flag checks neither.
const fn verification_is_required(
    require_signatures: bool,
    require_production_trust: bool,
    explicit_public_key: Option<&Path>,
) -> bool {
    require_signatures || require_production_trust || explicit_public_key.is_some()
}

/// Resolve the public key release signatures are verified against: the key named
/// outright, then the file `ROCM_CLI_SIGNING_PUBLIC_KEY_PATH` names, then the
/// inline `ROCM_CLI_SIGNING_PUBLIC_KEY_PEM`.
///
/// A named file that does not exist is an error from [`verify_signature`] when
/// verification runs, not a reason to fall through to the next source: verifying
/// against a different key than the operator named is the failure this gate
/// exists to prevent. When no key resolves the run fails, so rotating the secret
/// away cannot quietly downgrade the gate to "a `.sig` file exists".
pub(crate) fn resolve_signing_key(env: Env, explicit: Option<&Path>) -> Result<SigningKey> {
    if let Some(explicit) = explicit {
        return Ok(SigningKey {
            path: Some(explicit.to_path_buf()),
            source: format!("--public-key {}", explicit.display()),
        });
    }
    if let Some(path) = env_path(env, SIGNING_PUBLIC_KEY_PATH_ENV) {
        let source = format!("${SIGNING_PUBLIC_KEY_PATH_ENV} ({})", path.display());
        return Ok(SigningKey {
            path: Some(path),
            source,
        });
    }
    if env_has_text(env, SIGNING_PUBLIC_KEY_ENV) {
        return Ok(SigningKey {
            path: None,
            source: format!("${SIGNING_PUBLIC_KEY_ENV}"),
        });
    }
    bail!(
        "signature verification requires a release signing public key: pass \
         --public-key or set {SIGNING_PUBLIC_KEY_PATH_ENV} or \
         {SIGNING_PUBLIC_KEY_ENV}. Verification is requested by \
         --require-signatures, --require-production-trust, --public-key, or the \
         {REQUIRE_SIGNATURE_ENV} / {REQUIRE_PRODUCTION_TRUST_ENV} \
         environment variables; the packaging steps export \
         {REQUIRE_SIGNATURE_ENV}=1, so a packaging run needs a key too."
    )
}

/// The whole verify wiring: decide, then resolve the key when it is required.
///
/// `None` means verification is off. Deciding and resolving belong together: a run
/// that requires verification but resolves no key would verify nothing while
/// reporting success.
pub(crate) fn resolve_verification(
    env: Env,
    require_signatures: bool,
    require_production_trust: bool,
    explicit_public_key: Option<&Path>,
) -> Result<Option<SigningKey>> {
    if !verification_is_required(
        require_signatures,
        require_production_trust,
        explicit_public_key,
    ) {
        return Ok(None);
    }
    resolve_signing_key(env, explicit_public_key).map(Some)
}

/// Verify `signature` over `archive` against `public_key` through `verify`.
///
/// The key file is checked for existence first, so a key the operator named that
/// is not there stops the run by name, before anything is verified. The key path
/// is handed over exactly as named, and `None` stays `None`: the inline PEM is
/// read by the verifier itself. No resolution is needed: the real verifier,
/// [`crate::signing::verify`], reads the path in this process, from the working
/// directory the existence check just used.
pub(crate) fn verify_signature(
    verify: Verify,
    archive: &Path,
    signature: &Path,
    public_key: Option<&Path>,
) -> Result<()> {
    if let Some(key) = public_key
        && !key.is_file()
    {
        bail!("public key does not exist: {}", key.display());
    }
    verify(archive, signature, public_key).map_err(|error| {
        let name = archive
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        anyhow::anyhow!("signature verification failed for {name}: {error:#}")
    })
}

/// Fail unless one of `names` holds a value.
fn require_any(env: Env, label: &str, names: &[&str]) -> Result<()> {
    if names.iter().any(|name| env_has_text(env, name)) {
        return Ok(());
    }
    bail!(
        "production trust requires {label}: set {}",
        names.join(" or ")
    )
}

/// The file the variable names, which must exist.
fn require_existing_env_path(env: Env, name: &str) -> Result<PathBuf> {
    let Some(path) = env_path(env, name) else {
        bail!("production trust requires {name}");
    };
    if !path.is_file() {
        bail!("{name} does not point to a file: {}", path.display());
    }
    Ok(path)
}

/// Fail when a variable that names a key file points at something that is not one.
fn require_named_file_exists(env: Env, name: &str) -> Result<()> {
    if let Some(path) = env_path(env, name)
        && !path.is_file()
    {
        bail!("{name} does not point to a file: {}", path.display());
    }
    Ok(())
}

/// Validate only the owner-provided production trust inputs, all read from the
/// environment.
///
/// The signing-key check is not redundant with [`resolve_signing_key`]: a key
/// named with `--public-key` satisfies the resolver with no variable set, and this
/// check still requires the environment to name a release signing key, as the
/// script did. `a_named_public_key_does_not_satisfy_the_production_trust_inputs`
/// in `verify_dist.rs` runs that case.
pub(crate) fn validate_production_trust(env: Env) -> Result<Vec<String>> {
    let mut messages = Vec::new();
    require_any(
        env,
        "the release signing public key",
        &[SIGNING_PUBLIC_KEY_PATH_ENV, SIGNING_PUBLIC_KEY_ENV],
    )?;
    require_named_file_exists(env, SIGNING_PUBLIC_KEY_PATH_ENV)?;
    messages.push("release signing public key configured".to_owned());

    require_any(
        env,
        "the runtime metadata public key",
        &[METADATA_PUBLIC_KEY_PATH_ENV, METADATA_PUBLIC_KEY_ENV],
    )?;
    require_named_file_exists(env, METADATA_PUBLIC_KEY_PATH_ENV)?;
    messages.push("runtime metadata public key configured".to_owned());

    let index_path = require_existing_env_path(env, RECIPE_INDEX_PATH_ENV)?;
    let signature_path = env_path(env, RECIPE_INDEX_SIGNATURE_PATH_ENV).unwrap_or_else(|| {
        let mut name = index_path.clone().into_os_string();
        name.push(".sig");
        PathBuf::from(name)
    });
    if !signature_path.is_file() {
        bail!(
            "model recipe index signature is missing: {}",
            signature_path.display()
        );
    }
    require_existing_env_path(env, RECIPE_INDEX_PUBLIC_KEY_PATH_ENV)?;
    messages.push("model recipe index, signature, and public key configured".to_owned());
    Ok(messages)
}

#[cfg(test)]
pub(crate) mod fixtures {
    use std::collections::BTreeMap;
    use std::ffi::OsString;

    /// An environment lookup over a fixed set of variables.
    pub(crate) fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> + use<> {
        let map: BTreeMap<String, OsString> = pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), OsString::from(*value)))
            .collect();
        move |name: &str| map.get(name).cloned()
    }

    /// Every character Python's `str.isspace` holds for (the CPython documentation's
    /// definition, checked against `python3` over all code points when this was
    /// written): the whitespace Rust's `trim` knows and U+001C to U+001F.
    pub(crate) const PYTHON_SPACE: &[char] = &[
        '\t', '\n', '\u{b}', '\u{c}', '\r', '\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}', ' ', '\u{85}',
        '\u{a0}', '\u{1680}', '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}',
        '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}', '\u{2009}', '\u{200a}', '\u{2028}',
        '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}',
    ];
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::fixtures::{PYTHON_SPACE, env_of};
    use super::*;

    const INLINE_PEM: &str = "-----BEGIN PUBLIC KEY-----\nself-test\n";

    #[test]
    fn a_key_that_resolves_nowhere_is_a_hard_failure() {
        let env = env_of(&[]);
        let error = resolve_signing_key(&env, None).expect_err("no key");
        assert!(format!("{error:#}").contains("requires a release signing public key"));
    }

    #[test]
    fn an_empty_key_is_the_same_failure_as_an_absent_one() {
        // GitHub expands an unset secret to the empty string.
        let env = env_of(&[
            (SIGNING_PUBLIC_KEY_ENV, ""),
            (SIGNING_PUBLIC_KEY_PATH_ENV, ""),
        ]);
        assert!(resolve_signing_key(&env, None).is_err());
    }

    #[test]
    fn the_inline_pem_resolves_to_no_path_and_names_itself() {
        let env = env_of(&[(SIGNING_PUBLIC_KEY_ENV, INLINE_PEM)]);
        let key = resolve_signing_key(&env, None).expect("the inline pem resolves");
        assert_eq!(key.path, None);
        assert_eq!(key.source, format!("${SIGNING_PUBLIC_KEY_ENV}"));
    }

    #[test]
    fn a_named_key_file_wins_over_the_inline_pem_even_when_it_is_absent() {
        // The file is deliberately never created: a named key that is not there
        // must still win resolution, and fail later by name, rather than be passed
        // over for the PEM.
        let env = env_of(&[
            (SIGNING_PUBLIC_KEY_ENV, INLINE_PEM),
            (
                SIGNING_PUBLIC_KEY_PATH_ENV,
                "/nonexistent/configured-key.pem",
            ),
        ]);
        let key = resolve_signing_key(&env, None).expect("the path resolves");
        assert_eq!(
            key.path.as_deref(),
            Some(Path::new("/nonexistent/configured-key.pem"))
        );
        assert_eq!(
            key.source,
            format!("${SIGNING_PUBLIC_KEY_PATH_ENV} (/nonexistent/configured-key.pem)")
        );
    }

    #[test]
    fn a_whitespace_only_path_falls_through_to_the_inline_pem() {
        // The strip matters: a padded secret would otherwise become a path no file
        // sits at, and the release would be verified against a key that does not
        // exist while the pinned-key cross-check used the PEM.
        for blank in ["   ", "\t\n"] {
            let env = env_of(&[
                (SIGNING_PUBLIC_KEY_ENV, INLINE_PEM),
                (SIGNING_PUBLIC_KEY_PATH_ENV, blank),
            ]);
            let key = resolve_signing_key(&env, None).expect("falls through");
            assert_eq!(key.path, None, "blank path {blank:?}");
            assert_eq!(key.source, format!("${SIGNING_PUBLIC_KEY_ENV}"));
        }
    }

    #[test]
    fn a_key_named_outright_wins_over_the_environment() {
        let env = env_of(&[
            (SIGNING_PUBLIC_KEY_ENV, INLINE_PEM),
            (
                SIGNING_PUBLIC_KEY_PATH_ENV,
                "/nonexistent/configured-key.pem",
            ),
        ]);
        let explicit = Path::new("/nonexistent/explicit-public-key.pem");
        let key = resolve_signing_key(&env, Some(explicit)).expect("explicit resolves");
        assert_eq!(key.path.as_deref(), Some(explicit));
        assert_eq!(
            key.source,
            "--public-key /nonexistent/explicit-public-key.pem"
        );
    }

    #[test]
    fn each_trigger_forces_verification_and_nothing_else_does() {
        assert!(verification_is_required(true, false, None));
        assert!(verification_is_required(false, true, None));
        assert!(verification_is_required(
            false,
            false,
            Some(Path::new("/nonexistent/key.pem"))
        ));
        // Otherwise an ordinary run would demand a key it has no reason to need.
        assert!(!verification_is_required(false, false, None));
    }

    #[test]
    fn requiring_verification_also_resolves_a_key() {
        let env = env_of(&[(
            SIGNING_PUBLIC_KEY_PATH_ENV,
            "/nonexistent/configured-key.pem",
        )]);
        let on = resolve_verification(&env, true, false, None)
            .expect("resolves")
            .expect("verification is on");
        assert_eq!(
            on.path.as_deref(),
            Some(Path::new("/nonexistent/configured-key.pem"))
        );
        assert!(!on.source.is_empty());
        // Required but unresolvable is an error, never a quiet "off".
        assert!(resolve_verification(&env_of(&[]), true, false, None).is_err());
        assert!(resolve_verification(&env_of(&[]), false, true, None).is_err());
    }

    #[test]
    fn a_key_in_the_environment_alone_turns_nothing_on() {
        // A configured PEM used to trigger verification by itself. That trigger was
        // removed: a run that asks for neither flag checks neither, so only a run
        // with the PEM set can tell the two apart.
        let env = env_of(&[(SIGNING_PUBLIC_KEY_ENV, INLINE_PEM)]);
        assert_eq!(
            resolve_verification(&env, false, false, None).unwrap(),
            None
        );
        let env = env_of(&[(SIGNING_PUBLIC_KEY_PATH_ENV, "/nonexistent/key.pem")]);
        assert_eq!(
            resolve_verification(&env, false, false, None).unwrap(),
            None
        );
    }

    #[test]
    fn python_space_is_exactly_the_characters_python_calls_whitespace() {
        for code in 0..=0x10_ffff_u32 {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            assert_eq!(
                is_python_space(ch),
                PYTHON_SPACE.contains(&ch),
                "U+{code:04X}"
            );
        }
    }

    #[test]
    fn the_truthy_vocabulary_is_the_scripts() {
        for value in ["1", "true", "TRUE", " Yes ", "on", "On\t", "\nTrUe\r\n"] {
            assert!(env_is_truthy(&env_of(&[("X", value)]), "X"), "{value:?}");
        }
        for value in [
            "0",
            "false",
            "no",
            "off",
            "",
            "  ",
            "\u{1f}",
            "1 1",
            "yes please",
        ] {
            assert!(!env_is_truthy(&env_of(&[("X", value)]), "X"), "{value:?}");
        }
        assert!(!env_is_truthy(&env_of(&[]), "X"));
        // Python's `strip()` takes every one of its whitespace characters off both
        // ends, the four ASCII separators among them: Rust's `trim` leaves those on,
        // which read `ROCM_CLI_REQUIRE_SIGNATURE="\x1f1"` as false.
        for space in PYTHON_SPACE {
            for core in ["1", "TRUE", "yes", "On"] {
                let value = format!("{space}{core}{space}");
                assert!(env_is_truthy(&env_of(&[("X", &value)]), "X"), "{value:?}");
            }
        }
    }

    #[test]
    fn a_value_of_only_python_space_is_blank_and_falls_through() {
        // The script's `env_path` and `env_text` fall through on `not value.strip()`.
        let pem_only = |path_value: &str| {
            env_of(&[
                (SIGNING_PUBLIC_KEY_PATH_ENV, path_value),
                (SIGNING_PUBLIC_KEY_ENV, INLINE_PEM),
            ])
        };
        for space in PYTHON_SPACE {
            let blank = format!("{space}{space}");
            let key = resolve_signing_key(&pem_only(&blank), None).expect("falls through");
            assert_eq!(key.path, None, "{blank:?} named a file");
            assert_eq!(
                key.source,
                format!("${SIGNING_PUBLIC_KEY_ENV}"),
                "{blank:?}"
            );
            // And a PEM that is only space is no key at all.
            let env = env_of(&[(SIGNING_PUBLIC_KEY_ENV, &blank)]);
            assert!(resolve_signing_key(&env, None).is_err(), "{blank:?}");
        }
        // Not blank: a value with anything else in it names a file.
        let key = resolve_signing_key(&pem_only("\u{1f}k.pem"), None).expect("a path");
        assert_eq!(key.path, Some(PathBuf::from("\u{1f}k.pem")));
    }

    fn trust_inputs(dir: &Path) -> Vec<(&'static str, String)> {
        let files = [
            ("release-signing-public.pem", SIGNING_PUBLIC_KEY_PATH_ENV),
            ("metadata-public.pem", METADATA_PUBLIC_KEY_PATH_ENV),
            ("model-recipes.json", RECIPE_INDEX_PATH_ENV),
            ("model-recipes.json.sig", RECIPE_INDEX_SIGNATURE_PATH_ENV),
            ("model-recipes-public.pem", RECIPE_INDEX_PUBLIC_KEY_PATH_ENV),
        ];
        files
            .iter()
            .map(|(file, variable)| {
                let path = dir.join(file);
                fs::write(&path, format!("self-test placeholder for {file}\n")).expect("write");
                (*variable, path.to_string_lossy().into_owned())
            })
            .collect()
    }

    fn lookup(inputs: &[(&'static str, String)]) -> impl Fn(&str) -> Option<OsString> + use<> {
        let pairs: Vec<(&str, &str)> = inputs
            .iter()
            .map(|(name, value)| (*name, value.as_str()))
            .collect();
        env_of(&pairs)
    }

    #[test]
    fn production_trust_inputs_all_present_are_accepted() {
        let dir = tempfile::tempdir().expect("scratch");
        let inputs = trust_inputs(dir.path());
        assert_eq!(
            validate_production_trust(&lookup(&inputs)).expect("accepted"),
            [
                "release signing public key configured",
                "runtime metadata public key configured",
                "model recipe index, signature, and public key configured",
            ]
        );
    }

    #[test]
    fn production_trust_keys_given_as_inline_pems_are_accepted() {
        // The two public keys may come from the inline PEM variables instead of key
        // files; the recipe index and its public key still have to be files.
        let dir = tempfile::tempdir().expect("scratch");
        let mut inputs = trust_inputs(dir.path());
        inputs.retain(|(name, _)| {
            *name != SIGNING_PUBLIC_KEY_PATH_ENV && *name != METADATA_PUBLIC_KEY_PATH_ENV
        });
        inputs.push((SIGNING_PUBLIC_KEY_ENV, INLINE_PEM.to_owned()));
        inputs.push((METADATA_PUBLIC_KEY_ENV, INLINE_PEM.to_owned()));
        assert_eq!(
            validate_production_trust(&lookup(&inputs)).expect("accepted"),
            [
                "release signing public key configured",
                "runtime metadata public key configured",
                "model recipe index, signature, and public key configured",
            ]
        );
        // Neither spelling of a key present is still a rejection.
        inputs.retain(|(name, _)| *name != METADATA_PUBLIC_KEY_ENV);
        let text = format!(
            "{:#}",
            validate_production_trust(&lookup(&inputs)).expect_err("no metadata key")
        );
        assert!(
            text.contains("production trust requires the runtime metadata public key"),
            "{text}"
        );
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    /// The variable names are a value matched across files: the workflows set them,
    /// `install.sh` reads two of them, and the tests above match on these same
    /// constants, so a misspelled constant would leave every other test green while
    /// the gate read a variable nothing sets. This pins each constant to its literal
    /// value and ties the ones the workflows set, and the two `install.sh` reads, to
    /// the files themselves. The three variables no workflow sets
    /// (`..._PUBLIC_KEY_PATH` for the release and metadata keys, and the recipe
    /// index signature path) are pinned by value alone.
    #[test]
    fn the_variable_names_are_the_ones_the_workflows_and_the_installer_use() {
        for (constant, literal) in [
            (
                SIGNING_PUBLIC_KEY_PATH_ENV,
                "ROCM_CLI_SIGNING_PUBLIC_KEY_PATH",
            ),
            (SIGNING_PUBLIC_KEY_ENV, "ROCM_CLI_SIGNING_PUBLIC_KEY_PEM"),
            (REQUIRE_SIGNATURE_ENV, "ROCM_CLI_REQUIRE_SIGNATURE"),
            (
                REQUIRE_PRODUCTION_TRUST_ENV,
                "ROCM_CLI_REQUIRE_PRODUCTION_TRUST",
            ),
            (
                METADATA_PUBLIC_KEY_PATH_ENV,
                "ROCM_CLI_METADATA_PUBLIC_KEY_PATH",
            ),
            (METADATA_PUBLIC_KEY_ENV, "ROCM_CLI_METADATA_PUBLIC_KEY_PEM"),
            (RECIPE_INDEX_PATH_ENV, "ROCM_CLI_MODEL_RECIPE_INDEX_PATH"),
            (
                RECIPE_INDEX_SIGNATURE_PATH_ENV,
                "ROCM_CLI_MODEL_RECIPE_INDEX_SIGNATURE_PATH",
            ),
            (
                RECIPE_INDEX_PUBLIC_KEY_PATH_ENV,
                "ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH",
            ),
        ] {
            assert_eq!(constant, literal);
        }

        let root = repo_root();
        for (workflow, text) in [
            (
                "release.yml",
                fs::read_to_string(root.join(".github/workflows/release.yml"))
                    .expect("read release.yml"),
            ),
            (
                "nightly.yml",
                fs::read_to_string(root.join(".github/workflows/nightly.yml"))
                    .expect("read nightly.yml"),
            ),
        ] {
            // Set for the whole workflow: an `env:` entry indented two spaces.
            for name in [
                SIGNING_PUBLIC_KEY_ENV,
                REQUIRE_PRODUCTION_TRUST_ENV,
                METADATA_PUBLIC_KEY_ENV,
                RECIPE_INDEX_PATH_ENV,
                RECIPE_INDEX_PUBLIC_KEY_PATH_ENV,
            ] {
                assert!(
                    text.lines()
                        .any(|line| line.starts_with(&format!("  {name}:"))),
                    "{workflow} does not set {name} for the workflow"
                );
            }
            // Each workflow's two signing jobs, Linux and Windows, run the packaging
            // action with `signed: "true"`, which is what makes the action set
            // `REQUIRE_SIGNATURE_ENV` (checked below).
            let signed_runs = text
                .lines()
                .filter(|line| line.trim() == "signed: \"true\"")
                .count();
            assert_eq!(
                signed_runs, 2,
                "{workflow} runs the packaging action signed {signed_runs} time(s), expected \
                 the two signing jobs"
            );
        }
        // The action sets it on its packaging step, Linux and Windows, one step each,
        // and only when it is asked to sign.
        let action = fs::read_to_string(root.join(".github/actions/package-dist/action.yml"))
            .expect("read package-dist/action.yml");
        let on_steps = action
            .lines()
            .filter(|line| {
                line.trim()
                    == format!(
                        "{REQUIRE_SIGNATURE_ENV}: ${{{{ inputs.signed == 'true' && '1' || '' }}}}"
                    )
            })
            .count();
        assert_eq!(
            on_steps, 2,
            "package-dist sets {REQUIRE_SIGNATURE_ENV} on {on_steps} step(s), expected the two packaging steps"
        );

        let installer = fs::read_to_string(root.join("install.sh")).expect("read install.sh");
        for name in [SIGNING_PUBLIC_KEY_PATH_ENV, SIGNING_PUBLIC_KEY_ENV] {
            assert!(installer.contains(name), "install.sh does not read {name}");
        }
    }

    #[test]
    fn missing_production_trust_inputs_are_rejected() {
        let error = validate_production_trust(&env_of(&[])).expect_err("nothing configured");
        assert!(
            format!("{error:#}")
                .contains("production trust requires the release signing public key")
        );
    }

    #[test]
    fn each_production_trust_input_is_required_on_its_own() {
        let dir = tempfile::tempdir().expect("scratch");
        let inputs = trust_inputs(dir.path());
        for (missing, needle) in [
            (
                SIGNING_PUBLIC_KEY_PATH_ENV,
                "production trust requires the release signing public key",
            ),
            (
                METADATA_PUBLIC_KEY_PATH_ENV,
                "production trust requires the runtime metadata public key",
            ),
            (
                RECIPE_INDEX_PATH_ENV,
                "production trust requires ROCM_CLI_MODEL_RECIPE_INDEX_PATH",
            ),
            (
                RECIPE_INDEX_PUBLIC_KEY_PATH_ENV,
                "production trust requires ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH",
            ),
        ] {
            let without: Vec<_> = inputs
                .iter()
                .filter(|(name, _)| *name != missing)
                .cloned()
                .collect();
            let text = format!(
                "{:#}",
                validate_production_trust(&lookup(&without)).expect_err(missing)
            );
            assert!(text.contains(needle), "{missing}: {text}");
        }
    }

    #[test]
    fn a_named_production_trust_file_that_is_not_there_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        for variable in [
            SIGNING_PUBLIC_KEY_PATH_ENV,
            METADATA_PUBLIC_KEY_PATH_ENV,
            RECIPE_INDEX_PATH_ENV,
            RECIPE_INDEX_PUBLIC_KEY_PATH_ENV,
        ] {
            let mut inputs = trust_inputs(dir.path());
            for (name, value) in &mut inputs {
                if *name == variable {
                    *value = dir.path().join("absent.pem").to_string_lossy().into_owned();
                }
            }
            let text = format!(
                "{:#}",
                validate_production_trust(&lookup(&inputs)).expect_err(variable)
            );
            assert!(
                text.contains(&format!("{variable} does not point to a file")),
                "{variable}: {text}"
            );
        }
    }

    #[test]
    fn a_recipe_index_without_a_signature_is_rejected_by_either_spelling() {
        let dir = tempfile::tempdir().expect("scratch");
        let mut inputs = trust_inputs(dir.path());
        // Named signature path that is not there.
        for (name, value) in &mut inputs {
            if *name == RECIPE_INDEX_SIGNATURE_PATH_ENV {
                *value = dir
                    .path()
                    .join("no-such.sig")
                    .to_string_lossy()
                    .into_owned();
            }
        }
        let text = format!(
            "{:#}",
            validate_production_trust(&lookup(&inputs)).expect_err("named")
        );
        assert!(
            text.contains("model recipe index signature is missing"),
            "{text}"
        );
        // No signature path named: the index path plus `.sig` is looked for.
        let mut unnamed = trust_inputs(dir.path());
        unnamed.retain(|(name, _)| *name != RECIPE_INDEX_SIGNATURE_PATH_ENV);
        assert!(validate_production_trust(&lookup(&unnamed)).is_ok());
        fs::remove_file(dir.path().join("model-recipes.json.sig")).expect("remove");
        let text = format!(
            "{:#}",
            validate_production_trust(&lookup(&unnamed)).expect_err("implied")
        );
        assert!(text.contains("model-recipes.json.sig"), "{text}");
    }

    #[test]
    fn a_named_key_that_is_not_a_file_stops_verification_before_it_runs() {
        let mut calls = 0;
        let mut verify = |_: &Path, _: &Path, _: Option<&Path>| {
            calls += 1;
            Ok(())
        };
        let error = verify_signature(
            &mut verify,
            Path::new("a.tar.gz"),
            Path::new("a.tar.gz.sig"),
            Some(Path::new("/nonexistent/key.pem")),
        )
        .expect_err("a missing key");
        assert!(format!("{error:#}").contains("public key does not exist: /nonexistent/key.pem"));
        assert_eq!(
            calls, 0,
            "nothing may be verified against a key that is not there"
        );
    }

    #[test]
    fn the_verifier_gets_the_key_path_as_named_or_none_and_its_failure_names_the_archive() {
        let dir = tempfile::tempdir().expect("scratch");
        fs::write(dir.path().join("key.pem"), INLINE_PEM).expect("write");
        // Named with a `.` component, so that a path rewritten on its way to the
        // verifier would differ byte for byte. `Path` equality ignores that
        // component, so the raw strings are compared.
        let key = dir.path().join(".").join("key.pem");
        assert_ne!(
            key.as_os_str(),
            key.canonicalize().expect("canonical").as_os_str()
        );
        let mut seen: Vec<Option<OsString>> = Vec::new();
        let mut verify = |_: &Path, _: &Path, key: Option<&Path>| {
            seen.push(key.map(|key| key.as_os_str().to_owned()));
            Ok(())
        };
        verify_signature(
            &mut verify,
            Path::new("a.tar.gz"),
            Path::new("a.tar.gz.sig"),
            Some(&key),
        )
        .expect("verifies");
        verify_signature(
            &mut verify,
            Path::new("a.tar.gz"),
            Path::new("a.tar.gz.sig"),
            None,
        )
        .expect("verifies");
        assert_eq!(seen, [Some(key.as_os_str().to_owned()), None]);

        let mut failing =
            |_: &Path, _: &Path, _: Option<&Path>| anyhow::bail!("bad signature bytes");
        let error = verify_signature(
            &mut failing,
            Path::new("dir/a.tar.gz"),
            Path::new("x.sig"),
            None,
        )
        .expect_err("fails");
        assert_eq!(
            format!("{error:#}"),
            "signature verification failed for a.tar.gz: bad signature bytes"
        );
    }
}
