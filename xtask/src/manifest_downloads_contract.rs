// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Static contract test: `MANIFEST.md` names every host the shipped code
//! fetches from.
//!
//! Structural guard for ROCMAI-1709. The manifest's "Runtime-Downloaded Assets"
//! section is hand-written, and nothing tied it to the code: ComfyUI's source
//! archive and the AIM engine's container registry were downloaded at runtime
//! and recorded nowhere, so their integrity was invisible to anyone reading the
//! manifest. The generated Cargo table is checked by `cargo xtask manifest
//! --check`; this is the same kind of check for the prose section.
//!
//! The check reads production source as syntax (the tree
//! [`crate::module_size::visit_production_files`] walks, so `#[cfg(test)]` items
//! and doc comments are not read) and collects every string literal that holds
//! an `http://` or `https://` URL. A `{NAME}` placeholder is replaced by the
//! `&str` constant of that name in the same file. Each URL is reduced to a
//! [`source_key`] (its host, and for the code-hosting hosts the repository too,
//! because `github.com` alone would excuse any repository), and each key must
//! either appear in `MANIFEST.md` or be listed in [`NOT_A_DOWNLOAD`] with the
//! reason it is not a download. `xtask/` is development tooling and is not
//! read.
//!
//! What this does **not** claim: it reads literals, so it cannot see a URL
//! assembled at runtime, a host held in another file's constant, a host that is
//! only known at runtime (a `{host}` placeholder: the local servers the CLI
//! talks to), or a download whose address the user supplies (a model
//! repository, a registry image reference, a mirror override). Those are named
//! in the manifest by hand, and the check for them is review. It also cannot say
//! that the manifest text around a host is true, only that the host is named.
//!
//! It also holds the manifest's version line to the one thing that stays true:
//! `[workspace.package] version` is a shared placeholder that no release bumps
//! (`docs/release-trust.md`, "Version mapping"), so a hand-written number there
//! goes stale at the first release.
//!
//! Bidirectional: a [`NOT_A_DOWNLOAD`] entry whose host no production literal
//! uses any more fails too, so the list cannot outlive the code it excuses.

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;

    use proc_macro2::{TokenStream, TokenTree};
    use quote::ToTokens;
    use syn::{ImplItem, Item};

    use crate::module_size::{attrs_are_test_gated, impl_item_attrs, item_attrs};

    /// Sources named in a URL by production code that are not a download, each
    /// with why. Adding one here is a reviewed claim that nothing is fetched
    /// from it and installed or run; a source that is fetched from belongs in
    /// `MANIFEST.md` instead.
    const NOT_A_DOWNLOAD: &[(&str, &str)] = &[
        (
            "aka.ms",
            "the Visual C++ redistributable link in the text `rocm fix` and `rocm diagnose` print for the user",
        ),
        (
            "api.anthropic.com",
            "the chat provider's API endpoint: requests and answers, no artifact is fetched",
        ),
        (
            "api.openai.com",
            "the chat provider's API endpoint: requests and answers, no artifact is fetched",
        ),
        (
            "download.pytorch.org",
            "an index URL inside the `pip install` advice the CLI prints; rocm-cli never reads it",
        ),
        (
            "github.com/ROCm/TheRock",
            "a link in advice text; the SDK itself is named under its AMD-hosted indexes",
        ),
        (
            "github.com/ROCm/ROCm",
            "the issue tracker link a diagnose report routes a failure to",
        ),
        (
            "github.com/ggml-org/llama.cpp",
            "the issue tracker link in a diagnose report",
        ),
        (
            "github.com/pytorch/pytorch",
            "the issue tracker link a diagnose report routes a failure to",
        ),
        (
            "host",
            "the `http://host:port` placeholder in a usage hint, not an address",
        ),
        ("rocm.docs.amd.com", "documentation links in printed advice"),
        (
            "www.amd.com",
            "support and download-page links in printed advice",
        ),
    ];

    /// Hosts whose URLs name a repository in their first path segments, and how
    /// many segments that takes (`api.github.com/repos/<owner>/<repo>`).
    const REPOSITORY_HOSTS: &[(&str, usize)] = &[
        ("github.com", 2),
        ("raw.githubusercontent.com", 2),
        ("api.github.com", 3),
    ];

    /// Every string literal in `tokens`, skipping the `#[doc = ".."]` attributes
    /// a `///` comment becomes, and descending into every group.
    fn string_literals(tokens: TokenStream, out: &mut Vec<String>) {
        let mut iter = tokens.into_iter().peekable();
        while let Some(tree) = iter.next() {
            match tree {
                TokenTree::Punct(p) if p.as_char() == '#' => {
                    // `#[doc = ".."]` or `#![doc = ".."]`: the group after `#`
                    // (and an optional `!`) is the attribute body.
                    if matches!(iter.peek(), Some(TokenTree::Punct(b)) if b.as_char() == '!') {
                        iter.next();
                    }
                    if let Some(TokenTree::Group(group)) = iter.peek() {
                        let is_doc = matches!(
                            group.stream().into_iter().next(),
                            Some(TokenTree::Ident(ident)) if ident == "doc"
                        );
                        if is_doc {
                            iter.next();
                        }
                    }
                }
                TokenTree::Group(group) => string_literals(group.stream(), out),
                TokenTree::Literal(literal) => {
                    if let Ok(lit) = syn::parse_str::<syn::LitStr>(&literal.to_string()) {
                        out.push(lit.value());
                    }
                }
                _ => {}
            }
        }
    }

    /// The literals of every item of `items` that is not test-gated. A test
    /// item nested inside a function body is not seen, as
    /// `module_size.rs` documents for its own count.
    fn production_literals(items: &[Item], out: &mut Vec<String>) {
        for item in items {
            if attrs_are_test_gated(item_attrs(item)).expect("cfg attributes parse") {
                continue;
            }
            match item {
                Item::Mod(module) => {
                    if let Some((_, inner)) = &module.content {
                        production_literals(inner, out);
                    }
                }
                Item::Impl(imp) => {
                    for member in imp.items.iter().filter(|member| {
                        !attrs_are_test_gated(impl_item_attrs(member))
                            .expect("cfg attributes parse")
                    }) {
                        let member: &ImplItem = member;
                        string_literals(member.to_token_stream(), out);
                    }
                }
                other => string_literals(other.to_token_stream(), out),
            }
        }
    }

    /// `const NAME: &str = "value";` items of one file, for resolving a
    /// `{NAME}` placeholder in a URL.
    fn str_consts(items: &[Item]) -> BTreeMap<String, String> {
        let mut consts = BTreeMap::new();
        for item in items {
            if let Item::Const(constant) = item
                && let syn::Expr::Lit(expr) = &*constant.expr
                && let syn::Lit::Str(value) = &expr.lit
            {
                consts.insert(constant.ident.to_string(), value.value());
            }
        }
        consts
    }

    /// `literal` with every `{NAME}` that names a constant of the file replaced
    /// by its value.
    fn expand(literal: &str, consts: &BTreeMap<String, String>) -> String {
        consts
            .iter()
            .fold(literal.to_owned(), |text, (name, value)| {
                text.replace(&format!("{{{name}}}"), value)
            })
    }

    /// What a URL is fetched from: its host, and for a repository host
    /// ([`REPOSITORY_HOSTS`]) the repository too. `None` for a host only known
    /// at runtime or a loopback, wildcard or reserved-for-tests name.
    fn source_key(host: &str, path: &str) -> Option<String> {
        let local = host == "localhost"
            || host == "0.0.0.0"
            || host.starts_with("127.")
            || host.starts_with('[')
            || matches!(
                host.rsplit('.').next(),
                Some("invalid" | "test" | "example")
            )
            || host == "example.com"
            || host == "example.org";
        if host.is_empty() || host.contains(['{', '}']) || local {
            return None;
        }
        let Some((_, segments)) = REPOSITORY_HOSTS.iter().find(|(name, _)| *name == host) else {
            return Some(host.to_owned());
        };
        let path: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
        if path.len() < *segments || path.iter().take(*segments).any(|part| part.contains('{')) {
            return Some(host.to_owned());
        }
        Some(format!("{host}/{}", path[..*segments].join("/")))
    }

    /// The [`source_key`] of every `http(s)://` URL in `literal`.
    fn keys_in(literal: &str) -> Vec<String> {
        let mut keys = Vec::new();
        let mut rest = literal;
        while let Some(at) = rest.find("://") {
            let scheme_ok = rest[..at].ends_with("https") || rest[..at].ends_with("http");
            let after = &rest[at + 3..];
            rest = after;
            if !scheme_ok {
                continue;
            }
            let url_end = after
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | '>' | ')' | '?' | '#')
                })
                .unwrap_or(after.len());
            let url = &after[..url_end];
            let host_end = url.find(['/', ':']).unwrap_or(url.len());
            let path = url[host_end..].trim_start_matches(|c| c != '/');
            if let Some(key) = source_key(&url[..host_end], path) {
                keys.push(key);
            }
        }
        keys
    }

    /// Whether `manifest` names `key`: as a whole host or repository, so that
    /// `repo.amd.com` is not found inside `stable.repo.amd.com`, and
    /// `github.com` is not found inside `api.github.com`.
    fn mentions(manifest: &str, key: &str) -> bool {
        manifest.match_indices(key).any(|(at, _)| {
            let before = manifest[..at].chars().next_back();
            let after = manifest[at + key.len()..].chars().next();
            let name_char = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_');
            !before.is_some_and(name_char) && !after.is_some_and(|c| c.is_ascii_alphanumeric())
        })
    }

    /// The keys with no manifest mention and no [`NOT_A_DOWNLOAD`] entry, and
    /// the [`NOT_A_DOWNLOAD`] entries no key uses.
    fn verdict(
        found: &BTreeMap<String, BTreeSet<String>>,
        manifest: &str,
        not_a_download: &[(&str, &str)],
    ) -> (Vec<String>, Vec<String>) {
        let excused: BTreeSet<&str> = not_a_download.iter().map(|(key, _)| *key).collect();
        let missing = found
            .iter()
            .filter(|(key, _)| !excused.contains(key.as_str()) && !mentions(manifest, key))
            .map(|(key, files)| {
                format!(
                    "{key} (read in {})",
                    files.iter().cloned().collect::<Vec<_>>().join(", ")
                )
            })
            .collect();
        let stale = excused
            .iter()
            .filter(|key| !found.contains_key(**key))
            .map(|key| (*key).to_owned())
            .collect();
        (missing, stale)
    }

    /// Every source a production file names in a URL, with the files naming it.
    fn production_sources() -> BTreeMap<String, BTreeSet<String>> {
        let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut files_read = 0;
        crate::module_size::visit_production_files(|file, parsed| {
            if file.starts_with("xtask/") {
                return Ok(());
            }
            files_read += 1;
            let consts = str_consts(&parsed.items);
            let mut literals = Vec::new();
            production_literals(&parsed.items, &mut literals);
            for literal in literals {
                for key in keys_in(&expand(&literal, &consts)) {
                    found.entry(key).or_default().insert(file.to_owned());
                }
            }
            Ok(())
        })
        .expect("the production source tree can be walked");
        assert!(
            files_read > 0,
            "the walk found no source files; it is broken, not the tree"
        );
        found
    }

    fn manifest() -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../MANIFEST.md");
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
    }

    fn sources(entries: &[(&str, &[&str])]) -> BTreeMap<String, BTreeSet<String>> {
        entries
            .iter()
            .map(|(key, files)| {
                (
                    (*key).to_owned(),
                    files.iter().map(|f| (*f).to_owned()).collect(),
                )
            })
            .collect()
    }

    #[test]
    fn manifest_names_every_source_production_code_fetches_from() {
        let found = production_sources();
        assert!(
            found.contains_key("github.com/comfyanonymous/ComfyUI"),
            "the scan no longer sees the ComfyUI archive URL it exists to catch; found: {:?}",
            found.keys().collect::<Vec<_>>()
        );
        let (missing, stale) = verdict(&found, &manifest(), NOT_A_DOWNLOAD);
        assert!(
            missing.is_empty(),
            "production code names these sources, and MANIFEST.md (\"Runtime-Downloaded Assets\") \
             does not. Add each with what is fetched and how it is verified, or, for one that is \
             not a download, add it to NOT_A_DOWNLOAD with the reason:\n  {}",
            missing.join("\n  ")
        );
        assert!(
            stale.is_empty(),
            "NOT_A_DOWNLOAD lists sources no production code names any more; remove them:\n  {}",
            stale.join("\n  ")
        );
    }

    #[test]
    fn manifest_states_no_hand_written_version_number() {
        let text = manifest();
        let stale: Vec<&str> = text
            .lines()
            .filter(|line| {
                line.trim_start_matches(['-', ' '])
                    .strip_prefix("**Version**:")
                    .is_some_and(|value| value.trim().starts_with(|c: char| c.is_ascii_digit()))
            })
            .collect();
        assert!(
            stale.is_empty(),
            "MANIFEST.md states a version number by hand ({stale:?}); the workspace version is a \
             placeholder no release bumps, so say the version is the release tag's instead"
        );
    }

    #[test]
    fn a_download_added_without_a_manifest_entry_is_reported() {
        let found = sources(&[("downloads.example-cdn.net", &["apps/rocm/src/new.rs"])]);
        let (missing, stale) = verdict(&found, "mirror: stable.repo.amd.com", &[]);
        assert_eq!(
            missing,
            vec!["downloads.example-cdn.net (read in apps/rocm/src/new.rs)".to_owned()]
        );
        assert!(stale.is_empty());
    }

    #[test]
    fn a_named_source_and_an_excused_source_pass() {
        let found = sources(&[("stable.repo.amd.com", &["a.rs"]), ("aka.ms", &["b.rs"])]);
        let (missing, stale) = verdict(
            &found,
            "from https://stable.repo.amd.com/rocm",
            &[("aka.ms", "a link")],
        );
        assert!(
            missing.is_empty() && stale.is_empty(),
            "{missing:?} {stale:?}"
        );
    }

    #[test]
    fn an_excuse_for_a_source_no_code_names_is_stale() {
        let (missing, stale) = verdict(&BTreeMap::new(), "", &[("aka.ms", "a link")]);
        assert!(missing.is_empty());
        assert_eq!(stale, vec!["aka.ms".to_owned()]);
    }

    #[test]
    fn a_host_is_not_found_inside_a_longer_one() {
        assert!(!mentions("https://stable.repo.amd.com/", "repo.amd.com"));
        assert!(!mentions(
            "https://api.github.com/repos/o/r",
            "github.com/o/r"
        ));
        assert!(mentions(
            "served from `https://repo.amd.com/rocm/whl`",
            "repo.amd.com"
        ));
        assert!(mentions(
            "(github.com/astral-sh/uv/releases/)",
            "github.com/astral-sh/uv"
        ));
        assert!(!mentions(
            "github.com/astral-sh/uvx",
            "github.com/astral-sh/uv"
        ));
    }

    #[test]
    fn a_repository_host_is_keyed_by_its_repository() {
        assert_eq!(
            keys_in("https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz"),
            ["github.com/comfyanonymous/ComfyUI"]
        );
        assert_eq!(
            keys_in("https://api.github.com/repos/lemonade-sdk/llama.cpp/releases"),
            ["api.github.com/repos/lemonade-sdk/llama.cpp"]
        );
        assert_eq!(keys_in("https://pypi.org"), ["pypi.org"]);
    }

    #[test]
    fn local_runtime_and_reserved_hosts_are_not_sources() {
        for url in [
            "http://127.0.0.1:8188/x",
            "http://localhost/x",
            "http://{host}:{port}/metrics",
            "https://a.test/x",
            "http://sdk-mirror.invalid/artifact.bin",
        ] {
            assert!(keys_in(url).is_empty(), "{url}");
        }
    }

    #[test]
    fn a_placeholder_naming_a_constant_resolves_to_its_value() {
        let consts = BTreeMap::from([("AUTH_HOST".to_owned(), "auth.docker.io".to_owned())]);
        assert_eq!(
            keys_in(&expand("https://{AUTH_HOST}/token?scope=x", &consts)),
            ["auth.docker.io"]
        );
        let repo = BTreeMap::from([("REPO".to_owned(), "lemonade-sdk/lemonade".to_owned())]);
        assert_eq!(
            keys_in(&expand(
                "https://github.com/{REPO}/releases/download/v1/a.zip",
                &repo
            )),
            ["github.com/lemonade-sdk/lemonade"]
        );
    }

    #[test]
    fn test_gated_items_and_doc_comments_are_not_read() {
        let file: syn::File = syn::parse_str(
            r#"
            /// See https://docs-only.example.org/x for the format.
            const LIVE: &str = "https://live.example-cdn.net/a";
            #[cfg(test)]
            mod tests { const T: &str = "https://test-only.example-cdn.net/a"; }
            struct S;
            impl S {
                fn live(&self) -> &str { "https://impl.example-cdn.net/a" }
                #[test]
                fn t() { let _ = "https://impl-test.example-cdn.net/a"; }
            }
            "#,
        )
        .expect("fixture parses");
        let mut literals = Vec::new();
        production_literals(&file.items, &mut literals);
        let keys: Vec<String> = literals.iter().flat_map(|l| keys_in(l)).collect();
        assert_eq!(keys, ["live.example-cdn.net", "impl.example-cdn.net"]);
    }
}
