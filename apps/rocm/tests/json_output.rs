// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What each `--json` command writes, read from the real binary: the bytes on
//! stdout, nothing on stderr where the command has nothing to say there, and the
//! exit code. Every one of them prints through `cli_report`, and these tests pin
//! the layout a caller parses, so moving a command between printers cannot
//! change it unnoticed.
//!
//! Where the document does not depend on the host, the bytes are exact: the fix
//! catalog, an empty service list, an update check with no runtimes. `examine`
//! and `diagnose --report` describe the machine they run on, so they are held
//! to the layout (pretty, one newline, stdout only). The exact bytes of
//! `diagnose --report`, and of its text form, are pinned in `diagnose_cmd.rs`
//! against fixed hosts; `examine`'s exact bytes are not pinned anywhere, only
//! this layout and the field list `examination_top_level_keys_match_examine_py_contract`
//! holds in `rocm-core`.
//! `rocm runtimes list --json` and `rocm storage report --json`, which already
//! printed through the shared printer, have their own tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration-test crate: a failure must fail the test"
)]

use std::process::{Command, Output, Stdio};

use tempfile::TempDir;

/// Runs `rocm <args>` against folders of its own, never the user's.
fn rocm(args: &[&str]) -> Output {
    let root = TempDir::new().expect("create a scratch folder");
    Command::new(env!("CARGO_BIN_EXE_rocm"))
        .args(args)
        .env("ROCM_CLI_CONFIG_DIR", root.path().join("config"))
        .env("ROCM_CLI_DATA_DIR", root.path().join("data"))
        .env("ROCM_CLI_CACHE_DIR", root.path().join("cache"))
        // `diagnose` names an activated environment on stderr; a runner that has
        // one active would otherwise fail the tests that expect stderr to be empty.
        .env_remove("VIRTUAL_ENV")
        .stdin(Stdio::null())
        .output()
        .expect("run rocm")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is UTF-8")
}

/// One object, indented two spaces a level, ending in exactly one newline.
fn assert_pretty_object(document: &str) {
    assert!(
        document.starts_with("{\n  \"")
            && document.ends_with("\n}\n")
            && !document.ends_with("\n\n"),
        "not a pretty-printed object ending in one newline:\n{document}"
    );
    serde_json::from_str::<serde_json::Value>(document)
        .unwrap_or_else(|error| panic!("not JSON ({error}):\n{document}"));
}

/// `rocm fix --json` is the catalog the repository publishes as
/// `doctor-catalog.json` (`cargo xtask catalog` writes it from the same
/// manifest), byte for byte: pretty, one trailing newline, on stdout alone.
#[test]
fn fix_json_prints_the_published_catalog_byte_for_byte() {
    let output = rocm(&["fix", "--json"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    // The checked-in file may have been given CRLF endings by a Windows checkout.
    let published = include_str!("../../../doctor-catalog.json").replace("\r\n", "\n");
    assert_eq!(stdout(&output), published);
}

/// An empty registry lists as the empty array on its own line, whether or not
/// `--all` widens the filter.
#[test]
fn services_list_json_prints_an_empty_array_on_one_line() {
    for args in [
        &["services", "list", "--json"][..],
        &["services", "list", "--all", "--json"],
    ] {
        let output = rocm(args);
        assert!(output.status.success(), "{args:?}: {}", stderr(&output));
        assert_eq!(stderr(&output), "", "{args:?}");
        assert_eq!(stdout(&output), "[]\n", "{args:?}");
    }
}

/// A listed record is an indented array of indented objects, one trailing
/// newline, and the record itself comes back whole: what `rocm remote` reads over
/// its control channel. An empty array reads the same pretty or compact, so this
/// is the case that tells the two apart.
#[test]
fn services_list_json_prints_the_records_as_a_pretty_array() {
    let root = TempDir::new().expect("create a scratch folder");
    let paths = rocm_core::AppPaths {
        config_dir: root.path().join("config"),
        data_dir: root.path().join("data"),
        cache_dir: root.path().join("cache"),
    };
    paths.ensure().expect("create the folders");
    rocm_core::ManagedServiceRecord::new(
        &paths,
        "svc-golden",
        "vllm",
        "qwen",
        "Qwen/Qwen3.5",
        "127.0.0.1",
        11442,
        "managed",
        std::process::id(),
        None,
        None,
        None,
    )
    .write()
    .expect("write the record");

    let output = Command::new(env!("CARGO_BIN_EXE_rocm"))
        .args(["services", "list", "--all", "--json"])
        .env("ROCM_CLI_CONFIG_DIR", &paths.config_dir)
        .env("ROCM_CLI_DATA_DIR", &paths.data_dir)
        .env("ROCM_CLI_CACHE_DIR", &paths.cache_dir)
        .stdin(Stdio::null())
        .output()
        .expect("run rocm");
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    let document = stdout(&output);
    assert!(
        document.starts_with("[\n  {\n    \"")
            && document.contains("\n    \"service_id\": \"svc-golden\",\n")
            && document.ends_with("\n  }\n]\n")
            && !document.ends_with("\n\n"),
        "not an indented array of indented records ending in one newline:\n{document}"
    );
    let listed: Vec<rocm_core::ManagedServiceRecord> =
        serde_json::from_str(&document).expect("the records read back whole");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].service_id, "svc-golden");
}

/// `rocm update --json` prints pretty JSON like every other `--json` command
/// (it printed one compact line before). With no runtimes installed the check
/// has nothing to ask the network.
#[test]
fn update_json_prints_one_pretty_document() {
    let output = rocm(&["update", "--json"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    assert_eq!(stdout(&output), "{\n  \"runtimes\": []\n}\n");
}

/// The examination document: pretty, with the examination's own fields first
/// and `summary` after them, on stdout alone. Which fields it holds is pinned by
/// `examination_top_level_keys_match_examine_py_contract` in `rocm-core`.
#[test]
fn examine_json_prints_one_pretty_document_on_stdout() {
    let output = rocm(&["examine", "--json"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    let document = stdout(&output);
    assert_pretty_object(&document);
    let first_summary_key = document
        .find("\n  \"summary\": {")
        .expect("`summary` is a top-level key");
    let first_examination_key = document.find("\n  \"os_family\": ").expect("`os_family`");
    assert!(
        first_examination_key < first_summary_key,
        "the examination's fields come before `summary`:\n{document}"
    );
}

/// `diagnose --report --json` prints either the prepared report or the refusal,
/// which one depending on the host; both are pretty and exit 0.
#[test]
fn diagnose_report_json_prints_one_pretty_document_on_stdout() {
    let output = rocm(&["diagnose", "--report", "--json"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    assert_pretty_object(&stdout(&output));
}
