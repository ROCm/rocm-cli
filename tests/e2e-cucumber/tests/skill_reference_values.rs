// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Drift guard for the value lists `skills/rocm-doctor/reference.md` gives for
//! `rocm diagnose --model`: the verdicts, the estimate outcomes, the reasons an
//! estimate cannot be made, and the KV cache types.
//!
//! An agent reads these names from the JSON and branches on them, so a name the
//! CLI renamed or added and the reference does not list leaves it matching on a
//! word nothing prints. `skill_reference.rs` holds the catalog and the `fix`
//! fields to the CLI; the values below were only prose.
//!
//! Each list is compared with the CLI's own, in both directions, by name as
//! serde writes it: the reference must not name one the CLI lacks, and must not
//! leave one out. The CLI's lists are the hidden `ALL` constants of the enums
//! (`ModelVerdict`, `EstimateOutcome`, `CannotEstimateReason`, `KvCacheType`);
//! `rocm-core`'s unit tests hold each `ALL` to the spelling serde writes. A
//! variant left out of an `ALL` is left out of this comparison, which is the
//! limit the comment on each says.
//!
//! Fixture sentences in `reference.md`. These tests read them, so reword them
//! only together with the test that reads them. Each test panics naming the
//! phrase it cannot find; whitespace and line wrapping do not matter:
//!
//! - "`verdict` is one of", whose backticked names run to " — ", read by
//!   `the_verdicts_listed_are_the_ones_the_cli_serializes`;
//! - "(`outcome` is", whose backticked names run to ", and with", read by
//!   `the_outcomes_listed_are_the_ones_the_cli_serializes`;
//! - "say why;" and "what was asked for (", between which every backticked name
//!   is a reason, read by `the_cannot_estimate_reasons_listed_are_the_ones_the_cli_serializes`;
//! - "--kv-cache-type", whose `|`-separated values run to the closing "]", read
//!   by `the_kv_cache_types_listed_are_the_ones_the_cli_accepts`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration-test crate: its helpers sit outside `#[test]` fns, and a failure must fail the test"
)]

use e2e_cucumber::flatten_whitespace;
use rocm_core::gguf_fit::{CannotEstimateReason, EstimateOutcome, KvCacheType};
use rocm_core::model_readiness::ModelVerdict;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;

fn reference_md() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("skills")
        .join("rocm-doctor")
        .join("reference.md");
    flatten_whitespace(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display())),
    )
}

/// The text between `start` and the first `end` after it. Panics naming the
/// marker that is missing, so a reworded sentence fails here and a parser that
/// found nothing cannot turn its check into a no-op.
fn between<'a>(flat: &'a str, start: &str, end: &str) -> &'a str {
    let at = flat.find(start).unwrap_or_else(|| {
        panic!(
            "marker missing: {start:?} is no longer in reference.md. It is a fixture phrase \
             this test reads; reword it back, or update the test and the list in this file's \
             module doc"
        )
    });
    let rest = &flat[at + start.len()..];
    let stop = rest.find(end).unwrap_or_else(|| {
        panic!("marker missing: {end:?} no longer follows {start:?} in reference.md")
    });
    &rest[..stop]
}

/// Every backticked span in `text`.
fn backticked(text: &str) -> Vec<String> {
    text.split('`')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

/// The names serde writes for `values`.
fn serialized<T: Serialize + Copy>(values: &[T]) -> BTreeSet<String> {
    values
        .iter()
        .map(|v| {
            serde_json::to_value(v)
                .expect("a value serializes")
                .as_str()
                .expect("a unit variant serializes to a string")
                .to_string()
        })
        .collect()
}

fn assert_same(what: &str, listed: &BTreeSet<String>, cli: &BTreeSet<String>) {
    assert!(
        !listed.is_empty(),
        "reference.md lists no {what}; the parser found nothing"
    );
    let not_in_cli: Vec<_> = listed.difference(cli).collect();
    let not_listed: Vec<_> = cli.difference(listed).collect();
    assert!(
        not_in_cli.is_empty() && not_listed.is_empty(),
        "reference.md's {what} differ from the CLI's.\n  listed but not printed by the CLI: \
         {not_in_cli:?}\n  printed by the CLI but not listed: {not_listed:?}"
    );
}

#[test]
fn the_verdicts_listed_are_the_ones_the_cli_serializes() {
    let flat = reference_md();
    let listed: BTreeSet<String> = backticked(between(&flat, "`verdict` is one of", " — "))
        .into_iter()
        .collect();
    assert_same("model verdicts", &listed, &serialized(&ModelVerdict::ALL));
}

#[test]
fn the_outcomes_listed_are_the_ones_the_cli_serializes() {
    let flat = reference_md();
    let listed: BTreeSet<String> = backticked(between(&flat, "(`outcome` is", ", and with"))
        .into_iter()
        .collect();
    assert_same(
        "estimate outcomes",
        &listed,
        &serialized(&EstimateOutcome::ALL),
    );
}

#[test]
fn the_cannot_estimate_reasons_listed_are_the_ones_the_cli_serializes() {
    let flat = reference_md();
    let listed: BTreeSet<String> = backticked(between(&flat, "say why;", "what was asked for ("))
        .into_iter()
        .collect();
    assert_same(
        "reasons an estimate cannot be made",
        &listed,
        &serialized(&CannotEstimateReason::ALL),
    );
}

#[test]
fn the_kv_cache_types_listed_are_the_ones_the_cli_accepts() {
    let flat = reference_md();
    let listed: BTreeSet<String> = between(&flat, "--kv-cache-type ", "]")
        .split('|')
        .map(|t| t.trim().to_string())
        .collect();
    let cli: BTreeSet<String> = KvCacheType::ALL
        .iter()
        .map(|t| t.name().to_string())
        .collect();
    assert_same("KV cache types", &listed, &cli);
}
