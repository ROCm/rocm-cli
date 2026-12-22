// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Property-based tests for the retention policy in [`super`].
//!
//! This file is the `properties` test module of `storage.rs`, attached there with
//! `#[path]`; it is not a module of its own.
//!
//! The policy decides which multi-gigabyte install folders get deleted, so the
//! interesting failures are the ones a hand-written example misses: pointers
//! spelled in a different case, two installs whose keys differ only in case,
//! a whole family sharing one runtime id, tied install times, a pointer naming
//! something that is not installed, and `--keep 0`.
//!
//! The generators therefore draw from deliberately tiny alphabets. A uniform
//! generator over fresh random strings rarely collides, so it would sample none
//! of that and pass against a defect that is plainly there.
//! `generator_reach_report` measures how often those cases come up and fails
//! if the generator stops reaching them.
//!
//! The expected groups and holds are worked out here rather than by calling the
//! policy's own helpers, so a defect in one of those helpers cannot hide
//! itself. They follow the `--keep` help and the `HoldReason` descriptions, plus
//! the rules the policy implements in its own code: pointers and group fields
//! match case-insensitively, and the default holds an install only when it
//! names exactly one. A shared design mistake in those rules would not be
//! caught here; the hand-written examples in `storage::tests` pin them.
//!
//! `therock::version_proptests` checks further properties of the same policy:
//! that it ignores the order the registry lists installs in, and that
//! "recent" means most recently installed rather than highest version.

use proptest::prelude::*;

use proptest::strategy::ValueTree;
use proptest::test_runner::{TestCaseError, TestRunner};

use super::{HoldReason, RetentionInputs, select_runtimes_to_remove};
use crate::runtime_registry::sort_manifests_newest_install_first;
use crate::test_support::proptest_cases;
use crate::therock::{InstalledRuntimeManifest, WheelRuntimeComposition};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Ten keys over eight letters. Two letters come in both cases, so case
/// twins occur within a handful of generated sets; the eight letters mean a
/// set usually has more installs than its few pointers name, so recency has
/// something left to decide about. (Exact duplicates are drawn too, but
/// `manifests()` drops them: the registry holds one file per key.)
const KEYS: &[&str] = &["a", "A", "b", "B", "c", "d", "e", "f", "g", "h"];
/// Repeated entries weight the draw. Most installs land in one channel, format
/// and family, so a retention group usually has several candidates and
/// recency actually has something to decide; the other spellings and values
/// keep case-folding and separate groups in play.
const CHANNELS: &[&str] = &["release", "release", "release", "Release", "nightly"];
const FORMATS: &[&str] = &["wheel", "wheel", "wheel", "Wheel", "tarball"];
const FAMILIES: &[&str] = &["gfx110X-all", "gfx110X-all", "gfx110x-all", "gfx120X-all"];

fn pick(options: &'static [&'static str]) -> impl Strategy<Value = String> {
    proptest::sample::select(options).prop_map(str::to_owned)
}

/// A key that may name an installed runtime, may differ only in case, and may
/// name nothing at all (`"z"` is never installed).
fn pointer_key() -> impl Strategy<Value = String> {
    prop_oneof![
        5 => pick(KEYS),
        3 => pick(KEYS).prop_map(|key| key.to_ascii_uppercase()),
        3 => pick(KEYS).prop_map(|key| key.to_ascii_lowercase()),
        1 => Just("z".to_owned()),
    ]
}

/// How a runtime records its toolchain choice.
///
/// Both spellings are real: `rocm install sdk` writes the package specs it
/// handed `uv`, while older records only carry the `devel` flag. When a record
/// has both, the specs say what was actually installed, so a record whose flag
/// disagrees with them is generated too: it tells apart a policy that reads the
/// specs from one that only reads the flag. Extras are always generated in
/// lower case and every `rocm` requirement is spelled `rocm[...]`, so how the
/// policy treats `Devel` or a requirement on another `rocm-*` package is not
/// covered here.
#[derive(Debug, Clone, Copy)]
enum Toolchain {
    /// A `rocm[<extras>]` requirement plus the flag, which may disagree.
    Specs {
        extras: &'static str,
        flag: bool,
    },
    /// A `torch[cuda]` requirement first, then optionally a `rocm[<extras>]`
    /// one: only a requirement on `rocm` itself says anything about the
    /// toolchain, and without one only the flag does.
    OtherSpecFirst {
        rocm_extras: Option<&'static str>,
        flag: bool,
    },
    FlagOnly(bool),
}

const DEVEL_EXTRAS: &str = "libraries,devel,device-gfx1100";
const PLAIN_EXTRAS: &str = "libraries,device-gfx1100";
/// Still the toolchain: extras are trimmed before they are compared.
const SPACED_DEVEL_EXTRAS: &str = "libraries, devel ,device-gfx1100";
/// Not the toolchain: an extra that merely starts with `devel`.
const NEAR_MISS_EXTRAS: &str = "libraries,develop,device-gfx1100";

/// Weighted towards `--devel` for the same reason the channel, format and
/// family alphabets repeat their first entry: so that groups fill up.
fn toolchain() -> impl Strategy<Value = Toolchain> {
    prop_oneof![
        3 => Just(Toolchain::Specs { extras: DEVEL_EXTRAS, flag: true }),
        1 => Just(Toolchain::Specs { extras: PLAIN_EXTRAS, flag: false }),
        1 => Just(Toolchain::Specs { extras: DEVEL_EXTRAS, flag: false }),
        1 => Just(Toolchain::Specs { extras: PLAIN_EXTRAS, flag: true }),
        1 => Just(Toolchain::Specs { extras: SPACED_DEVEL_EXTRAS, flag: false }),
        1 => Just(Toolchain::Specs { extras: NEAR_MISS_EXTRAS, flag: true }),
        1 => Just(Toolchain::OtherSpecFirst { rocm_extras: None, flag: true }),
        1 => Just(Toolchain::OtherSpecFirst { rocm_extras: Some(PLAIN_EXTRAS), flag: true }),
        2 => Just(Toolchain::FlagOnly(true)),
        1 => Just(Toolchain::FlagOnly(false)),
    ]
}

#[derive(Debug, Clone)]
struct GeneratedManifest {
    runtime_key: String,
    channel: String,
    format: String,
    family: String,
    installed_at_unix_ms: u128,
    read_only: bool,
    imported: bool,
    toolchain: Toolchain,
}

fn generated_manifest() -> impl Strategy<Value = GeneratedManifest> {
    (
        pick(KEYS),
        pick(CHANNELS),
        pick(FORMATS),
        pick(FAMILIES),
        0_u128..4,
        // Adopted and imported installs are the minority on a real machine.
        prop_oneof![9 => Just(false), 1 => Just(true)],
        prop_oneof![9 => Just(false), 1 => Just(true)],
        toolchain(),
    )
        .prop_map(
            |(
                runtime_key,
                channel,
                format,
                family,
                installed_at_unix_ms,
                read_only,
                imported,
                toolchain,
            )| GeneratedManifest {
                runtime_key,
                channel,
                format,
                family,
                installed_at_unix_ms,
                read_only,
                imported,
                toolchain,
            },
        )
}

impl GeneratedManifest {
    fn build(&self) -> InstalledRuntimeManifest {
        let version = format!("7.{}.0", self.installed_at_unix_ms);
        let (devel, wheel_composition) = match self.toolchain {
            // `rocm install sdk --devel` puts the `devel` extra in the specs;
            // plain `rocm install sdk` leaves it out: same family, no compiler.
            Toolchain::Specs { extras, flag } => (
                flag,
                Some(WheelRuntimeComposition {
                    source_layout_generation: "canonical".to_owned(),
                    package_specs: vec![format!("rocm[{extras}]=={version}")],
                    rocm_sdk_target: Some("gfx1100".to_owned()),
                }),
            ),
            Toolchain::OtherSpecFirst { rocm_extras, flag } => {
                let mut package_specs = vec!["torch[cuda]==2.9.0".to_owned()];
                package_specs
                    .extend(rocm_extras.map(|extras| format!("rocm[{extras}]=={version}")));
                (
                    flag,
                    Some(WheelRuntimeComposition {
                        source_layout_generation: "canonical".to_owned(),
                        package_specs,
                        rocm_sdk_target: Some("gfx1100".to_owned()),
                    }),
                )
            }
            Toolchain::FlagOnly(devel) => (devel, None),
        };
        InstalledRuntimeManifest {
            runtime_key: self.runtime_key.clone(),
            // The shape `rocm install sdk` writes: channel and family, never a
            // version, so a whole family shares one id.
            runtime_id: format!("therock-{}:{}", self.channel, self.family),
            channel: self.channel.clone(),
            format: self.format.clone(),
            family: self.family.clone(),
            family_source: "test".to_owned(),
            version,
            install_root: PathBuf::from("rocm-storage-proptest").join(&self.runtime_key),
            selected_artifact_url: "https://example.invalid/therock".to_owned(),
            source_layout_generation: None,
            index_url: None,
            tarball_file_name: None,
            python_launcher: None,
            python_executable: None,
            pip_cache_dir: None,
            rocm_sdk: None,
            sdk_torch: None,
            wheel_composition,
            read_only: self.read_only,
            imported_from: self
                .imported
                .then(|| PathBuf::from("elsewhere").join("manifest.json")),
            devel,
            installed_at_unix_ms: self.installed_at_unix_ms,
        }
    }
}

/// The registry stores one file per runtime (`<runtime_key>.json`), so two
/// records never carry the byte-identical key. Keys that differ only in case
/// *are* two files on a case-sensitive filesystem, and `rocm runtimes adopt
/// --runtime-key` passes a user-typed key straight through without
/// slugifying it, so those are kept in the sample.
fn manifests() -> impl Strategy<Value = Vec<InstalledRuntimeManifest>> {
    proptest::collection::vec(generated_manifest(), 0..12).prop_map(|generated| {
        let mut seen: Vec<String> = Vec::new();
        generated
            .iter()
            .filter(|candidate| {
                let fresh = !seen.contains(&candidate.runtime_key);
                if fresh {
                    seen.push(candidate.runtime_key.clone());
                }
                fresh
            })
            .map(GeneratedManifest::build)
            .collect()
    })
}

fn retention_inputs() -> impl Strategy<Value = RetentionInputs> {
    (
        proptest::option::of(pointer_key()),
        proptest::option::of(pointer_key()),
        proptest::option::of(
            (pick(CHANNELS), pick(FAMILIES))
                .prop_map(|(channel, family)| format!("therock-{channel}:{family}")),
        ),
        // The marker is a second source of truth and may disagree with config.
        proptest::collection::vec(pointer_key(), 0..3),
    )
        .prop_map(
            |(
                active_runtime_key,
                previous_runtime_key,
                default_runtime_id,
                marker_runtime_keys,
            )| {
                RetentionInputs {
                    active_runtime_key,
                    previous_runtime_key,
                    default_runtime_id,
                    marker_runtime_keys,
                }
            },
        )
}

/// Keys that `eq_ignore_ascii_case`-match `pointer`, as the rest of the runtime
/// code compares them.
fn installed_matching(
    manifests: &[InstalledRuntimeManifest],
    pointer: Option<&str>,
) -> Vec<String> {
    let Some(pointer) = pointer else {
        return Vec::new();
    };
    manifests
        .iter()
        .filter(|manifest| manifest.runtime_key.eq_ignore_ascii_case(pointer))
        .map(|manifest| manifest.runtime_key.clone())
        .collect()
}

/// The install the configured default names: the default id carries no
/// version, so it only names an install when exactly one install has that id
/// (the rule `resolved_default_runtime_key` documents, re-derived here).
fn expected_default_key(
    manifests: &[InstalledRuntimeManifest],
    inputs: &RetentionInputs,
) -> Option<String> {
    let id = inputs.default_runtime_id.as_deref()?;
    let matching: Vec<&InstalledRuntimeManifest> = manifests
        .iter()
        .filter(|manifest| manifest.runtime_id.eq_ignore_ascii_case(id))
        .collect();
    match matching.as_slice() {
        [only] => Some(only.runtime_key.clone()),
        _ => None,
    }
}

/// Whether anything other than recency keeps `manifest`: it is in use, the
/// rollback target, the default, named by the marker, or not ROCm CLI's.
fn held_regardless_of_recency(
    manifest: &InstalledRuntimeManifest,
    manifests: &[InstalledRuntimeManifest],
    inputs: &RetentionInputs,
) -> bool {
    let key = &manifest.runtime_key;
    installed_matching(manifests, inputs.active_runtime_key.as_deref()).contains(key)
        || installed_matching(manifests, inputs.previous_runtime_key.as_deref()).contains(key)
        || installed_matching(
            manifests,
            expected_default_key(manifests, inputs).as_deref(),
        )
        .contains(key)
        || inputs
            .marker_runtime_keys
            .iter()
            .any(|marker| marker.eq_ignore_ascii_case(key))
        || manifest.read_only
        || manifest.imported_from.is_some()
}

/// Whether the install carries the compiler toolchain: the `devel` extra in
/// the recorded `rocm[...]` package spec when there is one, otherwise the
/// `devel` flag (older records only have the flag).
fn installed_the_toolchain(manifest: &InstalledRuntimeManifest) -> bool {
    let recorded_extras = manifest.wheel_composition.as_ref().and_then(|composition| {
        composition.package_specs.iter().find_map(|spec| {
            let rest = spec.strip_prefix("rocm[")?;
            Some(rest.split_once(']')?.0.to_owned())
        })
    });
    match recorded_extras {
        Some(extras) => extras.split(',').any(|extra| extra.trim() == "devel"),
        None => manifest.devel,
    }
}

/// The bucket `--keep` counts in. The `--keep` help: "How many recent installs
/// to keep for each channel, format, GPU family, and toolchain choice."
/// Channel, format and family are compared case-insensitively, as the policy
/// compares them.
type Group = (String, String, String, bool);

fn expected_group(manifest: &InstalledRuntimeManifest) -> Group {
    (
        manifest.channel.to_ascii_lowercase(),
        manifest.format.to_ascii_lowercase(),
        manifest.family.to_ascii_lowercase(),
        installed_the_toolchain(manifest),
    )
}

/// Installs that only recency decides about, bucketed by [`expected_group`].
fn recency_groups<'a>(
    manifests: &'a [InstalledRuntimeManifest],
    inputs: &RetentionInputs,
) -> BTreeMap<Group, Vec<&'a InstalledRuntimeManifest>> {
    let mut groups: BTreeMap<Group, Vec<&InstalledRuntimeManifest>> = BTreeMap::new();
    for manifest in manifests {
        if !held_regardless_of_recency(manifest, manifests, inputs) {
            groups
                .entry(expected_group(manifest))
                .or_default()
                .push(manifest);
        }
    }
    groups
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(proptest_cases(2048)))]

    /// The documented hard safety invariant, from the `--keep` help: "The one
    /// in use and the rollback target are always kept on top of this count,
    /// whatever it is set to."
    #[test]
    fn the_install_in_use_is_never_selected_for_removal(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (removable, _) = select_runtimes_to_remove(&manifests, &inputs, keep);
        for key in installed_matching(&manifests, inputs.active_runtime_key.as_deref()) {
            prop_assert!(
                !removable.contains(&key),
                "active runtime {key:?} selected for removal (active_runtime_key={:?}, \
                 keep={keep}, removable={removable:?})",
                inputs.active_runtime_key,
            );
        }
    }

    #[test]
    fn the_rollback_target_is_never_selected_for_removal(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (removable, _) = select_runtimes_to_remove(&manifests, &inputs, keep);
        for key in installed_matching(&manifests, inputs.previous_runtime_key.as_deref()) {
            prop_assert!(
                !removable.contains(&key),
                "rollback target {key:?} selected for removal (previous_runtime_key={:?}, \
                 keep={keep}, removable={removable:?})",
                inputs.previous_runtime_key,
            );
        }
    }

    /// The configured default holds the install it names, when it names
    /// exactly one: a default id that names several holds none of them, so
    /// that `--keep` is not made inert for a whole family.
    #[test]
    fn the_install_the_default_names_is_never_selected_for_removal(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (removable, _) = select_runtimes_to_remove(&manifests, &inputs, keep);
        let default_key = expected_default_key(&manifests, &inputs);
        for key in installed_matching(&manifests, default_key.as_deref()) {
            prop_assert!(
                !removable.contains(&key),
                "default runtime {key:?} selected for removal (default_runtime_id={:?}, \
                 keep={keep}, removable={removable:?})",
                inputs.default_runtime_id,
            );
        }
    }

    /// The marker is the second source of truth and may disagree with config.
    #[test]
    fn an_install_named_by_the_marker_is_never_selected_for_removal(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (removable, _) = select_runtimes_to_remove(&manifests, &inputs, keep);
        for marker_key in &inputs.marker_runtime_keys {
            for key in installed_matching(&manifests, Some(marker_key)) {
                prop_assert!(
                    !removable.contains(&key),
                    "marked runtime {key:?} selected for removal \
                     (marker={marker_key:?}, keep={keep}, removable={removable:?})",
                );
            }
        }
    }

    /// Adopted and imported folders are not ROCm CLI's to delete.
    #[test]
    fn an_install_rocm_cli_does_not_own_is_never_selected_for_removal(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (removable, _) = select_runtimes_to_remove(&manifests, &inputs, keep);
        for manifest in &manifests {
            if manifest.read_only || manifest.imported_from.is_some() {
                prop_assert!(
                    !removable.contains(&manifest.runtime_key),
                    "unowned runtime {:?} selected for removal",
                    manifest.runtime_key,
                );
            }
        }
    }

    /// Every install is accounted for exactly once, so nothing is silently
    /// dropped from the review the user confirms against, and no install is
    /// listed as both kept and removed.
    #[test]
    fn every_install_is_either_kept_or_removed_exactly_once(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (removable, held) = select_runtimes_to_remove(&manifests, &inputs, keep);
        let mut accounted: Vec<String> = removable;
        accounted.extend(held.into_iter().map(|(key, _)| key));
        accounted.sort();
        let mut expected: Vec<String> = manifests
            .iter()
            .map(|manifest| manifest.runtime_key.clone())
            .collect();
        expected.sort();
        prop_assert_eq!(accounted, expected);
    }

    /// Raising `--keep` must never delete more. A user who is unsure and picks
    /// a bigger number must not be punished for it.
    #[test]
    fn removal_is_monotone_in_keep(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (fewer, _) = select_runtimes_to_remove(&manifests, &inputs, keep);
        let (more, _) = select_runtimes_to_remove(&manifests, &inputs, keep + 1);
        for key in &more {
            prop_assert!(
                fewer.contains(key),
                "--keep {} removes {key:?} but --keep {keep} does not",
                keep + 1,
            );
        }
    }

    /// Within each group, the `--keep` most recent installs that nothing else
    /// holds are kept and every older one is removed: `--keep` is the exact
    /// count, so a policy that keeps too much fails here as surely as one that
    /// deletes too much.
    #[test]
    fn each_group_keeps_its_most_recent_installs_and_removes_the_rest(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (removable, _) = select_runtimes_to_remove(&manifests, &inputs, keep);
        for (group, members) in recency_groups(&manifests, &inputs) {
            let (removed, kept): (Vec<&InstalledRuntimeManifest>, Vec<_>) = members
                .iter()
                .copied()
                .partition(|manifest| removable.contains(&manifest.runtime_key));
            prop_assert_eq!(
                removed.len(),
                members.len().saturating_sub(keep),
                "group {:?} removed {} of {} with --keep {}",
                group,
                removed.len(),
                members.len(),
                keep,
            );
            for gone in &removed {
                for stays in &kept {
                    // Newest first; between two installed at the same moment
                    // the policy documents that the key decides, so the
                    // later key in sort order is the one that goes.
                    prop_assert!(
                        (gone.installed_at_unix_ms, &stays.runtime_key)
                            < (stays.installed_at_unix_ms, &gone.runtime_key),
                        "removed {:?} (installed at {}) but kept {:?} ({})",
                        gone.runtime_key,
                        gone.installed_at_unix_ms,
                        stays.runtime_key,
                        stays.installed_at_unix_ms,
                    );
                }
            }
        }
    }

    /// The policy hands the deleter a *string*, not the manifest it decided
    /// about: `build_prune_plan` resolves that string with `==`, and the
    /// removal it delegates to resolves it again through
    /// `select_runtime_manifest`. If those two land on different records, the
    /// removal acts on an install the policy never cleared, so each selected
    /// key must resolve to itself.
    ///
    /// The real resolver is called here rather than a copy of its matching
    /// rule, so this keeps holding whatever that rule becomes. Today's
    /// resolver tries an exact key match first, so every selected key resolves
    /// through that match and its case-insensitive fallback is never reached
    /// here. That precedence is what #497 fixed, and it is what this guards:
    /// the generators produce installs whose keys differ only in letter case
    /// (`generator_reach_report` counts them), and a resolver that tried the
    /// case-insensitive match first sends one of those keys to its twin and
    /// fails this property. The same input is also pinned as a literal in
    /// `a_case_twin_pair_resolves_to_the_install_the_policy_cleared`, which
    /// does not depend on the generators reaching it.
    #[test]
    fn the_deleter_resolves_each_selected_key_to_the_install_the_policy_cleared(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        deleter_resolves_each_selected_key_to_itself(manifests, &inputs, keep)?;
    }

    /// Each kept install is reported with the right reason: the first one
    /// that applies, in the order `HoldReason` declares them (the policy keeps
    /// them "most-specific first so the reported reason is the most useful
    /// one"). Pointers match case-insensitively, so a case twin of the install
    /// in use is held as Active too; the default only counts when it names
    /// exactly one install. A wrong reason sends a user who is about to free
    /// disk space looking at the wrong install.
    ///
    /// The expected reason follows the same order and the same matching rules
    /// the policy uses, because that order and those rules are what is being
    /// specified: there is no second, independent source for them. What this
    /// catches is the policy's own checks drifting from them, such as two
    /// holds checked in a different order or a pointer compared by exact
    /// case. Whether the rules themselves are right is pinned by hand-written
    /// examples, such as `storage::tests::all_force_keeps_compare_case_insensitively`.
    #[test]
    fn every_hold_reason_is_the_first_that_applies(
        manifests in manifests(),
        inputs in retention_inputs(),
        keep in 0_usize..4,
    ) {
        let (_, held) = select_runtimes_to_remove(&manifests, &inputs, keep);
        let groups = recency_groups(&manifests, &inputs);
        let default_key = expected_default_key(&manifests, &inputs);
        for (key, reason) in &held {
            let manifest = manifests
                .iter()
                .find(|manifest| &manifest.runtime_key == key)
                .expect("a held key always names an installed runtime");
            let expected = if installed_matching(&manifests, inputs.active_runtime_key.as_deref())
                .contains(key)
            {
                Some(HoldReason::Active)
            } else if installed_matching(&manifests, inputs.previous_runtime_key.as_deref())
                .contains(key)
            {
                Some(HoldReason::Previous)
            } else if installed_matching(&manifests, default_key.as_deref()).contains(key) {
                Some(HoldReason::Default)
            } else if inputs
                .marker_runtime_keys
                .iter()
                .any(|marker| marker.eq_ignore_ascii_case(key))
            {
                Some(HoldReason::Marker)
            } else if manifest.read_only || manifest.imported_from.is_some() {
                Some(HoldReason::NotOwned)
            } else {
                // Nothing but recency holds it, so `recency_groups` must have
                // put it in a group. A missing group means the checks above
                // and `held_regardless_of_recency` have drifted apart; fail
                // naming the install rather than on a map index.
                let group = groups.get(&expected_group(manifest));
                prop_assert!(
                    group.is_some(),
                    "{:?} held as {:?}, but nothing other than recency holds it and \
                     it is in no recency group",
                    key,
                    reason,
                );
                let newer = group
                    .into_iter()
                    .flatten()
                    .filter(|other| other.installed_at_unix_ms > manifest.installed_at_unix_ms)
                    .count();
                (newer < keep).then_some(HoldReason::WithinKeepLimit)
            };
            prop_assert_eq!(
                Some(reason),
                expected.as_ref(),
                "{:?} held as {:?}",
                key,
                reason,
            );
        }
    }
}

/// The check behind
/// `the_deleter_resolves_each_selected_key_to_the_install_the_policy_cleared`,
/// shared with the pinned case-twin example below it.
fn deleter_resolves_each_selected_key_to_itself(
    manifests: Vec<InstalledRuntimeManifest>,
    inputs: &RetentionInputs,
    keep: usize,
) -> Result<(), TestCaseError> {
    let (removable, _) = select_runtimes_to_remove(&manifests, inputs, keep);
    // `load_runtime_manifests` hands every caller this order: newest
    // install first, ties broken by key.
    let mut newest_first = manifests;
    sort_manifests_newest_install_first(&mut newest_first);

    for key in &removable {
        let resolved =
            crate::runtimes_cmd::select_runtime_manifest(&newest_first, key).map_err(|error| {
                TestCaseError::fail(format!("selected key {key:?} does not resolve: {error}"))
            })?;
        prop_assert_eq!(
            &resolved.runtime_key,
            key,
            "the plan says remove {:?}, but the deleter resolves that key to {:?}",
            key,
            resolved.runtime_key,
        );
    }
    Ok(())
}

/// The input that #497's selector fix is about, pinned here as a literal
/// rather than kept as a proptest seed: a seed stores an RNG state, so a change
/// to the generators makes it replay a different case. Two installs whose keys differ
/// only in case, same runtime id, installed at the same moment, nothing
/// pointing at either, `--keep 0`: the policy clears both, and the deleter has
/// to resolve each key to its own install rather than to its twin.
#[test]
fn a_case_twin_pair_resolves_to_the_install_the_policy_cleared() {
    let twin = |runtime_key: &str| {
        GeneratedManifest {
            runtime_key: runtime_key.to_owned(),
            channel: "release".to_owned(),
            format: "wheel".to_owned(),
            family: "gfx110X-all".to_owned(),
            installed_at_unix_ms: 0,
            read_only: false,
            imported: false,
            toolchain: Toolchain::Specs {
                extras: DEVEL_EXTRAS,
                flag: true,
            },
        }
        .build()
    };
    let manifests = vec![twin("A"), twin("a")];
    let inputs = RetentionInputs {
        active_runtime_key: None,
        previous_runtime_key: None,
        default_runtime_id: None,
        marker_runtime_keys: Vec::new(),
    };

    let (mut removable, _) = select_runtimes_to_remove(&manifests, &inputs, 0);
    removable.sort();
    assert_eq!(
        removable,
        ["A", "a"],
        "both twins must be selected, or the resolution below checks nothing"
    );
    if let Err(error) = deleter_resolves_each_selected_key_to_itself(manifests, &inputs, 0) {
        panic!("{error}");
    }
}

/// Printed with `cargo test -- --nocapture`. This measures the generators, not
/// the policy: it fails only if they stop reaching the cases the properties
/// above depend on. Several of those properties assert inside a loop over
/// pointers, groups or selected keys, and would pass vacuously on a generator
/// that never fills the loop, so every condition about how installs are grouped
/// or ordered is measured among the installs only recency decides about, inside
/// one retention group, not just anywhere in the set.
///
/// The RNG is the fixed deterministic one, so the counts are the same on every
/// run. The floors in [`REACH`] sit at about four fifths of them; any change to
/// the generators shifts every count, so re-measure them all after one.
#[test]
fn generator_reach_report() {
    const SAMPLES: u32 = 20_000;
    let mut runner = TestRunner::deterministic();
    let draw = (manifests(), retention_inputs());

    for (index, (row, label, _)) in REACH.iter().enumerate() {
        assert_eq!(
            *row as usize, index,
            "REACH row {label:?} is out of `Row` order"
        );
    }
    let mut hits = [0_u32; ROWS];
    for _ in 0..SAMPLES {
        let (manifests, inputs) = draw.new_tree(&mut runner).expect("generator").current();
        let mut saw = [false; ROWS];
        for (index, left) in manifests.iter().enumerate() {
            for right in manifests.iter().skip(index + 1) {
                saw[Row::CaseTwinKeys as usize] |=
                    left.runtime_key.eq_ignore_ascii_case(&right.runtime_key);
                saw[Row::SharedRuntimeId as usize] |= left.runtime_id == right.runtime_id;
            }
        }
        saw[Row::NotOwned as usize] = manifests
            .iter()
            .any(|manifest| manifest.read_only || manifest.imported_from.is_some());
        let pointers = inputs
            .active_runtime_key
            .iter()
            .chain(inputs.previous_runtime_key.iter())
            .chain(inputs.marker_runtime_keys.iter());
        for pointer in pointers {
            let matching = installed_matching(&manifests, Some(pointer));
            saw[Row::PointerInOtherCase as usize] |= matching.iter().any(|key| key != pointer);
            saw[Row::PointerNamesNothing as usize] |= matching.is_empty();
        }
        if let Some(id) = inputs.default_runtime_id.as_deref() {
            let named = manifests
                .iter()
                .filter(|manifest| manifest.runtime_id.eq_ignore_ascii_case(id))
                .count();
            saw[Row::DefaultNamesOne as usize] = named == 1;
            saw[Row::DefaultNamesSeveral as usize] = named > 1;
        }
        let groups = recency_groups(&manifests, &inputs);
        for members in groups.values() {
            for (index, left) in members.iter().enumerate() {
                for right in members.iter().skip(index + 1) {
                    saw[Row::GroupTiedTimes as usize] |=
                        left.installed_at_unix_ms == right.installed_at_unix_ms;
                    saw[Row::GroupCaseTwins as usize] |=
                        left.runtime_key.eq_ignore_ascii_case(&right.runtime_key);
                    saw[Row::GroupChannelTwoWays as usize] |= left.channel != right.channel;
                    saw[Row::GroupFormatTwoWays as usize] |= left.format != right.format;
                    saw[Row::GroupFamilyTwoWays as usize] |= left.family != right.family;
                }
            }
            // These four describe a single install, so a group of one counts:
            // read the wrong way, its toolchain can move it into a sibling group.
            let first_specs = |manifest: &&InstalledRuntimeManifest| {
                manifest
                    .wheel_composition
                    .as_ref()
                    .and_then(|composition| composition.package_specs.first().cloned())
                    .unwrap_or_default()
            };
            saw[Row::GroupDevelDisagrees as usize] |= members
                .iter()
                .any(|manifest| manifest.devel != installed_the_toolchain(manifest));
            saw[Row::GroupSpacedDevel as usize] |= members
                .iter()
                .any(|manifest| first_specs(manifest).contains(SPACED_DEVEL_EXTRAS));
            saw[Row::GroupNearMissDevel as usize] |= members
                .iter()
                .any(|manifest| first_specs(manifest).contains(NEAR_MISS_EXTRAS));
            saw[Row::GroupOtherSpecFirst as usize] |= members
                .iter()
                .any(|manifest| first_specs(manifest).starts_with("torch["));
            saw[Row::GroupOverKeep1 as usize] |= members.len() > 1;
            saw[Row::GroupOverKeep2 as usize] |= members.len() > 2;
            saw[Row::GroupOverKeep3 as usize] |= members.len() > 3;
        }
        // Two groups that differ only in the toolchain choice: what keeps a
        // plain install from evicting a `--devel` one.
        saw[Row::GroupsDifferOnlyInToolchain as usize] =
            groups.keys().any(|(channel, format, family, devel)| {
                *devel
                    && groups.contains_key(&(
                        channel.clone(),
                        format.clone(),
                        family.clone(),
                        false,
                    ))
            });
        for (count, seen) in hits.iter_mut().zip(saw) {
            *count += u32::from(seen);
        }
    }

    println!("\n=== storage retention generator reach ({SAMPLES} samples) ===");
    let mut starved = Vec::new();
    for ((_, label, floor), count) in REACH.iter().zip(hits) {
        println!("  {label:<52} {count:>6} (floor {floor})");
        if count < *floor {
            starved.push(*label);
        }
    }
    assert!(
        starved.is_empty(),
        "the generators stopped reaching: {starved:?}"
    );
}

/// One row of `generator_reach_report`: what it counts, and the floor below
/// which the count fails the test.
#[derive(Clone, Copy, Debug)]
enum Row {
    CaseTwinKeys,
    SharedRuntimeId,
    NotOwned,
    PointerInOtherCase,
    PointerNamesNothing,
    DefaultNamesOne,
    DefaultNamesSeveral,
    GroupTiedTimes,
    GroupCaseTwins,
    GroupChannelTwoWays,
    GroupFormatTwoWays,
    GroupFamilyTwoWays,
    GroupDevelDisagrees,
    GroupSpacedDevel,
    GroupNearMissDevel,
    GroupOtherSpecFirst,
    GroupsDifferOnlyInToolchain,
    GroupOverKeep1,
    GroupOverKeep2,
    GroupOverKeep3,
}

const ROWS: usize = 20;

/// The rows in `Row` order, each with its label and floor kept together so
/// they cannot drift apart; `generator_reach_report` checks that every row
/// sits at its own `Row` index. The floors sit at about four fifths of the
/// measured counts.
const REACH: [(Row, &str, u32); ROWS] = [
    (Row::CaseTwinKeys, "two keys differing only in case", 5_380),
    (
        Row::SharedRuntimeId,
        "two installs sharing a runtime id",
        9_450,
    ),
    (Row::NotOwned, "an adopted or imported install", 8_270),
    (
        Row::PointerInOtherCase,
        "a pointer spelled in another case",
        5_310,
    ),
    (
        Row::PointerNamesNothing,
        "a pointer naming nothing installed",
        10_760,
    ),
    (
        Row::DefaultNamesOne,
        "a default naming exactly one install",
        1_800,
    ),
    (
        Row::DefaultNamesSeveral,
        "a default naming several installs",
        3_650,
    ),
    (Row::GroupTiedTimes, "in a group: tied install times", 1_740),
    (Row::GroupCaseTwins, "in a group: case-twin keys", 430),
    (
        Row::GroupChannelTwoWays,
        "in a group: channel spelled two ways",
        2_030,
    ),
    (
        Row::GroupFormatTwoWays,
        "in a group: format spelled two ways",
        2_040,
    ),
    (
        Row::GroupFamilyTwoWays,
        "in a group: family spelled two ways",
        2_310,
    ),
    (
        Row::GroupDevelDisagrees,
        "in a group: devel flag disagreeing with the specs",
        9_310,
    ),
    (
        Row::GroupSpacedDevel,
        "in a group: a spaced devel extra",
        2_740,
    ),
    (
        Row::GroupNearMissDevel,
        "in a group: a near-miss devel extra",
        2_740,
    ),
    (
        Row::GroupOtherSpecFirst,
        "in a group: another package's spec first",
        4_880,
    ),
    (
        Row::GroupsDifferOnlyInToolchain,
        "two groups differing only in the toolchain",
        4_270,
    ),
    (
        Row::GroupOverKeep1,
        "a group with more candidates than --keep 1",
        4_990,
    ),
    (
        Row::GroupOverKeep2,
        "a group with more candidates than --keep 2",
        960,
    ),
    (
        Row::GroupOverKeep3,
        "a group with more candidates than --keep 3",
        130,
    ),
];
