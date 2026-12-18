// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The binary's side of `rocm diagnose --model`'s GGUF context-size estimate.
//!
//! The estimate itself lives in `rocm-core` ([`rocm_core::model_readiness`] and
//! the `gguf*` modules). What is here is what only the binary knows: the flags
//! as clap parsed them ([`KvCacheTypeArg`], [`ModelQuery`]), what `--report`
//! says when it is handed a model question it will not answer, and the mask
//! caveat: whether a device-visibility variable is set (read here), over the
//! `amd-smi` rows the host's memory was classified from (passed in).
//! [`attach_gguf_estimate`] also runs the repository-wide answer: a bare
//! `owner/repo` gets a [`rocm_core::gguf_repo_fit`] answer for every
//! quantization instead of one file's estimate.
//!
//! The `Diagnose` command variant is in `cli.rs` and its dispatch arm in
//! `main.rs`; `diagnose()` is in `diagnose_cmd.rs`, and the host assessment that
//! calls [`attach_gguf_estimate`] in `model_fit.rs`.

use crate::gpu_policy::GpuVramUsage;
use clap::ValueEnum;
// The variables that hide GPUs from the runtime, the list `rocm diagnose`
// reads too. The caveat text (`rocm_core::model_readiness::MASK_UNVERIFIED_NOTE`)
// names each of them; a test holds the two together.
use rocm_core::DEVICE_VISIBILITY_VARIABLES;
use rocm_core::gguf_fit::KvCacheType;
use rocm_core::gguf_source::GgufSource;
use rocm_core::model_readiness::{
    ContextRequest, HostFacts, ModelReadiness, UndeterminedReason, attach_context_estimate,
    note_unverified_mask,
};

/// KV cache element type for `rocm diagnose --model`'s GGUF estimate.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum KvCacheTypeArg {
    /// 16-bit floats (llama.cpp's default).
    #[value(name = "f16")]
    F16,
    /// 8-bit quantized: about half the size of f16.
    #[value(name = "q8_0")]
    Q8_0,
    /// 4-bit quantized: about a quarter the size of f16.
    #[value(name = "q4_0")]
    Q4_0,
}

impl From<KvCacheTypeArg> for KvCacheType {
    fn from(arg: KvCacheTypeArg) -> Self {
        match arg {
            KvCacheTypeArg::F16 => Self::F16,
            KvCacheTypeArg::Q8_0 => Self::Q8_0,
            KvCacheTypeArg::Q4_0 => Self::Q4_0,
        }
    }
}

/// What `rocm diagnose --model` was asked about.
pub(crate) struct ModelQuery {
    pub(crate) model_ref: String,
    pub(crate) context: ContextRequest,
}

impl ModelQuery {
    /// The question `--model` asks, with `--context-size` and `--kv-cache-type`
    /// as given (clap refuses either without `--model`).
    pub(crate) fn new(
        model_ref: String,
        context_size: Option<u64>,
        kv_cache_type: Option<KvCacheTypeArg>,
    ) -> Self {
        Self {
            model_ref,
            context: ContextRequest {
                context_size,
                kv_cache_type: kv_cache_type.map(Into::into),
            },
        }
    }
}

/// What `--report` says to stderr when it was given a model question: the report
/// is about this machine, so the model flags did nothing, and nothing about the
/// model was fetched. A flag that is accepted and silently has no effect reads as
/// an answer that was never asked for.
pub(crate) fn report_ignores_model_note(query: &ModelQuery) -> String {
    let mut ignored = vec!["--model"];
    if query.context.context_size.is_some() {
        ignored.push("--context-size");
    }
    if query.context.kv_cache_type.is_some() {
        ignored.push("--kv-cache-type");
    }
    let verb = if ignored.len() == 1 { "was" } else { "were" };
    format!(
        "note: --report describes this machine, not a model, so {} {verb} ignored and nothing \
         about the model was fetched",
        ignored.join(", ")
    )
}

/// Add the GGUF estimate to a readiness answer, and the mask caveat that goes
/// with it.
///
/// `vram` is the `amd-smi` reading the host's memory was classified from, passed
/// in rather than read again: each read is a subprocess.
///
/// A header read from the hub (a listing, a `HEAD`, then range requests, within
/// a two-minute budget) can take a while with nothing printed, so a spinner
/// covers it. It is drawn on stderr and only when stderr is a terminal, so
/// `--json` and piped output are unchanged.
pub(crate) fn attach_gguf_estimate(
    readiness: &mut ModelReadiness,
    context: &ContextRequest,
    host: &HostFacts,
    gguf_source: &dyn GgufSource,
    vram: Option<&[GpuVramUsage]>,
) {
    let _spinner = hub_read(readiness).map(|read| {
        crate::cli_progress::AnimatedSpinner::start(match read {
            HubRead::OneFile => format!(
                "Reading the GGUF header of {} from Hugging Face...",
                readiness.model_ref
            ),
            HubRead::EveryQuantization => format!(
                "Reading a GGUF header for each quantization of {} from Hugging Face...",
                readiness.model_ref
            ),
        })
    });
    attach_gguf_estimate_with(
        readiness,
        context,
        host,
        gguf_source,
        vram,
        device_visibility_mask_is_set(),
    );
}

/// What a hub read for this answer would be, for the spinner to say.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HubRead {
    /// One file, named as `owner/repo:QUANT` or `owner/repo:file.gguf`.
    OneFile,
    /// A bare `owner/repo`: a header for each quantization it publishes.
    EveryQuantization,
}

/// Whether estimating this answer reads from the hub, and what it reads. A
/// curated model, a local path and a reference that is not a GGUF make no
/// request.
///
/// The repository arm asks [`rocm_core::gguf_repo_fit::names_a_bare_repository`],
/// which is also what decides whether the probe runs, so the spinner cannot
/// promise a read that does not happen or stay silent through one that does.
fn hub_read(readiness: &ModelReadiness) -> Option<HubRead> {
    // Asked first, and with nothing in front of it: `names_a_bare_repository`
    // applies the catalog gate itself -- an answer the catalog resolved is not
    // a bare repository to it either -- so a copy of that gate here would be a
    // second thing to keep in step with the probe, which is the one thing this
    // function exists to avoid.
    if rocm_core::gguf_repo_fit::names_a_bare_repository(readiness).is_some() {
        return Some(HubRead::EveryQuantization);
    }
    // The one-file arm has no such shared decider. `parse_gguf_ref` reads the
    // reference and nothing else, so the gate is applied here for that arm
    // alone: a curated `owner/repo:QUANT` still parses as a hub file, and the
    // catalog answers it without a request.
    if readiness.undetermined_reason != Some(UndeterminedReason::ModelNotCurated)
        || readiness.canonical_model_id.is_some()
    {
        return None;
    }
    matches!(
        rocm_core::gguf_source::parse_gguf_ref(&readiness.model_ref),
        Some(rocm_core::gguf_source::GgufRef::Hub {
            variant: Some(_),
            ..
        })
    )
    .then_some(HubRead::OneFile)
}

/// [`attach_gguf_estimate`] with whether a mask is set passed in, so a test can
/// drive it without touching the process environment.
fn attach_gguf_estimate_with(
    readiness: &mut ModelReadiness,
    context: &ContextRequest,
    host: &HostFacts,
    gguf_source: &dyn GgufSource,
    vram: Option<&[GpuVramUsage]>,
    mask_set: bool,
) {
    // The two steps that can touch a file or the network, and only for a GGUF
    // reference the catalog does not carry: this one reads the header of the
    // file named, and the repository step below reads one header per
    // quantization. Headers, never weights.
    attach_context_estimate(readiness, context, host, gguf_source);
    // The repository arm of the same question. `attach_context_estimate` sizes
    // one named file and leaves a bare `owner/repo` alone; this sizes every
    // quantization the repository publishes, and does nothing for any other
    // reference, so the two never both act on one answer.
    rocm_core::gguf_repo_fit::attach_repository_fit(readiness, context, host, gguf_source);
    // Which card a device-visibility mask selects, in `amd-smi`'s numbering, has
    // not been verified on a multi-GPU machine, so an estimate that compared
    // memory says so when it could have compared the wrong card. After the
    // estimate, never before: the caveat is attached to the estimate it doubts.
    note_mask_for_rows(readiness, vram, mask_set);
}

/// [`note_unverified_mask`] over the rows `amd-smi` reported.
fn note_mask_for_rows(
    readiness: &mut ModelReadiness,
    vram: Option<&[GpuVramUsage]>,
    mask_set: bool,
) {
    let totals: Vec<u64> = vram
        .iter()
        .flat_map(|rows| rows.iter())
        .map(|usage| usage.total_mb)
        .collect();
    note_unverified_mask(readiness, mask_set, &totals);
}

/// Whether any of the variables that hide GPUs from the runtime is set, even to
/// nothing (which hides every one).
///
/// Wider than the mask [`rocm_core::usable_amd_gpu_indices`] applies, which
/// reads `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` only: the HIP runtime
/// also honours `CUDA_VISIBLE_DEVICES`, which the memory classification does
/// not, so a figure compared under it is just as open to doubt.
fn device_visibility_mask_is_set() -> bool {
    mask_set_where(|name| std::env::var_os(name).is_some())
}

/// Whether `is_set` holds for any of [`DEVICE_VISIBILITY_VARIABLES`].
fn mask_set_where(is_set: impl Fn(&str) -> bool) -> bool {
    DEVICE_VISIBILITY_VARIABLES.iter().any(|name| is_set(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_core::gguf_fit::ContextEstimate;
    use rocm_core::model_readiness::{AcceleratorMemory, ModelCatalogSource};

    /// The spinner is for a hub read only, and says which read it covers: one
    /// named file, or every quantization of a bare repository. A local path, a
    /// name that is not a GGUF reference and a curated model make no request,
    /// so they get none.
    #[test]
    fn only_a_hub_gguf_outside_the_catalog_is_read_from_the_hub() {
        let registry = rocm_core::builtin_model_recipe_registry();
        let host = HostFacts {
            accelerator_memory: AcceleratorMemory::Dedicated(24.0),
            system_ram_gib: None,
        };
        let answer = |model: &str| {
            crate::model_fit::assess_model_for_host(
                model,
                &ModelCatalogSource::Available(&registry),
                &host,
                None,
                None,
            )
        };
        assert_eq!(
            hub_read(&answer("some-lab/never-curated-7b:Q4_K_M")),
            Some(HubRead::OneFile)
        );
        assert_eq!(
            hub_read(&answer("some-lab/never-curated-7b:dir/m-Q4_K_M.gguf")),
            Some(HubRead::OneFile)
        );
        // A bare repository now reads too -- a header per quantization -- so
        // the spinner says that rather than naming one file.
        assert_eq!(
            hub_read(&answer("some-lab/never-curated-7b")),
            Some(HubRead::EveryQuantization)
        );
        for model in ["models/m.gguf", "not-a-gguf-at-all"] {
            assert_eq!(hub_read(&answer(model)), None, "{model}");
        }
        let curated = &registry.recipes[0].canonical_model_id;
        assert_eq!(hub_read(&answer(curated)), None, "{curated}");
    }

    /// The catalog gate the one-file arm applies for itself, in the one state
    /// where only that arm can apply it: a reference the catalog *did* answer
    /// that is still written `owner/repo:QUANT`. The repository arm's gate
    /// lives inside `names_a_bare_repository`, so nothing it does covers this,
    /// and dropping the gate as a duplicate of that one would draw a spinner
    /// promising a hub read for an answer that makes no request.
    ///
    /// Built by taking a real answer about an uncurated reference and marking
    /// it answered, each way round separately: a recipe whose canonical id
    /// carries a quantization would arrive exactly so.
    #[test]
    fn a_catalog_answer_written_as_a_hub_file_still_reads_nothing() {
        let registry = rocm_core::builtin_model_recipe_registry();
        let host = HostFacts {
            accelerator_memory: AcceleratorMemory::Dedicated(24.0),
            system_ram_gib: None,
        };
        let uncurated = || {
            crate::model_fit::assess_model_for_host(
                "some-lab/never-curated-7b:Q4_K_M",
                &ModelCatalogSource::Available(&registry),
                &host,
                None,
                None,
            )
        };
        // The premise: unanswered, this reference is a hub read.
        assert_eq!(hub_read(&uncurated()), Some(HubRead::OneFile));
        let mut resolved = uncurated();
        resolved.canonical_model_id = Some("some-lab/curated-7b".to_owned());
        assert_eq!(
            hub_read(&resolved),
            None,
            "the catalog named this model, so there is nothing to read from the hub: {resolved:?}"
        );
        let mut settled = uncurated();
        settled.undetermined_reason = None;
        assert_eq!(
            hub_read(&settled),
            None,
            "the answer is not waiting on the catalog, so no hub read follows it: {settled:?}"
        );
    }

    /// A readiness whose estimate compared memory, built without a network: the
    /// header comes from the in-memory [`tiny_gguf`] through [`OneFile`].
    ///
    /// Sized for real rather than hand-assembled from
    /// [`ContextEstimate::unreadable`] with `available_gib` poked in
    /// afterwards. That shape -- the host's memory with no total beside it --
    /// is exactly the one `note_unverified_mask` must leave alone, so a fixture
    /// built that way would have stood for "compared" while being the opposite
    /// of it, and the test below would have certified the bug.
    fn readiness_with_a_compared_estimate() -> ModelReadiness {
        let host = HostFacts {
            accelerator_memory: AcceleratorMemory::Dedicated(24.0),
            system_ram_gib: Some(64.0),
        };
        let registry = rocm_core::builtin_model_recipe_registry();
        let mut readiness = crate::model_fit::assess_model_for_host(
            "some-lab/never-curated-7b:Q4_K_M",
            // A reachable catalog that does not carry this reference: that is
            // what `attach_context_estimate` sizes a GGUF for. An unreachable
            // catalog leaves a different undetermined reason behind and gets no
            // estimate at all.
            &ModelCatalogSource::Available(&registry),
            &host,
            None,
            None,
        );
        // No rows and no mask: the caveat is what each caller applies itself.
        attach_gguf_estimate_with(
            &mut readiness,
            &ContextRequest::default(),
            &host,
            &OneFile(tiny_gguf()),
            None,
            false,
        );
        assert!(
            readiness
                .estimate
                .as_ref()
                .is_some_and(ContextEstimate::compared_with_memory),
            "premise: the fixture has to be an estimate that really was compared: {:?}",
            readiness.estimate
        );
        readiness
    }

    fn gpu_row(index: u32, total_gib: u64) -> GpuVramUsage {
        GpuVramUsage {
            index,
            used_mb: 0,
            total_mb: total_gib * 1024,
        }
    }

    /// `--report` ignores the model flags it was given, and says which, so a flag
    /// that did nothing is not taken for one that was answered.
    #[test]
    fn the_report_note_names_exactly_the_model_flags_that_were_ignored() {
        let note = |context_size: Option<u64>, kv: Option<KvCacheTypeArg>| {
            report_ignores_model_note(&ModelQuery::new("o/r:Q4_K_M".to_owned(), context_size, kv))
        };
        let alone = note(None, None);
        assert!(alone.contains("--model was ignored"), "{alone}");
        assert!(!alone.contains("--context-size"), "{alone}");
        assert!(!alone.contains("--kv-cache-type"), "{alone}");
        let both = note(Some(4096), Some(KvCacheTypeArg::Q8_0));
        assert!(
            both.contains("--model, --context-size, --kv-cache-type were ignored"),
            "{both}"
        );
        let size_only = note(Some(4096), None);
        assert!(
            size_only.contains("--model, --context-size were ignored")
                && !size_only.contains("--kv-cache-type"),
            "{size_only}"
        );
        assert!(
            both.contains("nothing about the model was fetched"),
            "{both}"
        );
    }

    /// The flags reach the request as given.
    #[test]
    fn the_query_carries_the_flags_as_given() {
        let query = ModelQuery::new(
            "o/r:Q4_K_M".to_owned(),
            Some(8192),
            Some(KvCacheTypeArg::Q4_0),
        );
        assert_eq!(query.model_ref, "o/r:Q4_K_M");
        assert_eq!(
            query.context,
            ContextRequest {
                context_size: Some(8192),
                kv_cache_type: Some(KvCacheType::Q4_0),
            }
        );
        let unasked = ModelQuery::new("o/r:Q4_K_M".to_owned(), None, None);
        assert_eq!(unasked.context, ContextRequest::default());
    }

    /// The glue between `amd-smi`'s rows and the caveat: cards of two sizes and a
    /// mask say it, and every other host does not.
    #[test]
    fn the_unverified_mask_note_reaches_an_estimate_when_the_gpus_differ() {
        let noted = |rows: Option<&[GpuVramUsage]>, mask_set: bool| {
            let mut readiness = readiness_with_a_compared_estimate();
            note_mask_for_rows(&mut readiness, rows, mask_set);
            readiness
                .estimate
                .unwrap()
                .notes
                .iter()
                .any(|note| note.contains("has not been verified"))
        };
        let mixed = [gpu_row(0, 24), gpu_row(1, 8)];
        let same = [gpu_row(0, 24), gpu_row(1, 24)];
        assert!(noted(Some(&mixed), true));
        assert!(!noted(Some(&mixed), false), "no mask, nothing to doubt");
        assert!(!noted(Some(&same), true), "the same card either way");
        assert!(!noted(None, true), "no rows, no figure compared");
    }

    /// Each variable on its own counts as a mask, and the caveat names each.
    #[test]
    fn each_visibility_variable_alone_is_a_mask_and_the_caveat_names_it() {
        // The three the runtime honours, named here so dropping one from the
        // constant fails; and every entry of the constant, so adding one that
        // the caveat does not name fails too.
        for variable in [
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        ] {
            assert!(
                DEVICE_VISIBILITY_VARIABLES.contains(&variable),
                "{variable}"
            );
        }
        for variable in DEVICE_VISIBILITY_VARIABLES {
            assert!(mask_set_where(|name| name == variable), "{variable}");
            assert!(
                rocm_core::model_readiness::MASK_UNVERIFIED_NOTE.contains(variable),
                "{variable}"
            );
        }
        assert!(!mask_set_where(|_| false));
    }

    /// A GGUF of a few kilobytes: 32 layers, 8 KV heads of width 128, so its
    /// KV cache is real and an estimate compares it against the card.
    fn tiny_gguf() -> Vec<u8> {
        fn string(out: &mut Vec<u8>, value: &str) {
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
        }
        fn entry_u32(out: &mut Vec<u8>, key: &str, value: u32) {
            string(out, key);
            out.extend_from_slice(&4_u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        let mut metadata = Vec::new();
        string(&mut metadata, "general.architecture");
        metadata.extend_from_slice(&8_u32.to_le_bytes());
        string(&mut metadata, "t");
        entry_u32(&mut metadata, "t.block_count", 32);
        entry_u32(&mut metadata, "t.embedding_length", 4096);
        entry_u32(&mut metadata, "t.feed_forward_length", 14336);
        entry_u32(&mut metadata, "t.attention.head_count", 32);
        entry_u32(&mut metadata, "t.attention.head_count_kv", 8);
        entry_u32(&mut metadata, "t.context_length", 8192);
        let mut file = Vec::new();
        file.extend_from_slice(b"GGUF");
        file.extend_from_slice(&3_u32.to_le_bytes());
        file.extend_from_slice(&1_u64.to_le_bytes());
        file.extend_from_slice(&7_u64.to_le_bytes());
        file.extend_from_slice(&metadata);
        string(&mut file, "w");
        file.extend_from_slice(&1_u32.to_le_bytes());
        file.extend_from_slice(&1024_u64.to_le_bytes());
        file.extend_from_slice(&0_u32.to_le_bytes());
        file.extend_from_slice(&0_u64.to_le_bytes());
        file.resize(file.len().div_ceil(32) * 32, 0);
        file
    }

    struct OneFile(Vec<u8>);

    impl GgufSource for OneFile {
        fn open(
            &self,
            _reference: &rocm_core::gguf_source::GgufRef,
        ) -> anyhow::Result<rocm_core::gguf_source::OpenedGguf> {
            Ok(rocm_core::gguf_source::OpenedGguf {
                reader: Box::new(std::io::Cursor::new(self.0.clone())),
                size: self.0.len() as u64 + 1024 * 1024 * 1024,
                description: "t.gguf".to_owned(),
            })
        }
    }

    /// The glue end to end: an estimate is read through the source and compared
    /// with the card, and the mask caveat lands on it -- which it can only do
    /// once the estimate exists, so the order of the two steps matters.
    #[test]
    fn attaching_an_estimate_under_a_mask_on_mixed_gpus_carries_the_caveat() {
        let registry = rocm_core::builtin_model_recipe_registry();
        let host = HostFacts {
            accelerator_memory: AcceleratorMemory::Dedicated(24.0),
            system_ram_gib: Some(64.0),
        };
        let attach = |mask_set: bool, rows: &[GpuVramUsage]| {
            let mut readiness = crate::model_fit::assess_model_for_host(
                "some-lab/never-curated-7b:Q4_K_M",
                &ModelCatalogSource::Available(&registry),
                &host,
                None,
                None,
            );
            attach_gguf_estimate_with(
                &mut readiness,
                &ContextRequest::default(),
                &host,
                &OneFile(tiny_gguf()),
                Some(rows),
                mask_set,
            );
            readiness
        };
        let mixed = [gpu_row(0, 24), gpu_row(1, 8)];
        let noted = attach(true, &mixed);
        let estimate = noted.estimate.as_ref().expect("an estimate was attached");
        // Sized and compared, not just tagged with the card: `available_gib` is
        // set before sizing, so on its own it would hold for an estimate that
        // failed.
        assert_eq!(
            estimate.outcome,
            rocm_core::gguf_fit::EstimateOutcome::Fits,
            "{estimate:?}"
        );
        assert!(estimate.total_gib.is_some(), "{estimate:?}");
        assert!(
            estimate
                .notes
                .iter()
                .any(|note| note == rocm_core::model_readiness::MASK_UNVERIFIED_NOTE),
            "{:?}",
            estimate.notes
        );
        let unmasked = attach(false, &mixed);
        assert!(
            !unmasked
                .estimate
                .expect("an estimate")
                .notes
                .iter()
                .any(|note| note == rocm_core::model_readiness::MASK_UNVERIFIED_NOTE)
        );
    }

    // Every spelling the flag takes maps to the type the estimate uses, so a
    // mismatch between the two enums cannot silently estimate another cache.
    #[test]
    fn every_kv_cache_flag_value_names_the_matching_estimate_type() {
        for arg in KvCacheTypeArg::value_variants() {
            let name = arg
                .to_possible_value()
                .expect("named")
                .get_name()
                .to_owned();
            let kind = KvCacheType::from(*arg);
            assert_eq!(kind.name(), name);
        }
    }
}
