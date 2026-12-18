// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Every quantization of a GGUF repository, each with its own fit.
//!
//! [`crate::gguf_fit`] answers for one file. A Hugging Face GGUF repository
//! publishes the same model at a dozen or more quantizations that differ
//! hugely in size, and a user who does not know which of them their machine
//! can run has nothing to name. This module answers the repository: a header
//! per quantization, read through [`crate::gguf_source`] under one shared
//! budget, each sized by [`estimate_fit`] against the same host.
//!
//! A header per file, never one header scaled by the others' sizes. The
//! weights are a file's size less *its* `data_offset`, and the input embedding
//! is clamped against *its* next tensor's offset (`sizing` in
//! [`crate::gguf_fit`]); both differ per file, so a borrowed header would
//! state one quantization's breakdown with another's confidence. A
//! quantization that could not be reached inside the budget, or that lies past the
//! per-command cap ([`crate::gguf_source::MAX_PROBED_QUANTIZATIONS`]), is reported
//! as not estimated, with the reason, and never guessed. [`repository_fit_lines`]
//! renders the rows smallest first.

use crate::diagnose::Fix;
use crate::gguf_fit::{
    CannotEstimateReason, ContextEstimate, DEDICATED_VRAM_OPENING, ESTIMATE_CAVEAT,
    EstimateOutcome, FitRequest, KvCacheType, SERVE_CONTEXT_NOTE, SHARED_POOL_OPENING,
    estimate_fit, shown_total_need, tokens, whole_mib_offered,
};
use crate::gguf_source::{
    GgufRef, GgufSource, NotProbed, QuantProbeOutcome, RepositoryProbe, is_safe_variant,
    parse_gguf_ref,
};
use crate::model_readiness::{
    ContextRequest, DEFAULT_CONTEXT_SIZE, HostFacts, ModelReadiness, UndeterminedReason, format_gib,
};
use serde::{Deserialize, Serialize};

const GIB: f64 = (1024 * 1024 * 1024) as f64;

/// Why one quantization carries no estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotEstimatedReason {
    /// The budget the whole repository read shares ran out first.
    BudgetSpent,
    /// The repository publishes more quantizations than one command reads.
    TooManyQuantizations,
    /// The file was reached and its header could not be read.
    HeaderUnreadable,
}

/// One quantization of a repository: either an estimate, or why there is none.
///
/// Tagged `answer` rather than `outcome`, and flattened into [`QuantFit`], so
/// one row is one flat JSON object: the estimate's own `outcome` (fits /
/// does not fit / cannot estimate) keeps that name, and `answer` says whether
/// there is an estimate at all.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "answer")]
pub enum QuantFitOutcome {
    /// The header was read and sized against this host.
    Estimated(Box<ContextEstimate>),
    /// No figures, and why.
    NotEstimated {
        reason: NotEstimatedReason,
        /// The specific cause, in words.
        detail: String,
    },
}

/// The fit of one quantization a repository publishes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantFit {
    /// The GGUF file in the repository, by full name.
    pub file: String,
    /// The quantization label read off that name (`Q4_K_M`, `IQ4_XS`, `F16`),
    /// when the name carries one. `None` for a file named some other way: the
    /// row then shows the file name, never a guessed label.
    pub quantization: Option<String>,
    /// The size of the whole file in bytes, when it is known.
    pub size_bytes: Option<u64>,
    #[serde(flatten)]
    pub outcome: QuantFitOutcome,
}

impl QuantFit {
    /// What to call this row: its quantization label, or its file name when the
    /// name carries no label.
    #[must_use]
    pub fn label(&self) -> &str {
        self.quantization.as_deref().unwrap_or(&self.file)
    }

    /// The estimate this row carries, whether or not it worked any figures out.
    fn estimate(&self) -> Option<&ContextEstimate> {
        match &self.outcome {
            QuantFitOutcome::Estimated(estimate) => Some(estimate),
            QuantFitOutcome::NotEstimated { .. } => None,
        }
    }

    /// The estimate, when this quantization has one with figures in it.
    fn sized(&self) -> Option<&ContextEstimate> {
        self.estimate()
            .filter(|estimate| estimate.total_bytes.is_some())
    }

    /// Whether this row was never fetched because the command stopped first:
    /// past the probe cap, or past the shared budget.
    ///
    /// The one state with no figures where naming the row is still a remedy: a
    /// run asking for one quantization gets a fresh budget and is not subject
    /// to the cap, so it reads the header this run skipped. The counterpart on
    /// the repository, [`RepositoryFit::skipped`], counts these.
    #[must_use]
    pub const fn skipped(&self) -> bool {
        matches!(
            self.outcome,
            QuantFitOutcome::NotEstimated {
                reason: NotEstimatedReason::BudgetSpent | NotEstimatedReason::TooManyQuantizations,
                ..
            }
        )
    }

    /// Whether this row's figures were put beside a figure for this host's
    /// memory, whichever way the comparison then came out -- including a row
    /// that was given no verdict because the formula does not measure its
    /// layout. The one question [`ContextEstimate::compared_with_memory`] asks,
    /// asked of a row.
    #[must_use]
    pub fn compared_with_memory(&self) -> bool {
        self.estimate()
            .is_some_and(ContextEstimate::compared_with_memory)
    }

    /// Whether this quantization fits on the host it was sized against.
    #[must_use]
    pub fn fits(&self) -> bool {
        self.sized()
            .is_some_and(|estimate| estimate.outcome == EstimateOutcome::Fits)
    }
}

/// Every quantization a repository publishes, with its fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepositoryFit {
    /// `owner/repo`, as the user wrote it.
    pub repository: String,
    /// One entry per quantization, smallest first, so the one a modest machine
    /// can actually run is at the top.
    pub quantizations: Vec<QuantFit>,
    /// How many GGUF files in the repository are multimodal projectors, which
    /// are not language models and are not sized.
    pub projectors: usize,
    /// The context size every row was sized for.
    pub context_size: u64,
}

impl RepositoryFit {
    /// How many quantizations were sized against this host.
    #[must_use]
    pub fn estimated(&self) -> usize {
        self.quantizations
            .iter()
            .filter(|quant| quant.sized().is_some())
            .count()
    }

    /// How many had their GGUF header fetched and parsed, whether or not a size
    /// came out of it -- except a header read against a file whose length the
    /// hub never reported. That row lands in
    /// [`NotEstimatedReason::HeaderUnreadable`], which [`Self::unreadable`]
    /// counts, and so is missing from this one. The pairing cannot arise
    /// through `probe_quantizations`, whose `Read` outcome always carries a
    /// length; it is representable only to a caller building a [`QuantProbe`]
    /// by hand, as the e2e hub fixtures do, and the match arm that maps it
    /// says so.
    ///
    /// Apart from [`Self::estimated`], which counts rows that reached figures.
    /// A header can be read and still yield none -- one shard of a split model
    /// carries the metadata but not the weights -- so reporting `estimated` as
    /// the number of headers read called those rows unread, and offered the
    /// remedy for a row nobody had looked at.
    ///
    /// A projector is the other way a GGUF yields no language-model figures,
    /// and it is deliberately not one of these: `repository_quantizations` in
    /// [`crate::gguf_source`] drops every projector before the candidate list
    /// is built, so none ever becomes a row here, and [`Self::projectors`]
    /// above counts them instead. Said because naming a projector file
    /// directly *is* a real read-and-unsizeable case on the single-file path,
    /// and carrying that reasoning across to this type would describe a row
    /// this one cannot hold.
    #[must_use]
    pub fn read(&self) -> usize {
        self.quantizations
            .iter()
            .filter(|quant| quant.estimate().is_some())
            .count()
    }

    /// How many were compared with memory this host was measured to have and
    /// came out of it with a verdict.
    ///
    /// Apart from [`Self::estimated`], because a host whose GPU memory could
    /// not be read still gets every quantization's figures -- but none of them
    /// a verdict, and "0 of 14 fit" would read as a firm no rather than as a
    /// comparison that never happened.
    ///
    /// Apart from [`Self::compared_with_memory`], because a row whose layout
    /// the formula does not measure (mixture-of-experts, state-space, a header
    /// missing a width) is deliberately given no verdict even though both
    /// figures are there: its own row says "not compared", so counting it in
    /// the denominator of "N of M fit" would contradict the table underneath.
    #[must_use]
    pub fn compared(&self) -> usize {
        self.quantizations
            .iter()
            .filter(|quant| {
                quant.estimate().is_some_and(|estimate| {
                    estimate.compared_with_memory()
                        && estimate.outcome != EstimateOutcome::CannotEstimate
                })
            })
            .count()
    }

    /// How many rows have figures of their own beside a figure for this host's
    /// memory -- the rows a memory reading taken from the wrong device would
    /// have falsified, whether or not they were given a verdict.
    #[must_use]
    pub fn compared_with_memory(&self) -> usize {
        self.quantizations
            .iter()
            .filter(|quant| quant.compared_with_memory())
            .count()
    }

    /// How many fit.
    #[must_use]
    pub fn fitting(&self) -> usize {
        self.quantizations.iter().filter(|q| q.fits()).count()
    }

    /// How many were never fetched because this command stopped first: past the
    /// probe cap, or past the shared budget.
    ///
    /// Apart from [`Self::unreadable`] because only these have the remedy:
    /// asking for one by name gets a fresh budget and is not subject to the
    /// cap, so the header this command skipped is read on that run.
    #[must_use]
    pub fn skipped(&self) -> usize {
        self.quantizations
            .iter()
            .filter(|quant| quant.skipped())
            .count()
    }

    /// How many were reached and could not be read: a gated or private `403`, a
    /// `404`, a malformed header, a hub that did not say how large the file is.
    ///
    /// Counted apart from [`Self::skipped`] because the remedy differs and
    /// offering the wrong one sends the user round a loop: naming one of these
    /// as `owner/repo:QUANT` requests the identical URL and fails identically.
    #[must_use]
    pub fn unreadable(&self) -> usize {
        self.quantizations
            .iter()
            .filter(|quant| {
                matches!(
                    quant.outcome,
                    QuantFitOutcome::NotEstimated {
                        reason: NotEstimatedReason::HeaderUnreadable,
                        ..
                    }
                )
            })
            .count()
    }
}

/// Whether `readiness` is an answer about a bare `owner/repo`: a reference the
/// catalog does not carry, naming a repository rather than one file.
///
/// The one place that decides it, so the spinner the CLI draws (`hub_read` in
/// `apps/rocm/src/diagnose_model.rs`) and the probe itself cannot disagree
/// about whether a request is about to be made.
#[must_use]
pub fn names_a_bare_repository(readiness: &ModelReadiness) -> Option<(String, String)> {
    if readiness.canonical_model_id.is_some()
        || readiness.undetermined_reason != Some(UndeterminedReason::ModelNotCurated)
    {
        return None;
    }
    match parse_gguf_ref(&readiness.model_ref) {
        Some(GgufRef::Hub {
            owner,
            repo,
            variant: None,
        }) => Some((owner, repo)),
        _ => None,
    }
}

/// Answer a bare `owner/repo` by sizing every quantization it publishes.
///
/// Does nothing for any other answer, so a caller can call it unconditionally
/// beside [`crate::model_readiness::attach_context_estimate`], which leaves a
/// bare repository alone.
pub fn attach_repository_fit(
    readiness: &mut ModelReadiness,
    request: &ContextRequest,
    host: &HostFacts,
    source: &dyn GgufSource,
) {
    let Some((owner, repo)) = names_a_bare_repository(readiness) else {
        return;
    };
    let fit_request = FitRequest {
        context_size: request.context_size.unwrap_or(DEFAULT_CONTEXT_SIZE),
        context_size_defaulted: request.context_size.is_none(),
        kv_cache_type: request.kv_cache_type.unwrap_or(KvCacheType::F16),
    };
    match source.probe_quantizations(&owner, &repo) {
        Ok(probe) => {
            let fit = repository_fit(&readiness.model_ref, probe, &fit_request, host);
            apply_repository_fit(readiness, fit);
        }
        Err(error) => {
            readiness.evidence.push(format!(
                "the files of `{}` could not be listed, so none of its quantizations was sized: \
                 {error:#}",
                readiness.model_ref
            ));
            readiness.route = None;
            readiness.fix = Some(Fix {
                summary: "act on the reason above (a misspelt repository, no route to Hugging \
                          Face, a busy hub to wait for, or a gated repository), then ask again"
                    .to_owned(),
                verify: format!("rocm diagnose --model {}", readiness.model_ref),
                notes: vec![
                    "a gated or private repository cannot be read, because no token is sent: \
                     download a file yourself and ask about its local path"
                        .to_owned(),
                ],
                ..Fix::default()
            });
        }
    }
}

/// Turn what the probe found into the per-quantization answer, sizing each
/// header that was read against `host`.
#[must_use]
pub fn repository_fit(
    repository: &str,
    probe: RepositoryProbe,
    request: &FitRequest,
    host: &HostFacts,
) -> RepositoryFit {
    let quantizations = probe
        .quants
        .into_iter()
        .map(|quant| {
            let quantization = quantization_label(&quant.file);
            let outcome = match (quant.outcome, quant.size) {
                (QuantProbeOutcome::Read(header), Some(size)) => {
                    let estimate = estimate_fit(
                        &header,
                        size,
                        &format!("{repository}: {}", quant.file),
                        request,
                        host.accelerator_memory,
                        host.system_ram_gib,
                    );
                    QuantFitOutcome::Estimated(Box::new(estimate))
                }
                // A header with no size cannot be sized: the weights are the
                // file's size less its header.
                //
                // Not reachable through `probe_quantizations` today:
                // `read_one_header` returns `Ok((header, size))`, so a `Read`
                // outcome always arrives with a length. Kept rather than made
                // `unreachable!()` because the pairing is representable in the
                // types a caller may build -- the e2e hub fixtures construct
                // `QuantProbe` directly -- and a panic in a sizing path is a
                // worse answer than a row saying the length was not reported.
                (QuantProbeOutcome::Read(_), None) => QuantFitOutcome::NotEstimated {
                    reason: NotEstimatedReason::HeaderUnreadable,
                    detail: "the hub did not report how large this file is, so its weights \
                             cannot be sized"
                        .to_owned(),
                },
                (QuantProbeOutcome::NotRead { reason, detail }, _) => {
                    QuantFitOutcome::NotEstimated {
                        reason: match reason {
                            NotProbed::BudgetSpent => NotEstimatedReason::BudgetSpent,
                            NotProbed::TooManyQuantizations => {
                                NotEstimatedReason::TooManyQuantizations
                            }
                            NotProbed::Unreadable => NotEstimatedReason::HeaderUnreadable,
                        },
                        detail,
                    }
                }
            };
            QuantFit {
                file: quant.file,
                quantization,
                size_bytes: quant.size,
                outcome,
            }
        })
        .collect();
    RepositoryFit {
        repository: repository.to_owned(),
        quantizations,
        projectors: probe.projectors,
        context_size: request.context_size,
    }
}

/// Put `fit` on `readiness`, with the evidence that reads it out and the plan
/// that follows from it.
fn apply_repository_fit(readiness: &mut ModelReadiness, fit: RepositoryFit) {
    // The route sends a user to the upstream tracker because the catalog lacks
    // the model. The repository was read directly, so that is no longer the
    // question.
    readiness.route = None;
    readiness.fix = None;
    let total = fit.quantizations.len();
    if total == 0 {
        readiness.evidence.push(if fit.projectors > 0 {
            format!(
                "every GGUF file in `{}` is a multimodal projector (mmproj), not a language \
                 model, so there is nothing to size",
                fit.repository
            )
        } else {
            format!(
                "`{}` holds no GGUF file, so there is nothing to size",
                fit.repository
            )
        });
        readiness.quantizations = Some(fit);
        return;
    }
    let estimated = fit.estimated();
    let read = fit.read();
    readiness.evidence.push(format!(
        "`{}` names a repository, so every quantization in it was answered: it publishes {total} \
         language-model {}, of which {read} had {} read and {estimated} could be sized from it; \
         the weights were not downloaded",
        fit.repository,
        plural(total, "quantization", "quantizations"),
        plural(read, "a GGUF header", "GGUF headers"),
    ));
    // Three different reasons a row carries no figures, and only the first has
    // the "name it and it is sized" remedy.
    //
    // A row this command never fetched -- past the probe cap, or past the
    // budget -- is sized by naming it alone, because that asks for the one
    // header this run skipped, on a fresh budget and outside the cap.
    //
    // A row that was *reached* and could not be read is not: a gated or private
    // `403`, a `404`, a malformed header. Naming it requests the identical URL
    // and fails identically, so the only honest remedy is the cause on its own
    // row. Counting it into the group above was the same loop the read-but-
    // unsizeable split below was pulled out of, one level up: the per-row text
    // told these two apart and this sentence did not.
    //
    // A row that *was* read and still has no figures is a file the formula
    // cannot size at all: one shard of a split model carries the metadata and
    // not the weights, and `rocm diagnose --model owner/repo:QUANT` on that
    // shard says exactly the same thing again.
    let skipped = fit.skipped();
    if skipped > 0 {
        readiness.evidence.push(format!(
            "{skipped} of the {total} {} not read because this command stopped first, for the \
             reason on its row; naming one as `{}:QUANT` reads and sizes it on its own",
            plural(skipped, "was", "were"),
            fit.repository
        ));
    }
    let unreadable = fit.unreadable();
    if unreadable > 0 {
        readiness.evidence.push(format!(
            "{unreadable} of the {total} {} reached and could not be read, for the reason on its \
             row; naming one as `{}:QUANT` asks for the same file again and gives the same \
             answer, so the reason on the row is what to act on",
            plural(unreadable, "was", "were"),
            fit.repository
        ));
    }
    let read_but_unsized = read - estimated;
    if read_but_unsized > 0 {
        readiness.evidence.push(format!(
            "{read_but_unsized} of the {total} {} read but could not be sized, for the reason on \
             its row; naming one on its own gives the same answer, because the file itself is \
             not one this estimate can size",
            plural(read_but_unsized, "was", "were"),
        ));
    }
    // "0 of 14 fit" and "none of them was compared" are different answers, and
    // only the second is true on a host whose memory could not be read. Said
    // once here rather than on every row, which would repeat one fact about
    // the host a dozen times.
    if estimated > 0 && fit.compared() == 0 {
        readiness.evidence.push(format!(
            "none of them was compared with this host: {}, so each row gives what the \
             quantization needs and no verdict",
            // A row that carries figures, not merely the first `Estimated` one:
            // a split-model shard is `Estimated` with no total, `uncompared`
            // has no arm for it, and it would fall through to the bare
            // "nothing was compared" -- losing the host-level reason this
            // sentence exists to give. The branch is entered on
            // `estimated > 0`, which counts sized rows, so a sized row is
            // always there to find and the fallback stays unreachable here.
            fit.quantizations
                .iter()
                .find_map(|quant| quant.sized().map(uncompared))
                .unwrap_or("nothing was compared")
        ));
    } else if fit.compared() > 0 && fit.fitting() == 0 {
        readiness.evidence.push(format!(
            "no quantization that was compared fits in the memory this host offers at {}",
            tokens(fit.context_size)
        ));
    }
    // The memory every verdict above was measured against, said once.
    //
    // The single-file path opens its memory line with `SHARED_POOL_OPENING` or
    // `DEDICATED_VRAM_OPENING` (`gguf_fit::evidence_lines`) and the curated
    // path discloses the same thing in its own voice. A table of a dozen rows
    // is not a reason to drop it: on an integrated GPU the figure is a ceiling
    // on memory shared with the operating system rather than dedicated VRAM,
    // and a bare "fits" read without that reads as a promise the host cannot
    // make. The APU audience is the one this whole-repository answer was added
    // for, so this was the surface that could least afford to omit it -- it did
    // omit it, and this is the fix.
    //
    // Said once here rather than on every row, for the same reason the
    // "none of them was compared" line above is: it is one fact about the host,
    // and a dozen repetitions of it would crowd out the rows.
    //
    // Taken from a row that reached a verdict, which is two conditions asked as
    // one. `QuantFit::sized` already withholds a row with no total, so among
    // the rows this walks, "carries a host figure" and "was compared" are the
    // same question -- `ContextEstimate::compared_with_memory` asks both halves
    // and would be the redundant second guard here, not a stricter one. Both
    // halves still have to hold, and each fails on its own host: a split shard
    // carries the host's memory with no total of its own, and a host whose
    // memory could not be read is sized all the same and carries a total with
    // no figure. `a_host_with_no_verdicts_is_given_no_memory_sentence` plants
    // one of each.
    //
    // `available_gib` and `available_is_shared_pool` are facts about the host,
    // so every row that carries them carries the same pair and the first will
    // do. Where nothing reached a verdict, the branch above has already named
    // the host-level reason, and this says nothing rather than attaching a
    // figure to verdicts that do not exist.
    if let Some((available, shared_pool)) = fit
        .quantizations
        .iter()
        .filter_map(QuantFit::sized)
        .find_map(|estimate| {
            estimate
                .available_gib
                .map(|available| (available, estimate.available_is_shared_pool))
        })
    {
        let offered = whole_mib_offered(available);
        readiness.evidence.push(if shared_pool {
            format!(
                "{SHARED_POOL_OPENING}{offered} MiB ({}) in total; that is a ceiling it shares \
                 with the operating system, and memory other processes already hold is not \
                 subtracted -- every verdict above is against that figure",
                format_gib(available)
            )
        } else {
            format!(
                "{DEDICATED_VRAM_OPENING}{offered} MiB ({}) in total; memory other processes \
                 already hold is not subtracted -- every verdict above is against that figure",
                format_gib(available)
            )
        });
    }
    // The context size the whole table was sized for, where the user never
    // asked for one. The single-file path appends this to its own parts line
    // (`gguf_fit::evidence_lines`); here the heading names one context size for
    // every row, so the notice belongs beside the table rather than on any row
    // of it. Read off a sized row rather than carried on `RepositoryFit`,
    // because every row is built from the one `FitRequest` and so agrees.
    if fit
        .quantizations
        .iter()
        .filter_map(QuantFit::sized)
        .any(|estimate| estimate.context_size_defaulted)
    {
        readiness.evidence.push(format!(
            "every row above was sized at {} because no context size was asked for; pass \
             --context-size to size them for the context you mean",
            tokens(fit.context_size)
        ));
    }
    // Gated on there being figures to caveat, not on a verdict having been
    // reached. `model_readiness.rs` gates its serve notes on the verdict
    // because it is choosing between `SERVE_CONTEXT_NOTE` and
    // `SERVE_OPTIONS_NOTE`, and the suggestions the second points at exist only
    // once a comparison produced them. There is no such choice here: both
    // sentences are claims about the figures rather than about the comparison,
    // so they are true of a host whose memory could not be read -- and that
    // host still gets a full table. Written down because the asymmetry reads
    // like an oversight and has been raised as one.
    if estimated > 0 {
        readiness.warnings.push(ESTIMATE_CAVEAT.to_owned());
        readiness.warnings.push(SERVE_CONTEXT_NOTE.to_owned());
    }
    // The quantization to look at next -- and only where asking by name can
    // actually answer, which is what picks the row rather than its position.
    //
    // The largest that fits, so the user keeps the most quality their host can
    // hold. Failing that, the smallest row that carries a total: naming it
    // produces the parts behind that total, which the per-quantization rows do
    // not carry. Failing that, the smallest row this command never read, where
    // naming it is what gets the header read at all -- on a fresh budget and
    // outside the cap.
    //
    // And where the repository has none of those, no step at all. What is left
    // are exactly the rows the evidence above has just finished saying not to
    // ask about again: a quantization the hub refused answers the identical
    // request identically, and one that was read and still could not be sized
    // is not a file this estimate can size however often it is named. Taking
    // the first row regardless -- which is what this did -- put a command under
    // an evidence line predicting that that command fails.
    let next = fit
        .quantizations
        .iter()
        .rev()
        .find(|quant| quant.fits())
        .or_else(|| {
            fit.quantizations
                .iter()
                .find(|quant| quant.sized().is_some())
        })
        .or_else(|| fit.quantizations.iter().find(|quant| quant.skipped()));
    if let Some(next) = next
        && let Some(reference) = quantization_reference(&fit.repository, next)
    {
        let summary = if next.fits() {
            // "The largest that fits" is only true of the rows that were read:
            // a row the cap or the budget cut off was never compared, and a
            // larger one among them could fit too. Where one went unread the
            // claim is narrowed to what was actually looked at, rather than
            // promising a maximum over files this command never saw.
            let largest = if fit.quantizations.len() > fit.estimated() {
                "the largest of those read that fits"
            } else {
                "the largest that fits"
            };
            format!(
                "ask about one quantization by name for the parts behind its total ({} is {})",
                next.label(),
                largest
            )
        } else if next.sized().is_some() {
            // Not "the smallest in the repository": where the smallest file is
            // one the hub refused, the smallest *sized* row is not the first
            // one, and saying otherwise would misname the row the command
            // underneath actually asks about.
            format!(
                "ask about one quantization by name for the parts behind its total ({} is the \
                 smallest this command could size)",
                next.label()
            )
        } else {
            // A skipped row has no total yet, so there are no "parts behind"
            // one to ask for: what naming it buys is the header this run never
            // fetched.
            format!(
                "ask about one quantization by name to have its header read and sized ({} is the \
                 smallest this command did not read)",
                next.label()
            )
        };
        readiness.fix = Some(Fix {
            summary,
            verify: format!("rocm diagnose --model {reference}"),
            ..Fix::default()
        });
    }
    readiness.quantizations = Some(fit);
}

/// "1 quantization" against "3 quantizations", without a stray "(s)".
const fn plural<'a>(count: usize, one: &'a str, many: &'a str) -> &'a str {
    if count == 1 { one } else { many }
}

/// How to name one quantization on the command line, when it can be named at
/// all: the label when the file carries one, else the file name as the listing
/// gives it, and only when that name is one `rocm diagnose --model` would
/// accept. A plan that printed an unquotable name would name a command that
/// does not run.
///
/// The file keeps any sub-directory it came with. `select_gguf_file` in
/// [`crate::gguf_source`] refuses a bare name two directories share ("matches
/// several files; name one exactly, as `owner/repo:dir/file.gguf`"), which is
/// exactly the form the listing already gave, and `is_safe_variant` accepts it.
fn quantization_reference(repository: &str, quant: &QuantFit) -> Option<String> {
    let variant = quant
        .quantization
        .clone()
        .unwrap_or_else(|| quant.file.clone());
    is_safe_variant(&variant).then(|| format!("{repository}:{variant}"))
}

/// The quantization label a GGUF file name carries, if any.
///
/// The last `-` or `.` separated segment that is shaped like one, because the
/// label is conventionally last (`qwen2.5-7b-instruct-q4_k_m.gguf`) while an
/// earlier segment can look like one by accident. `None` for a name that
/// carries none, so a row shows the file name rather than a guess.
#[must_use]
pub fn quantization_label(name: &str) -> Option<String> {
    let file = name.rsplit('/').next()?;
    let stem = file.get(..file.len().checked_sub(".gguf".len())?)?;
    stem.split(['-', '.'])
        .rfind(|segment| looks_like_quantization(segment))
        .map(str::to_owned)
}

/// Whether one name segment is shaped like a GGUF quantization label.
///
/// `Q` (optionally after `I` or `T`) then one or two digits then an optional
/// `_`-joined tail, or a plain float width. The digit requirement is what keeps
/// `Qwen2` out: a model family whose name starts with `Q` would otherwise be
/// printed as this file's quantization.
fn looks_like_quantization(segment: &str) -> bool {
    let upper = segment.to_ascii_uppercase();
    if matches!(upper.as_str(), "F16" | "F32" | "BF16") {
        return true;
    }
    let Some(rest) = upper
        .strip_prefix("IQ")
        .or_else(|| upper.strip_prefix("TQ"))
        .or_else(|| upper.strip_prefix('Q'))
    else {
        return false;
    };
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    let tail = &rest[digits..];
    (1..=2).contains(&digits)
        && (tail.is_empty() || tail.starts_with('_'))
        && tail.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A file size as the rows show it.
fn file_size(bytes: Option<u64>) -> String {
    bytes.map_or_else(
        || "size unknown".to_owned(),
        |size| format_gib(size as f64 / GIB),
    )
}

/// Why a quantization with figures got no verdict, short enough to sit on a
/// row. The reasons that are facts about the host repeat on every row of the
/// table, so each is stated in a few words; `apply_repository_fit` says the
/// whole of it once, in the evidence above the table.
const fn uncompared(estimate: &ContextEstimate) -> &'static str {
    match estimate.cannot_estimate_reason {
        Some(CannotEstimateReason::NoGpu) => "no GPU is visible to ROCm",
        Some(CannotEstimateReason::AcceleratorMemoryUnknown) => {
            "this host's GPU memory could not be read"
        }
        Some(CannotEstimateReason::UnifiedMemoryUnreadable) => {
            "this host's shared memory pool could not be read"
        }
        Some(CannotEstimateReason::UnmeasuredLayout | CannotEstimateReason::MissingMetadata) => {
            "this model's layout is not one the formula measures, so the figure can be too low"
        }
        _ => "nothing was compared",
    }
}

/// What one row says about its quantization.
fn verdict(quant: &QuantFit) -> String {
    match &quant.outcome {
        QuantFitOutcome::Estimated(estimate) => {
            match (estimate.outcome, shown_total_need(estimate)) {
                (EstimateOutcome::Fits, Some(need)) => format!("fits: about {need} needed"),
                (EstimateOutcome::DoesNotFit, Some(need)) => {
                    format!("does not fit: about {need} needed")
                }
                // Figures but no verdict: the need is still the useful half, so it
                // leads and the reason follows it.
                (EstimateOutcome::CannotEstimate, Some(need)) => {
                    format!(
                        "about {need} needed, not compared: {}",
                        uncompared(estimate)
                    )
                }
                // No figures at all: only what this file is says anything.
                (_, None) => format!(
                    "not estimated: {}",
                    estimate
                        .detail
                        .as_deref()
                        .unwrap_or("the figures could not be worked out from this header")
                ),
            }
        }
        QuantFitOutcome::NotEstimated { detail, .. } => format!("not estimated: {detail}"),
    }
}

/// The per-quantization table, in the report's own voice: a heading naming what
/// every row was sized for, then one row per quantization, smallest first.
///
/// The first line is the heading and the rest are its rows; the caller indents
/// them as it indents a plan's commands.
#[must_use]
pub fn repository_fit_lines(fit: &RepositoryFit) -> Vec<String> {
    let mut lines = vec![format!(
        "quantizations of {}, smallest first, at {}:",
        fit.repository,
        tokens(fit.context_size)
    )];
    let label_width = fit
        .quantizations
        .iter()
        .map(|quant| quant.label().chars().count())
        .max()
        .unwrap_or(0);
    let sizes: Vec<String> = fit
        .quantizations
        .iter()
        .map(|q| file_size(q.size_bytes))
        .collect();
    let size_width = sizes
        .iter()
        .map(|size| size.chars().count())
        .max()
        .unwrap_or(0);
    for (quant, size) in fit.quantizations.iter().zip(&sizes) {
        lines.push(format!(
            "{:<label_width$}  {:>size_width$}  {}",
            quant.label(),
            size,
            verdict(quant)
        ));
    }
    lines
}

/// The repository-level answer, driven here rather than through the hub.
///
/// What these cover: each quantization sized from its own file's length; a row
/// the shared budget or the per-command cap never reached reported as not
/// estimated **with its reason**, rather than left out or guessed at; the rows
/// rendered smallest first with the label read off the file name (and a family
/// name beginning with `Q` not mistaken for a quantization label); a repository
/// whose only GGUFs are projectors; a listing that could not be read; a host
/// none of the quantizations fits; and the guard that leaves every reference
/// naming one file alone.
///
/// The hub-reading half -- which files are offered, projectors dropped, the
/// shards of a split model collapsed to the first, one header per quantization
/// and none for the projector, and the cap and the budget each stopping the
/// requests, asserted on the stand-in server's own request log rather than on
/// the wording -- belongs to `gguf_source.rs` and is tested there. So does
/// `apps/rocm/tests/diagnose_model_sends_no_token.rs`, which is about what the
/// hub reads carry rather than about this type.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::parse_gguf_header;
    use crate::gguf::test_builder::llama_like;
    use crate::gguf_source::{LiveGgufSource, QuantProbe};
    use crate::model_readiness::AcceleratorMemory;
    use std::io::{Cursor, Read as _, Write as _};
    use std::net::TcpListener;
    use std::thread;

    fn host(gpu_gib: f64) -> HostFacts {
        HostFacts {
            accelerator_memory: AcceleratorMemory::Dedicated(gpu_gib),
            system_ram_gib: Some(64.0),
        }
    }

    /// A host whose memory is not a figure at all: one whose GPU memory could
    /// not be read, and one with no GPU. Every quantization is still sized
    /// against it, and none of them is compared with it.
    fn host_without_memory(accelerator_memory: AcceleratorMemory) -> HostFacts {
        HostFacts {
            accelerator_memory,
            system_ram_gib: Some(64.0),
        }
    }

    fn request() -> FitRequest {
        FitRequest {
            context_size: 4096,
            context_size_defaulted: true,
            kv_cache_type: KvCacheType::F16,
        }
    }

    fn read(name: &str, size: u64) -> QuantProbe {
        let header = parse_gguf_header(&mut Cursor::new(llama_like(10).file(0))).unwrap();
        QuantProbe {
            file: name.to_owned(),
            size: Some(header.data_offset + size),
            outcome: QuantProbeOutcome::Read(Box::new(header)),
        }
    }

    /// One shard of a split model: the header is read and parsed, and
    /// `estimate_fit` then declines to size it because the weights are spread
    /// over files this one does not name. Read, and still no figures -- the
    /// shape that must not be reported as unread, and must not be offered the
    /// "name it on its own" remedy.
    fn read_shard(name: &str, size: u64) -> QuantProbe {
        let header = parse_gguf_header(&mut Cursor::new(
            llama_like(10).u32("split.count", 3).file(0),
        ))
        .unwrap();
        QuantProbe {
            file: name.to_owned(),
            size: Some(header.data_offset + size),
            outcome: QuantProbeOutcome::Read(Box::new(header)),
        }
    }

    /// The same file as [`read`], declared a mixture-of-experts model: the
    /// figures are worked out and the host's memory is read, and `estimate_fit`
    /// then withholds the verdict because the compute buffer was not measured
    /// for experts. Both figures present, no verdict -- the shape
    /// [`RepositoryFit::compared`] must not count.
    fn read_unjudgeable(name: &str, size: u64) -> QuantProbe {
        let header = parse_gguf_header(&mut Cursor::new(
            llama_like(10).u32("llama.expert_count", 4).file(0),
        ))
        .unwrap();
        assert!(header.moe, "premise: the fixture has to be a MoE header");
        QuantProbe {
            file: name.to_owned(),
            size: Some(header.data_offset + size),
            outcome: QuantProbeOutcome::Read(Box::new(header)),
        }
    }

    /// A "not in the catalog" answer about `model_ref`, as the readiness check
    /// reaches one.
    fn not_curated(model_ref: &str) -> ModelReadiness {
        let readiness = crate::model_readiness::assess_model_readiness(
            model_ref,
            &crate::model_readiness::ModelCatalogSource::Available(
                &crate::builtin_model_recipe_registry(),
            ),
            &host(24.0),
            &|_| crate::model_readiness::HostEngineChoice {
                engine: "lemonade".to_owned(),
                source: "test".to_owned(),
                unsupported_here: None,
            },
        );
        assert_eq!(
            readiness.undetermined_reason,
            Some(UndeterminedReason::ModelNotCurated),
            "premise: {model_ref} must be a catalog miss"
        );
        readiness
    }

    fn unread(name: &str, size: u64, reason: NotProbed) -> QuantProbe {
        QuantProbe {
            file: name.to_owned(),
            size: Some(size),
            outcome: QuantProbeOutcome::NotRead {
                reason,
                detail: "the budget ran out".to_owned(),
            },
        }
    }

    /// A source that answers a repository probe from a canned list, and counts
    /// how often each entry point was reached.
    struct FakeRepository {
        probe: std::cell::RefCell<Option<RepositoryProbe>>,
        probes: std::cell::Cell<usize>,
    }

    impl FakeRepository {
        fn new(probe: RepositoryProbe) -> Self {
            Self {
                probe: std::cell::RefCell::new(Some(probe)),
                probes: std::cell::Cell::new(0),
            }
        }
    }

    impl GgufSource for FakeRepository {
        fn open(&self, _reference: &GgufRef) -> anyhow::Result<crate::gguf_source::OpenedGguf> {
            panic!("a repository must never be opened as one file")
        }

        fn probe_quantizations(
            &self,
            _owner: &str,
            _repo: &str,
        ) -> anyhow::Result<RepositoryProbe> {
            self.probes.set(self.probes.get() + 1);
            self.probe
                .borrow_mut()
                .take()
                .ok_or_else(|| anyhow::anyhow!("probed twice"))
        }
    }

    /// The arm as the CLI reaches it: a bare repository is probed and answered
    /// with a row per quantization, and nothing else is.
    #[test]
    fn only_a_bare_repository_is_probed_and_it_is_answered_with_its_quantizations() {
        let probe = RepositoryProbe {
            quants: vec![read("m-Q4_K_M.gguf", 4 << 30)],
            projectors: 0,
        };
        let source = FakeRepository::new(probe);
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &source,
        );
        assert_eq!(source.probes.get(), 1);
        let fit = readiness.quantizations.as_ref().expect("a repository fit");
        assert_eq!(fit.estimated(), 1, "{fit:?}");
        assert!(readiness.route.is_none(), "{:?}", readiness.route);
        assert!(
            readiness.warnings.iter().any(|w| w == ESTIMATE_CAVEAT),
            "{:?}",
            readiness.warnings
        );
        // Every other reference leaves this alone, so it can be called
        // unconditionally beside the one-file estimate.
        for other in ["o/r:Q4_K_M", "models/m.gguf", "not-a-gguf-at-all"] {
            let mut untouched = not_curated(other);
            let before = untouched.clone();
            attach_repository_fit(
                &mut untouched,
                &ContextRequest::default(),
                &host(24.0),
                &FakeRepository::new(RepositoryProbe {
                    quants: Vec::new(),
                    projectors: 0,
                }),
            );
            assert_eq!(untouched, before, "{other}");
        }
    }

    /// A repository whose listing could not be read says so and offers a plan,
    /// rather than rendering an empty table that reads like a complete answer.
    #[test]
    fn a_repository_that_could_not_be_listed_says_so_rather_than_listing_nothing() {
        struct Unreachable;
        impl GgufSource for Unreachable {
            fn open(&self, _reference: &GgufRef) -> anyhow::Result<crate::gguf_source::OpenedGguf> {
                unreachable!()
            }
        }
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &Unreachable,
        );
        assert!(readiness.quantizations.is_none(), "{readiness:?}");
        assert!(
            readiness
                .evidence
                .iter()
                .any(|line| line.contains("could not be listed, so none of its quantizations")),
            "{:?}",
            readiness.evidence
        );
        assert_eq!(
            readiness.fix.as_ref().map(|fix| fix.verify.clone()),
            Some("rocm diagnose --model o/r".to_owned())
        );
    }

    /// Each quantization is sized from its own file's size, so two rows of one
    /// repository carry different weights -- which is the whole reason a header
    /// is read per file rather than one being scaled by the listing's sizes.
    #[test]
    fn each_quantization_is_sized_from_its_own_file() {
        let probe = RepositoryProbe {
            quants: vec![read("m-Q4_K_M.gguf", 4 << 30), read("m-Q8_0.gguf", 8 << 30)],
            projectors: 0,
        };
        let fit = repository_fit("o/r", probe, &request(), &host(24.0));
        let weights: Vec<u64> = fit
            .quantizations
            .iter()
            .map(|quant| match &quant.outcome {
                QuantFitOutcome::Estimated(estimate) => estimate.weights_bytes.unwrap(),
                QuantFitOutcome::NotEstimated { .. } => panic!("{quant:?} was not estimated"),
            })
            .collect();
        assert_eq!(weights.len(), 2, "{fit:?}");
        assert!(
            weights[1] > weights[0] + (3 << 30),
            "the larger file must carry the larger weights: {weights:?}"
        );
        assert_eq!(fit.quantizations[0].quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(fit.quantizations[1].quantization.as_deref(), Some("Q8_0"));
    }

    /// A quantization the budget cut off is a row saying so, not a missing row
    /// and not a figure derived from a neighbour's header.
    #[test]
    fn a_quantization_past_the_budget_is_reported_as_not_estimated() {
        let probe = RepositoryProbe {
            quants: vec![
                read("m-Q4_K_M.gguf", 4 << 30),
                unread("m-Q8_0.gguf", 8 << 30, NotProbed::BudgetSpent),
            ],
            projectors: 0,
        };
        let fit = repository_fit("o/r", probe, &request(), &host(24.0));
        assert_eq!(fit.quantizations.len(), 2, "{fit:?}");
        assert_eq!(fit.estimated(), 1, "{fit:?}");
        assert!(matches!(
            fit.quantizations[1].outcome,
            QuantFitOutcome::NotEstimated {
                reason: NotEstimatedReason::BudgetSpent,
                ..
            }
        ));
        let rendered = repository_fit_lines(&fit).join("\n");
        assert!(
            rendered.contains("Q8_0") && rendered.contains("not estimated: the budget ran out"),
            "{rendered}"
        );
        // The unanswered row carries no total of its own.
        assert!(
            !rendered.lines().last().unwrap().contains("needed"),
            "{rendered}"
        );
    }

    /// The rows read smallest-first and say which fit, so the one a modest host
    /// can run is at the top.
    #[test]
    fn the_rows_are_smallest_first_and_name_the_quantization_and_its_size() {
        let probe = RepositoryProbe {
            quants: vec![read("m-Q4_K_M.gguf", 4 << 30), read("m-F16.gguf", 60 << 30)],
            projectors: 0,
        };
        let fit = repository_fit("o/r", probe, &request(), &host(24.0));
        let lines = repository_fit_lines(&fit);
        assert!(lines[0].starts_with("quantizations of o/r, smallest first, at 4096 tokens:"));
        assert!(lines[1].starts_with("Q4_K_M"), "{lines:?}");
        assert!(
            lines[1].contains("GiB") && lines[1].contains("fits: about"),
            "{lines:?}"
        );
        assert!(lines[2].starts_with("F16  "), "{lines:?}");
        assert!(lines[2].contains("does not fit: about"), "{lines:?}");
        assert_eq!(fit.fitting(), 1, "{fit:?}");
    }

    /// A label is only read off a name that carries one; a family name that
    /// starts with `Q` is not mistaken for a quantization.
    #[test]
    fn a_quantization_label_is_read_only_where_the_name_carries_one() {
        for (name, label) in [
            ("qwen2.5-7b-instruct-q4_k_m.gguf", Some("q4_k_m")),
            ("dir/Model.IQ4_XS.gguf", Some("IQ4_XS")),
            ("m-Q4_0_4_4.gguf", Some("Q4_0_4_4")),
            ("m-f16.gguf", Some("f16")),
            ("Qwen2-7B.gguf", None),
            ("model.gguf", None),
        ] {
            assert_eq!(quantization_label(name).as_deref(), label, "{name}");
        }
    }

    /// A repository whose every GGUF is a projector reads as that, not as an
    /// empty answer that could be mistaken for a complete one.
    #[test]
    fn a_repository_with_no_language_model_says_so_rather_than_listing_nothing() {
        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: Vec::new(),
                projectors: 2,
            },
            &request(),
            &host(24.0),
        );
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        assert!(
            readiness
                .evidence
                .iter()
                .any(|line| line.contains("is a multimodal projector (mmproj)")),
            "{:?}",
            readiness.evidence
        );
        assert!(readiness.fix.is_none(), "{:?}", readiness.fix);
    }

    /// A row that cannot be named on a command line costs the plan, and does
    /// not cost the table.
    ///
    /// `quantization_reference` returns `None` for a label or file name
    /// `rocm diagnose --model` would not accept, and the plan is then omitted
    /// rather than written with that name in it: a step whose command does not
    /// run is worse than no step. That decision had no test -- no fixture in
    /// any of the three GGUF files put an unnameable row in the position the
    /// plan is built from -- so a change that printed the name anyway, or that
    /// quietly fell back to a different row, would have passed the suite.
    ///
    /// Falling back is the wrong repair and is asserted against as well: every
    /// wording the plan has names *which* quantization it is about ("the
    /// largest that fits", "the smallest this command could size"), so a plan
    /// pointing at a different row than the one the sentence describes would
    /// be a false statement rather than a lesser answer.
    #[test]
    fn a_quantization_that_cannot_be_named_on_a_command_line_gets_no_plan() {
        // Spaces: `is_safe_variant` refuses the file name, and
        // `quantization_label` finds no label in it, so there is no other name
        // to fall back on. The premise is asserted rather than assumed,
        // because a later loosening of either rule would otherwise turn this
        // test into one that exercises the ordinary path and still passes.
        const UNNAMEABLE: &str = "m Q4 K M.gguf";
        assert_eq!(quantization_label(UNNAMEABLE), None, "premise");
        assert!(!crate::gguf_source::is_safe_variant(UNNAMEABLE), "premise");

        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: vec![read(UNNAMEABLE, 4 << 30)],
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        let row = &fit.quantizations[0];
        assert!(
            row.fits(),
            "premise: this row is the one the plan would otherwise be built from: {row:?}"
        );

        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        assert!(
            readiness.fix.is_none(),
            "no name this command accepts, so no command may be printed: {:?}",
            readiness.fix
        );

        // The row itself is still reported. Dropping the plan must not drop
        // the answer the user actually asked for.
        let quantizations = readiness
            .quantizations
            .as_ref()
            .expect("the table is still the answer");
        assert_eq!(quantizations.quantizations.len(), 1);
        assert_eq!(quantizations.fitting(), 1);

        // And a repository where the unnameable row is the one that fits, with
        // a nameable row beside it that does not, still offers nothing: the
        // plan names the row its own sentence describes or it is not written.
        let mixed = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: vec![read(UNNAMEABLE, 4 << 30), read("m-F16.gguf", 60 << 30)],
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        assert!(
            mixed.quantizations.iter().filter(|q| q.fits()).count() == 1
                && !mixed.quantizations[1].fits(),
            "premise: only the unnameable row fits: {mixed:?}"
        );
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, mixed);
        assert!(
            readiness.fix.is_none(),
            "the plan must not silently point at a row its own wording does not describe: {:?}",
            readiness.fix
        );
    }

    /// The sibling of the case above, and the likelier one in practice: an
    /// ordinary Hugging Face repository that publishes no GGUF at all, named
    /// with `--model owner/repo` by someone who expected it to hold one.
    ///
    /// Zero quantizations *and* zero projectors takes the other arm of the same
    /// branch, and it has to say which kind of nothing it found -- "no GGUF
    /// file" and "only projectors" send the user somewhere different. Asserts
    /// the projector sentence is absent as well as the right one present,
    /// because the two arms differ by one predicate and a mix-up passes any
    /// test that checks only for a non-empty answer.
    #[test]
    fn a_repository_with_no_gguf_file_at_all_says_that_rather_than_naming_projectors() {
        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: Vec::new(),
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        let evidence = readiness.evidence.join("\n");
        assert!(
            evidence.contains("`o/r` holds no GGUF file, so there is nothing to size"),
            "a repository with no GGUF has to say so in as many words: {evidence}"
        );
        assert!(
            !evidence.contains("multimodal projector (mmproj)"),
            "there is no projector here, so the projector sentence may not be the one given: \
             {evidence}"
        );
        assert!(
            readiness.fix.is_none(),
            "there is no quantization to name, so no step may be offered: {:?}",
            readiness.fix
        );
    }

    /// Both kinds of empty repository leave `quantizations` as
    /// `Some(RepositoryFit)` with no rows in it, so the plain-text report has
    /// to decide for itself whether to draw the table.
    ///
    /// `repository_fit_lines` pushes the `quantizations of ...` heading before
    /// it has looked at a single row, so the only thing standing between a
    /// GGUF-less repository and a heading printed over nothing is
    /// `render_model_readiness_text`'s `!fit.quantizations.is_empty()`. The
    /// `--json` scenarios cover these two states at the evidence level and the
    /// e2e ones ask for machine-readable output, so neither reaches the text
    /// renderer -- this is the only test that fails if that guard is dropped.
    #[test]
    fn an_empty_repository_prints_no_quantization_heading_in_the_text_report() {
        for projectors in [0, 2] {
            let fit = repository_fit(
                "o/r",
                RepositoryProbe {
                    quants: Vec::new(),
                    projectors,
                },
                &request(),
                &host(24.0),
            );
            let mut readiness = not_curated("o/r");
            apply_repository_fit(&mut readiness, fit);
            assert!(
                readiness
                    .quantizations
                    .as_ref()
                    .is_some_and(|fit| fit.quantizations.is_empty()),
                "premise: the fit is attached and holds no rows (projectors={projectors})"
            );
            let text = crate::model_readiness::render_model_readiness_text(&readiness);
            assert!(
                !text.contains("quantizations of o/r"),
                "a repository with nothing to size may not head an empty table \
                 (projectors={projectors}): {text}"
            );
            assert!(
                !text.contains("smallest first"),
                "the heading may not appear in any wording (projectors={projectors}): {text}"
            );
        }
    }

    /// A repository answer's caveats are labelled `note:`, never `recipe
    /// note:`, for the same reason a single estimate's are: no recipe was read.
    ///
    /// The label is chosen by `estimate.is_some() || quantizations.is_some()`
    /// in `render_model_readiness_text`, and only the first half had an
    /// assertion. A repository answer leaves `estimate` as `None` -- the
    /// figures are on the rows -- so it is exactly the case the second half was
    /// added for, and the case that would silently start crediting a recipe
    /// that was never consulted if that half were dropped.
    #[test]
    fn a_repository_answers_caveats_are_labelled_as_the_figures_not_as_a_recipes() {
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &FakeRepository::new(RepositoryProbe {
                quants: vec![read("m-Q4_K_M.gguf", 4 << 30)],
                projectors: 0,
            }),
        );
        assert!(
            readiness.estimate.is_none() && readiness.quantizations.is_some(),
            "premise: a repository answer carries rows and no single-file estimate"
        );
        assert!(
            !readiness.warnings.is_empty(),
            "premise: there has to be a warning for the label to be put on"
        );
        let text = crate::model_readiness::render_model_readiness_text(&readiness);
        assert!(
            text.lines()
                .any(|line| line.starts_with("   note: these are estimates")),
            "a repository's caveat is about its figures: {text}"
        );
        assert!(
            !text.contains("recipe note"),
            "no recipe was read for a bare repository, so none may be credited: {text}"
        );
    }

    /// A host that can hold none of them is told so in as many words: a table
    /// of "does not fit" rows with no summary reads like a list to pick from.
    #[test]
    fn a_repository_where_nothing_fits_says_so_and_still_names_a_next_step() {
        let probe = RepositoryProbe {
            quants: vec![read("m-Q4_K_M.gguf", 40 << 30)],
            projectors: 0,
        };
        let fit = repository_fit("o/r", probe, &request(), &host(8.0));
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        assert!(
            readiness
                .evidence
                .iter()
                .any(|line| line.contains("no quantization that was compared fits")),
            "{:?}",
            readiness.evidence
        );
        assert_eq!(
            readiness.fix.as_ref().map(|fix| fix.verify.clone()),
            Some("rocm diagnose --model o/r:Q4_K_M".to_owned()),
            "{:?}",
            readiness.fix
        );
    }

    /// The plan names the largest quantization that fits, so the user keeps the
    /// most quality their host can hold -- not the first row that happened to
    /// pass, which on a capable machine is the one with the least quality in
    /// the repository.
    #[test]
    fn the_plan_names_the_largest_quantization_that_fits_not_the_smallest() {
        let three = || {
            vec![
                read("m-Q4_K_M.gguf", 4 << 30),
                read("m-Q6_K.gguf", 8 << 30),
                read("m-F16.gguf", 60 << 30),
            ]
        };
        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: three(),
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        assert_eq!(
            fit.fitting(),
            2,
            "premise: two of the three have to fit, or there is no larger one to prefer: {fit:?}"
        );
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        let plan = readiness.fix.as_ref().expect("a plan");
        assert_eq!(plan.verify, "rocm diagnose --model o/r:Q6_K", "{plan:?}");
        assert!(
            plan.summary.contains("Q6_K is the largest that fits"),
            "{}",
            plan.summary
        );
        // With a row that was never read, "the largest that fits" would be a
        // claim about a file this command never looked at, so the plan narrows
        // it to the ones it did read.
        let mut quants = three();
        quants.push(unread("m-Q8_0.gguf", 9 << 30, NotProbed::BudgetSpent));
        let partial = repository_fit(
            "o/r",
            RepositoryProbe {
                quants,
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, partial);
        let plan = readiness.fix.as_ref().expect("a plan");
        assert_eq!(plan.verify, "rocm diagnose --model o/r:Q6_K", "{plan:?}");
        assert!(
            plan.summary
                .contains("Q6_K is the largest of those read that fits"),
            "{}",
            plan.summary
        );

        // The other way a row can carry no size: read, and unsizeable. A shard
        // was looked at, so "of those read" is not about the reading -- it is
        // about the sizing, which is what `len() > estimated()` asks. Covered
        // here beside a fitting row, because the two apart never exercise a
        // plan that has both a maximum to name and a row it cannot rank.
        let mut quants = three();
        quants.push(read_shard("m-Q8_0-00001-of-00003.gguf", 9 << 30));
        let with_shard = repository_fit(
            "o/r",
            RepositoryProbe {
                quants,
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        assert_eq!(
            (with_shard.read(), with_shard.estimated()),
            (4, 3),
            "premise: the shard has to be read and unsized: {with_shard:?}"
        );
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, with_shard);
        let plan = readiness.fix.as_ref().expect("a plan");
        assert_eq!(plan.verify, "rocm diagnose --model o/r:Q6_K", "{plan:?}");
        assert!(
            plan.summary
                .contains("Q6_K is the largest of those read that fits"),
            "a shard is a row with no size, so the maximum is still only over \
             what was sized: {}",
            plan.summary
        );
    }

    /// A host whose memory is not a figure gets every quantization's need and
    /// no verdict, and is told that once, in the host's own terms. "0 of 14
    /// fit" would read as a firm no about a comparison that never happened.
    #[test]
    fn a_host_whose_memory_was_not_read_is_told_that_nothing_was_compared() {
        for (memory, because) in [
            (
                AcceleratorMemory::Unknown,
                "this host's GPU memory could not be read",
            ),
            (AcceleratorMemory::None, "no GPU is visible to ROCm"),
        ] {
            let fit = repository_fit(
                "o/r",
                RepositoryProbe {
                    quants: vec![read("m-Q4_K_M.gguf", 4 << 30), read("m-F16.gguf", 60 << 30)],
                    projectors: 0,
                },
                &request(),
                &host_without_memory(memory),
            );
            assert_eq!(fit.estimated(), 2, "{memory:?}: {fit:?}");
            assert_eq!(fit.compared(), 0, "{memory:?}: {fit:?}");
            let mut readiness = not_curated("o/r");
            apply_repository_fit(&mut readiness, fit);
            assert!(
                readiness.evidence.iter().any(|line| line.contains(&format!(
                    "none of them was compared with this host: {because}"
                ))),
                "{memory:?}: {:?}",
                readiness.evidence
            );
            // ...and never the sentence for a comparison that did happen.
            assert!(
                !readiness
                    .evidence
                    .iter()
                    .any(|line| line.contains("no quantization that was compared fits")),
                "{memory:?}: {:?}",
                readiness.evidence
            );
            let rows =
                repository_fit_lines(readiness.quantizations.as_ref().expect("a fit")).join("\n");
            assert!(
                rows.contains(&format!("not compared: {because}")),
                "{memory:?}: {rows}"
            );
        }
    }

    /// A shard is read and still has no figures, and the evidence has to say
    /// both halves of that.
    ///
    /// Counting the sized rows as "headers read" called the shard unread, and
    /// then offered it the remedy for a row nobody had looked at -- `naming one
    /// as owner/repo:QUANT sizes it on its own`, which on a shard produces the
    /// same refusal a second time. The README documents a shard as the file
    /// this estimate cannot size, so the loop was guaranteed.
    #[test]
    fn a_shard_is_reported_as_read_and_unsizeable_rather_than_unread() {
        let source = FakeRepository::new(RepositoryProbe {
            quants: vec![
                read("m-Q4_K_M.gguf", 4 << 30),
                read_shard("m-Q8_0-00001-of-00003.gguf", 8 << 30),
            ],
            projectors: 0,
        });
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &source,
        );
        let fit = readiness.quantizations.as_ref().expect("a repository fit");
        let shard = &fit.quantizations[1];
        assert_eq!(
            shard
                .estimate()
                .map(|estimate| (estimate.total_bytes, estimate.cannot_estimate_reason)),
            Some((None, Some(CannotEstimateReason::SplitFile))),
            "premise: the second row has to be read and unsizeable: {fit:?}"
        );
        assert_eq!(fit.read(), 2, "both headers were read: {fit:?}");
        assert_eq!(fit.estimated(), 1, "only one of them sized: {fit:?}");

        let evidence = readiness.evidence.join("\n");
        assert!(
            evidence.contains("2 had GGUF headers read and 1 could be sized from it"),
            "the count of headers read must not be the count that sized: {evidence}"
        );
        assert!(
            evidence.contains("1 of the 2 was read but could not be sized"),
            "the shard has to be named as read: {evidence}"
        );
        assert!(
            !evidence.contains("was not read"),
            "nothing here went unread, so no row may be offered that remedy: {evidence}"
        );
        assert!(
            !evidence.contains("`o/r:QUANT` reads and sizes it on its own"),
            "naming a shard on its own repeats the same refusal: {evidence}"
        );
    }

    /// A quantization the hub refused is told apart from one this command
    /// skipped, because only the second has the remedy.
    ///
    /// `unread = total - read` lumped all three no-figure reasons together and
    /// handed the whole bucket one sentence: name it and "it reads and sizes it
    /// on its own". That is true past the cap or the budget -- naming one asks
    /// for the header this run skipped, on a fresh budget and outside the cap
    /// -- and false for a file that was reached and refused, which goes to the
    /// identical URL and fails identically. The single-quantization gated
    /// repository below is the sharpest form: `unreadable = 1, total = 1`, so
    /// the only sentence printed was the one that cannot work.
    ///
    /// Mutation: fold `unreadable()` back into the skipped sentence -- or count
    /// `HeaderUnreadable` in `skipped()` -- and the remedy assertion goes red.
    #[test]
    fn a_quantization_the_hub_refused_is_not_offered_the_remedy_for_one_that_was_skipped() {
        let gated = QuantProbe {
            file: "m-Q4_K_M.gguf".to_owned(),
            size: Some(4 << 30),
            outcome: QuantProbeOutcome::NotRead {
                reason: NotProbed::Unreadable,
                detail: "the hub answered 403: the repository is gated".to_owned(),
            },
        };
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &FakeRepository::new(RepositoryProbe {
                quants: vec![gated],
                projectors: 0,
            }),
        );
        let fit = readiness.quantizations.as_ref().expect("a repository fit");
        assert_eq!(
            (fit.unreadable(), fit.skipped(), fit.read()),
            (1, 0, 0),
            "premise: one row, reached and refused, nothing skipped: {fit:?}"
        );

        let evidence = readiness.evidence.join("\n");
        assert!(
            evidence.contains("1 of the 1 was reached and could not be read"),
            "a refused row has to be named as reached, not as skipped: {evidence}"
        );
        assert!(
            !evidence.contains("`o/r:QUANT` reads and sizes it on its own"),
            "naming a gated file requests the same URL and fails the same way, so this \
             remedy may not be offered for it: {evidence}"
        );
        assert!(
            !evidence.contains("not read because this command stopped first"),
            "nothing was skipped here: {evidence}"
        );

        // The other side, so the remedy is not merely deleted for everyone: a
        // row the cap really did skip still gets it, in the same sentence slot.
        let mut skipped_only = not_curated("o/r");
        attach_repository_fit(
            &mut skipped_only,
            &ContextRequest::default(),
            &host(24.0),
            &FakeRepository::new(RepositoryProbe {
                quants: vec![
                    read("m-Q2_K.gguf", 2 << 30),
                    unread("m-Q8_0.gguf", 8 << 30, NotProbed::TooManyQuantizations),
                ],
                projectors: 0,
            }),
        );
        let evidence = skipped_only.evidence.join("\n");
        assert!(
            evidence.contains("1 of the 2 was not read because this command stopped first"),
            "a row the cap skipped has to say so: {evidence}"
        );
        assert!(
            evidence.contains("`o/r:QUANT` reads and sizes it on its own"),
            "and it is the row that keeps the remedy: {evidence}"
        );
    }

    /// The same distinction as the test above, one level up: in the *plan*.
    ///
    /// The evidence tells a refused row and a read-but-unsizeable row apart
    /// from a skipped one and says not to name either of the first two again.
    /// The next step underneath used to take `quantizations.first()` whenever
    /// nothing fit, which checks only that the row has a nameable reference --
    /// so a repository whose smallest file is gated got the sentence "naming
    /// one asks for the same file again and gives the same answer" and then a
    /// command naming exactly that file.
    ///
    /// Both fixtures are built so the row that must not be named is the
    /// smallest, which is the only position the old fallback ever chose, and so
    /// that nothing fits -- the only branch that fallback was reached from.
    #[test]
    fn a_next_step_never_names_a_row_whose_own_evidence_says_not_to_ask_again() {
        // (a) The smallest row is one the hub refused outright.
        let mut refused = not_curated("o/r");
        attach_repository_fit(
            &mut refused,
            &ContextRequest::default(),
            &host(24.0),
            &FakeRepository::new(RepositoryProbe {
                quants: vec![
                    unread("m-Q2_K.gguf", 1 << 30, NotProbed::Unreadable),
                    // 40 GiB of weights against a 24 GiB card, so it is sized
                    // and does not fit: the fallback is reached, not skipped.
                    read("m-Q8_0.gguf", 40 << 30),
                ],
                projectors: 0,
            }),
        );
        let fit = refused.quantizations.as_ref().expect("a repository fit");
        assert_eq!(
            (fit.fitting(), fit.unreadable(), fit.skipped()),
            (0, 1, 0),
            "premise: nothing fits, and the smallest row was reached and refused: {fit:?}"
        );
        let fix = refused.fix.as_ref().expect("a next step");
        assert_eq!(
            fix.verify, "rocm diagnose --model o/r:Q8_0",
            "the step has to name the sized row, not the refused one the evidence just said \
             answers identically"
        );
        assert!(
            fix.summary
                .contains("Q8_0 is the smallest this command could size"),
            "and it may not call it the smallest in the repository, which the gated row is: {}",
            fix.summary
        );

        // (b) The smallest row was read and still cannot be sized: one shard of
        // a split model. Same conclusion, different reason, and the reason is
        // the one `unreadable()` does not count -- so a fix that checked only
        // for refusals would still name this row.
        let mut shard_first = not_curated("o/r");
        attach_repository_fit(
            &mut shard_first,
            &ContextRequest::default(),
            &host(24.0),
            &FakeRepository::new(RepositoryProbe {
                quants: vec![
                    read_shard("m-Q2_K.gguf", 1 << 30),
                    read("m-Q8_0.gguf", 40 << 30),
                ],
                projectors: 0,
            }),
        );
        let fit = shard_first
            .quantizations
            .as_ref()
            .expect("a repository fit");
        assert_eq!(
            (fit.fitting(), fit.read(), fit.estimated(), fit.unreadable()),
            (0, 2, 1, 0),
            "premise: both rows were read, only one could be sized, and neither fits: {fit:?}"
        );
        let fix = shard_first.fix.as_ref().expect("a next step");
        assert_eq!(
            fix.verify, "rocm diagnose --model o/r:Q8_0",
            "a shard is read and still unsizeable, so naming it repeats the same answer"
        );
    }

    /// And where there is no row worth naming at all, there is no step at all.
    ///
    /// The counterpart to the test above: it proves the step moves to a better
    /// row, this proves it is withheld rather than moved to a merely different
    /// bad one. Every row here is one the evidence has told the user not to ask
    /// about again, so any `Fix` naming any of them would be the same defect.
    #[test]
    fn a_repository_with_no_row_worth_naming_is_given_no_next_step() {
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &FakeRepository::new(RepositoryProbe {
                quants: vec![
                    unread("m-Q2_K.gguf", 1 << 30, NotProbed::Unreadable),
                    read_shard("m-Q8_0.gguf", 40 << 30),
                ],
                projectors: 0,
            }),
        );
        let fit = readiness.quantizations.as_ref().expect("a repository fit");
        assert_eq!(
            (fit.estimated(), fit.skipped()),
            (0, 0),
            "premise: nothing was sized and nothing was merely skipped: {fit:?}"
        );
        assert!(
            readiness.fix.is_none(),
            "neither row can be answered by naming it, so there is no honest step to give: {:?}",
            readiness.fix
        );
        // The rows still carry their own reasons, so the answer is not empty --
        // withholding the step is not withholding the diagnosis.
        let evidence = readiness.evidence.join("\n");
        assert!(
            evidence.contains("1 of the 2 was reached and could not be read")
                && evidence.contains("1 of the 2 was read but could not be sized"),
            "each row's own reason is what is left to act on: {evidence}"
        );
    }

    /// A row the command never read keeps the "name it" step, because that run
    /// genuinely answers: a fresh budget, outside the cap.
    ///
    /// Without this the fix for the two tests above could be "never name an
    /// unsized row", which would delete a step that works. The wording differs
    /// too, and deliberately: there is no total yet, so there are no parts
    /// behind one to ask for.
    #[test]
    fn a_repository_whose_only_unsized_row_was_skipped_still_names_it() {
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &FakeRepository::new(RepositoryProbe {
                quants: vec![
                    unread("m-Q2_K.gguf", 1 << 30, NotProbed::Unreadable),
                    unread("m-Q6_K.gguf", 6 << 30, NotProbed::TooManyQuantizations),
                ],
                projectors: 0,
            }),
        );
        let fit = readiness.quantizations.as_ref().expect("a repository fit");
        assert_eq!(
            (fit.estimated(), fit.unreadable(), fit.skipped()),
            (0, 1, 1),
            "premise: nothing sized, one refused, one skipped by the cap: {fit:?}"
        );
        let fix = readiness.fix.as_ref().expect("a next step");
        assert_eq!(
            fix.verify, "rocm diagnose --model o/r:Q6_K",
            "the skipped row is the one a second run would actually read"
        );
        assert_eq!(
            fix.summary,
            "ask about one quantization by name to have its header read and sized (Q6_K is the \
             smallest this command did not read)",
            "a skipped row has no total, so the step may not offer the parts behind one"
        );
    }

    /// The "none of them was compared" sentence gives the host's own reason
    /// even when a figureless row sorts above every sized one.
    ///
    /// That sentence carries the whole explanation once, instead of repeating
    /// it on every row, and it reads it off an example row. A split-model
    /// shard is `Estimated` with no total, and `uncompared` has no arm for
    /// `SplitFile`, so taking the first `Estimated` row regardless of figures
    /// fell through to the bare "nothing was compared" -- dropping the one
    /// fact the reader needs, that this host's memory could not be read.
    /// Smallest-first ordering makes a small shard sorting above the sized
    /// rows ordinary rather than contrived.
    ///
    /// Mutation: change the `find_map` to `quant.estimate().map(uncompared)`
    /// and this goes red on the vague fallback. The sibling test above, whose
    /// rows are all sized, stays green under that mutation -- which is why
    /// this case needs its own test rather than an extra assertion there.
    #[test]
    fn the_uncompared_summary_names_the_host_reason_even_when_a_figureless_row_sorts_first() {
        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                // Smallest first, as the probe orders them: the shard leads.
                quants: vec![
                    read_shard("m-Q2_K-00001-of-00003.gguf", 2 << 30),
                    read("m-Q4_K_M.gguf", 4 << 30),
                ],
                projectors: 0,
            },
            &request(),
            &host_without_memory(AcceleratorMemory::Unknown),
        );
        assert_eq!(
            (
                fit.quantizations[0].sized().is_some(),
                fit.quantizations[0].estimate().is_some()
            ),
            (false, true),
            "premise: the first row has to be read, figureless and first: {fit:?}"
        );
        assert_eq!(fit.estimated(), 1, "premise: one sized row: {fit:?}");
        assert_eq!(fit.compared(), 0, "premise: nothing compared: {fit:?}");

        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        let summary = readiness
            .evidence
            .iter()
            .find(|line| line.contains("none of them was compared"))
            .unwrap_or_else(|| panic!("no comparison summary in {:?}", readiness.evidence));
        // The literal the host's own reason produces, written out rather than
        // taken from `uncompared`: reading it from the function under test
        // would match whatever that function returned, including the fallback.
        assert!(
            summary.contains("this host's GPU memory could not be read"),
            "the summary has to give the host's reason, not a shard's absence of one: {summary}"
        );
        assert!(
            !summary.contains("nothing was compared"),
            "the vague fallback means an example row with figures was not found: {summary}"
        );
    }

    /// A row the formula will not judge is not one of those compared.
    ///
    /// A mixture-of-experts quantization is sized and its figures are put
    /// beside this host's memory, and `estimate_fit` then withholds the
    /// verdict: the row itself prints "not compared". Counting it would make
    /// the heading say two quantizations were compared directly above a table
    /// saying one of them was not -- so the two counters are separated here,
    /// and each is pinned to the row text it has to agree with.
    #[test]
    fn a_row_the_formula_will_not_judge_is_not_counted_among_those_compared() {
        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: vec![
                    read("m-Q4_K_M.gguf", 4 << 30),
                    read_unjudgeable("m-Q8_0.gguf", 8 << 30),
                ],
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        let unjudgeable = &fit.quantizations[1];
        assert_eq!(
            unjudgeable
                .sized()
                .map(|estimate| (estimate.outcome, estimate.cannot_estimate_reason)),
            Some((
                EstimateOutcome::CannotEstimate,
                Some(CannotEstimateReason::UnmeasuredLayout)
            )),
            "premise: the second row has to be one with figures and no verdict: {fit:?}"
        );
        assert_eq!(fit.estimated(), 2, "both rows carry figures: {fit:?}");
        assert_eq!(
            fit.compared_with_memory(),
            2,
            "both rows had their total put beside this host's memory: {fit:?}"
        );
        assert_eq!(
            fit.compared(),
            1,
            "only the judged row may be counted as compared: {fit:?}"
        );
        assert_eq!(fit.fitting(), 1, "{fit:?}");
        // The row the count has to agree with, in the words it prints.
        let rows = repository_fit_lines(&fit).join("\n");
        assert!(
            rows.contains(
                "not compared: this model's layout is not one the formula measures, so the \
                 figure can be too low"
            ),
            "{rows}"
        );
        // And the heading above that table, which is where the count is read.
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        let text = crate::model_readiness::render_model_readiness_text(&readiness);
        assert!(
            text.lines().next().is_some_and(|line| line.ends_with(
                "ESTIMATED: 1 of 1 quantizations fit at 4096 tokens (calibrated on one MI300X, \
                 not a tested minimum)"
            )),
            "{text}"
        );
    }

    /// A repository where no header was read carries no estimate caveat: the
    /// caveat qualifies figures, and there are none here to qualify. Each row
    /// keeps the reason it was not read, rather than one standing in for all.
    #[test]
    fn a_repository_with_no_figures_carries_no_estimate_caveat() {
        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: vec![
                    unread("m-Q4_K_M.gguf", 4 << 30, NotProbed::Unreadable),
                    unread("m-Q8_0.gguf", 8 << 30, NotProbed::TooManyQuantizations),
                ],
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        assert_eq!(fit.estimated(), 0, "{fit:?}");
        assert!(
            matches!(
                fit.quantizations[0].outcome,
                QuantFitOutcome::NotEstimated {
                    reason: NotEstimatedReason::HeaderUnreadable,
                    ..
                }
            ),
            "{fit:?}"
        );
        assert!(
            matches!(
                fit.quantizations[1].outcome,
                QuantFitOutcome::NotEstimated {
                    reason: NotEstimatedReason::TooManyQuantizations,
                    ..
                }
            ),
            "{fit:?}"
        );
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        for caveat in [ESTIMATE_CAVEAT, SERVE_CONTEXT_NOTE] {
            assert!(
                !readiness.warnings.iter().any(|warning| warning == caveat),
                "{:?}",
                readiness.warnings
            );
        }
        // Nor the sentence about a comparison, which needs figures too.
        assert!(
            !readiness
                .evidence
                .iter()
                .any(|line| line.contains("none of them was compared")),
            "{:?}",
            readiness.evidence
        );
    }

    /// A file whose name carries no quantization label is named by the whole
    /// path the listing gave, sub-directory and all: the last component alone
    /// is a name two directories can share, which the file selector refuses as
    /// ambiguous, so the plan would print a command that does not run.
    #[test]
    fn a_file_with_no_label_is_named_by_the_whole_path_the_listing_gave() {
        let fit = repository_fit(
            "o/r",
            RepositoryProbe {
                quants: vec![read("dir/model.gguf", 4 << 30)],
                projectors: 0,
            },
            &request(),
            &host(24.0),
        );
        assert_eq!(fit.quantizations[0].quantization, None, "{fit:?}");
        let mut readiness = not_curated("o/r");
        apply_repository_fit(&mut readiness, fit);
        assert_eq!(
            readiness.fix.as_ref().map(|fix| fix.verify.clone()),
            Some("rocm diagnose --model o/r:dir/model.gguf".to_owned()),
            "{:?}",
            readiness.fix
        );
        // And that command names the same file back.
        assert_eq!(
            parse_gguf_ref("o/r:dir/model.gguf"),
            Some(GgufRef::Hub {
                owner: "o".to_owned(),
                repo: "r".to_owned(),
                variant: Some("dir/model.gguf".to_owned()),
            })
        );
    }

    /// A hub on loopback that publishes two quantizations: one the listing gave
    /// no size for, whose `HEAD` says how large it is, and one whose bytes come
    /// back `403`. Both are answers only a real read produces, which is why
    /// this serves HTTP rather than canning a probe.
    fn fake_repository_hub(header: Vec<u8>, size: u64) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let base = format!("http://{}", listener.local_addr().expect("an address"));
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut request = Vec::new();
                let mut byte = [0_u8; 1];
                while !request.ends_with(b"\r\n\r\n") {
                    if stream.read(&mut byte).unwrap_or(0) == 0 {
                        break;
                    }
                    request.push(byte[0]);
                }
                let text = String::from_utf8_lossy(&request).into_owned();
                let method = text.split_whitespace().next().unwrap_or("").to_owned();
                let path = text.split_whitespace().nth(1).unwrap_or("").to_owned();
                let range = text
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("Range: bytes=")
                            .or_else(|| line.strip_prefix("range: bytes="))
                    })
                    .map(str::to_owned);
                if path.starts_with("/api/models/o/r") {
                    // `gated-Q4_K_M.gguf` carries a size, so it sorts first and
                    // is read without a `HEAD`; `unsized-Q8_0.gguf` carries
                    // none, which sorts it last.
                    let body = format!(
                        r#"{{"siblings":[{{"rfilename":"gated-Q4_K_M.gguf","size":{size}}},{{"rfilename":"unsized-Q8_0.gguf"}}]}}"#
                    );
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                } else if path.contains("gated-Q4_K_M.gguf") {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                } else if method == "HEAD" {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n"
                    );
                } else if let Some(range) = range {
                    let (start, end) = range.split_once('-').expect("a byte range");
                    let (start, end): (u64, u64) = (
                        start.parse().expect("a start"),
                        end.parse().expect("an end"),
                    );
                    let body: Vec<u8> = (start..=end)
                        .map(|at| header.get(at as usize).copied().unwrap_or(0))
                        .collect();
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{size}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(&body);
                } else {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                }
            }
        });
        base
    }

    /// The read behind the table, against a hub: a file the listing left a size
    /// off is sized from its own `HEAD` rather than dropped, and a file that
    /// came back `403` is reported as unreadable -- which is a different answer
    /// from the shared budget running out, because the budget would mean every
    /// later file failed too and naming this one again would not help.
    #[test]
    fn a_file_with_no_listed_size_is_sized_by_head_and_an_unreadable_one_is_not_the_budget() {
        let size = 4_u64 << 30;
        let base = fake_repository_hub(llama_like(10).header_bytes(), size);
        let probe = LiveGgufSource::with_hub(&base)
            .probe_quantizations("o", "r")
            .expect("the listing is readable");
        assert_eq!(probe.quants.len(), 2, "{probe:?}");
        assert_eq!(probe.quants[1].file, "unsized-Q8_0.gguf", "{probe:?}");
        assert_eq!(
            probe.quants[1].size,
            Some(size),
            "the size a HEAD reported has to be the one the row is sized against: {probe:?}"
        );
        assert!(
            matches!(probe.quants[1].outcome, QuantProbeOutcome::Read(_)),
            "{probe:?}"
        );
        assert!(
            matches!(
                &probe.quants[0].outcome,
                QuantProbeOutcome::NotRead {
                    reason: NotProbed::Unreadable,
                    detail,
                } if detail.contains("gated or private")
            ),
            "a file that could not be read is unreadable, never the budget: {probe:?}"
        );
        let fit = repository_fit("o/r", probe, &request(), &host(24.0));
        assert_eq!(fit.estimated(), 1, "{fit:?}");
        assert!(
            matches!(
                fit.quantizations[0].outcome,
                QuantFitOutcome::NotEstimated {
                    reason: NotEstimatedReason::HeaderUnreadable,
                    ..
                }
            ),
            "{fit:?}"
        );
        let rendered = repository_fit_lines(&fit).join("\n");
        assert!(
            !rendered.contains("ran out before this file's header was reached"),
            "{rendered}"
        );
    }

    /// An APU is told its pool is shared with the operating system, here as on
    /// every other surface that compares a figure against it.
    ///
    /// The single-file path (`gguf_fit::evidence_lines`) and the curated path
    /// (`model_readiness`) both disclose this, and this path did not: its rows
    /// printed a bare "fits: about N needed" and nothing anywhere said the
    /// figure behind that verdict is a ceiling shared with the OS rather than
    /// dedicated VRAM. An APU user asking about a bare repository is the
    /// audience this whole path was built for, so it was the worst surface to
    /// omit it from.
    ///
    /// Mutation: delete the `available_is_shared_pool` arm's evidence push in
    /// `apply_repository_fit` and the shared-pool assertions go red; swap the
    /// two arms and the "not dedicated VRAM" assertion goes red.
    #[test]
    fn a_shared_pool_is_disclosed_by_the_repository_answer_too() {
        let source = FakeRepository::new(RepositoryProbe {
            quants: vec![read("m-Q4_K_M.gguf", 4 << 30)],
            projectors: 0,
        });
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &HostFacts {
                accelerator_memory: AcceleratorMemory::Unified {
                    gtt_total_gib: 24.0,
                },
                system_ram_gib: Some(64.0),
            },
            &source,
        );
        let fit = readiness.quantizations.as_ref().expect("a repository fit");
        assert_eq!(
            fit.compared(),
            1,
            "premise: the row has to have been compared with the pool: {fit:?}"
        );

        let evidence = readiness.evidence.join("\n");
        assert!(
            evidence.contains("integrated GPU"),
            "the answer has to name the figure as an integrated GPU's: {evidence}"
        );
        assert!(
            evidence.contains("shares with the operating system"),
            "and has to say the pool is shared with the OS: {evidence}"
        );
        assert!(
            !evidence.contains("dedicated VRAM"),
            "an APU's pool is the one thing it must not be called: {evidence}"
        );
    }

    /// A discrete card gets the dedicated-VRAM wording instead, so the sentence
    /// above is a disclosure rather than a constant.
    ///
    /// Without this the shared-pool test passes on an implementation that
    /// prints the shared-pool sentence for every host, which would be a worse
    /// bug than the one it fixes.
    #[test]
    fn a_discrete_card_is_not_told_its_vram_is_shared() {
        let source = FakeRepository::new(RepositoryProbe {
            quants: vec![read("m-Q4_K_M.gguf", 4 << 30)],
            projectors: 0,
        });
        let mut readiness = not_curated("o/r");
        attach_repository_fit(
            &mut readiness,
            &ContextRequest::default(),
            &host(24.0),
            &source,
        );
        let evidence = readiness.evidence.join("\n");
        assert!(
            evidence.contains("dedicated VRAM"),
            "a discrete card's figure is dedicated VRAM: {evidence}"
        );
        assert!(
            !evidence.contains("shares with the operating system"),
            "and is not shared with the OS: {evidence}"
        );
    }

    /// Where nothing reached a verdict there is no memory sentence, because the
    /// sentence claims every verdict above was measured against that figure and
    /// there are none.
    ///
    /// Two ways to get there, and they fail differently -- which is why both
    /// are here. The first is a host whose pool could not be read: there is no
    /// figure to print, and the `available_gib` guard stops it. The second is
    /// the one that actually pins the `compared_with_memory` filter: a host
    /// whose memory reads perfectly well, whose only sized row is a split
    /// shard carrying no total. A figure exists, so the `available_gib` guard
    /// passes; nothing was compared against it, so the sentence would be false.
    ///
    /// Mutation: dropping the `compared_with_memory` filter leaves the first
    /// half green -- the shard half is what goes red, and the first half alone
    /// would have let that mutation through.
    #[test]
    fn a_host_with_no_verdicts_is_given_no_memory_sentence() {
        for (what, host, quants) in [
            (
                "a pool that could not be read",
                host_without_memory(AcceleratorMemory::UnifiedMemoryUnreadable),
                vec![read("m-Q4_K_M.gguf", 4 << 30)],
            ),
            (
                "readable memory, but only an unsizeable shard to compare",
                host(24.0),
                vec![read_shard("m-Q8_0-00001-of-00003.gguf", 8 << 30)],
            ),
        ] {
            let source = FakeRepository::new(RepositoryProbe {
                quants,
                projectors: 0,
            });
            let mut readiness = not_curated("o/r");
            attach_repository_fit(&mut readiness, &ContextRequest::default(), &host, &source);
            let fit = readiness.quantizations.as_ref().expect("a repository fit");
            assert_eq!(
                fit.compared(),
                0,
                "{what}: premise is that nothing reached a verdict: {fit:?}"
            );

            let evidence = readiness.evidence.join("\n");
            for invented in [SHARED_POOL_OPENING, DEDICATED_VRAM_OPENING] {
                assert!(
                    !evidence.contains(invented),
                    "{what}: no row was compared, so no figure may be claimed as the one they \
                     were compared against: {invented:?} in {evidence}"
                );
            }
        }
    }

    /// A defaulted context size is said once for the whole table, and an
    /// explicit one is not.
    ///
    /// The heading names one context size for every row, so a reader cannot
    /// tell a default from a choice without this; the single-file path says it
    /// on its own parts line and this path said nothing.
    ///
    /// Mutation: drop the `context_size_defaulted` guard and the explicit-size
    /// half goes red; delete the push and the defaulted half does.
    #[test]
    fn a_defaulted_context_size_is_named_once_for_the_table() {
        for (request, expected) in [
            (ContextRequest::default(), true),
            (
                ContextRequest {
                    context_size: Some(8192),
                    kv_cache_type: None,
                },
                false,
            ),
        ] {
            let source = FakeRepository::new(RepositoryProbe {
                quants: vec![read("m-Q4_K_M.gguf", 4 << 30)],
                projectors: 0,
            });
            let mut readiness = not_curated("o/r");
            attach_repository_fit(&mut readiness, &request, &host(24.0), &source);
            let evidence = readiness.evidence.join("\n");
            assert_eq!(
                evidence.contains("because no context size was asked for"),
                expected,
                "{request:?}: the table has to say whether its context size was asked for: \
                 {evidence}"
            );
        }
    }
}
