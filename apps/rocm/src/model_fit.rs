// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Model fit: answering "can this host run this model" for `rocm diagnose
//! --model`. `assess_model_on_this_host` and `assess_model_with_host_paths`
//! gather what the verdict needs (the examination, system RAM, the model
//! catalog, the saved config and the host GPU summary) and hand it to
//! `assess_model_for_host`, which picks the engine through
//! `serve_engine_select::select_serve_engine` and asks `rocm_core`'s readiness check for
//! the verdict. `host_accelerator_memory`, `classify_accelerator_memory` and
//! `examination_reports_amd_gpu` turn the examination and per-GPU VRAM
//! readings into the accelerator-memory fact, and `PlatformRuleOut`,
//! `engine_ruled_out_by_platform` and `unsupported_here_for` rule an engine
//! out for the platform (native Windows for vLLM and AIM, an unreachable Docker
//! daemon for AIM) and word the reason.
//!
//! Relocated from `main.rs` with no behavior change; see
//! `docs/architecture.md`. Since then the memory classification answers "no GPU
//! is visible" when a device mask hides every card (it reported a card of 0 GiB,
//! or an APU's unreadable pool), and the assessment attaches the GGUF estimate.
//! It is a module of its own, rather than part of the
//! `rocm diagnose` handler, so `examine_report_text.rs` (which reads
//! `PlatformRuleOut` and `engine_ruled_out_by_platform`) and
//! `model_catalog_text.rs` (which reads `PlatformRuleOut` and
//! `engine_ruled_out_by_platform_with`) do not have to depend on a command
//! module. Its own dependencies are `serve_engine_select.rs` and `gpu_policy.rs`;
//! neither depends on this module. `assess_model_on_this_host`
//! (called from `diagnose()` in `diagnose_cmd.rs`), `PlatformRuleOut` and
//! `engine_ruled_out_by_platform` are `pub(crate)`; `main.rs` re-imports the
//! last two so `examine_report_text.rs` keeps reaching them as
//! `crate::<name>`; `model_catalog_text.rs` reaches `PlatformRuleOut` and
//! `engine_ruled_out_by_platform_with` the same way, and takes
//! `ListingGpuMemory` from here as the renderers' host argument.
//! `host_model_listing_facts` and its `ModelListingHostFacts` are reached from
//! `main.rs` and `chat/mcp_bridge.rs`, so `rocm model` and the tool-use path
//! measure one host the same way; `assess_model_for_host` is reached from
//! `diagnose_model.rs`'s test module. `dash.rs` reaches
//! `engine_ruled_out_by_platform_on` and `unsupported_here_for` to decide which
//! recipes and engines the serve wizard may offer on this host.
//! `ListingGpuMemory`'s `dedicated` and `shared_pool` constructors are
//! `#[cfg(test)]`, so the only production route to that type is
//! `from_accelerator` -- except in the `e2e-test-hooks` build, where the hook
//! below names the fields directly and `model-catalog-06` is what guards that
//! one literal. Every other item has no caller outside this module and stays
//! private.
//!
//! The cluster's regression tests live in this module's own `mod tests`.
//! `engine_ruled_out_by_platform_gates_aim_on_docker_reachability` re-runs the
//! test binary on `docker_unreachable_subprocess_helper` by its full path,
//! `model_fit::tests::docker_unreachable_subprocess_helper`; that path moved
//! with the helper.

use rocm_core::gguf_source::{GgufSource, LiveGgufSource};
use rocm_core::model_readiness::{
    AcceleratorMemory, ContextRequest, HostEngineChoice, HostFacts, ModelCatalogSource,
    ModelReadiness,
};
use rocm_core::{
    AppPaths, ModelRecipeRecord, RocmCliConfig, detect_host_gpu_summary, load_model_recipe_registry,
};

use crate::diagnose_model;
use crate::gpu_policy::{GpuVramUsage, gpu_vram_usage, vram_capacity_is_meaningful};
use crate::serve_engine_select::select_serve_engine;

/// Answer `--model` for the machine running the command.
///
/// Gathers only what the verdict needs, and keeps every "could not read it"
/// apart from every "it is not there": an unreadable recipe index becomes
/// `Unreachable` rather than an empty catalog, and GPU memory that `amd-smi`
/// could not report becomes `Unknown` rather than zero. Both collapses would
/// turn a gap in what the CLI can see into a confident refusal of the model.
pub(crate) fn assess_model_on_this_host(
    model_ref: &str,
    examination: &rocm_core::Examination,
    context: &ContextRequest,
) -> ModelReadiness {
    let paths = AppPaths::discover().ok();
    assess_model_with_host_paths(
        model_ref,
        examination,
        paths.as_ref(),
        context,
        &LiveGgufSource::new(),
    )
}

/// Testable core of [`assess_model_on_this_host`].
///
/// Takes the discovered `AppPaths` as an explicit parameter so the GPU-summary
/// lookup and the config lookup read the same directories, instead of each
/// racing its own `AppPaths::discover()` call. That used to be two separate
/// calls: one (implicitly `None`) feeding [`detect_host_gpu_summary`], another
/// feeding the config lookup a few lines later. Both resolve identically today
/// because `AppPaths::discover()` is deterministic within a process, but
/// `detect_host_gpu_summary`'s paths-driven TheRock-manifest gfx-target
/// fallback only ever sees a path when one is passed in -- silently skipping
/// it here is exactly the kind of drift that would let this command name a
/// different engine than `rocm serve` for the same model.
fn assess_model_with_host_paths(
    model_ref: &str,
    examination: &rocm_core::Examination,
    paths: Option<&AppPaths>,
    context: &ContextRequest,
    gguf_source: &dyn GgufSource,
) -> ModelReadiness {
    let host_gpu_summary = detect_host_gpu_summary(paths);
    // Read once: the memory classification and the mask caveat below both need
    // the rows, and each read is an `amd-smi` subprocess.
    let vram = gpu_vram_usage();
    let host = HostFacts {
        accelerator_memory: host_accelerator_memory(
            &host_gpu_summary,
            examination,
            vram.as_deref(),
        ),
        system_ram_gib: rocm_core::detect_system_ram_gib(),
    };
    let configured_engine = paths
        .and_then(|paths| RocmCliConfig::load(paths).ok())
        .and_then(|config| config.default_engine);
    let mut readiness = match load_model_recipe_registry() {
        Ok(registry) => assess_model_for_host(
            model_ref,
            &ModelCatalogSource::Available(&registry),
            &host,
            configured_engine.as_deref(),
            Some(&host_gpu_summary),
        ),
        Err(error) => assess_model_for_host(
            model_ref,
            &ModelCatalogSource::Unreachable {
                detail: format!("{error:#}"),
            },
            &host,
            configured_engine.as_deref(),
            Some(&host_gpu_summary),
        ),
    };
    diagnose_model::attach_gguf_estimate(
        &mut readiness,
        context,
        &host,
        gguf_source,
        vram.as_deref(),
    );
    readiness
}

/// The memory pool an engine on this host would allocate a model from.
///
/// The APU case is why this is not simply a sum of `total_vram`. An APU has no
/// private VRAM; `amd-smi` reports the fixed BIOS carve-out (often ~4 GiB) while
/// the allocator serves the model out of GTT-backed system RAM. Comparing a
/// recipe minimum against the carve-out would refuse a 22 GiB model on a 128 GiB
/// Strix Halo, which serves it fine. That GTT pool is read by
/// [`rocm_core::detect_host_unified_memory_gib`] and reported as
/// [`AcceleratorMemory::Unified`] — a ceiling, which is why it can only reach
/// `Degraded`. [`vram_capacity_is_meaningful`] is the same
/// test `serve`'s low-VRAM warning uses, so the two cannot disagree about which
/// hosts the figure describes.
///
/// The examination is what makes "there is no GPU" reachable at all. `amd-smi`
/// answers "how much memory", and its absence is ambiguous — no GPU, or no
/// `amd-smi`. The examination reads the devices themselves, so it can tell those
/// two apart, and they deserve different answers: one is a machine that needs a
/// GPU, the other a machine whose GPU could not be measured.
/// Whether the examination has positive or unresolved evidence of an AMD GPU,
/// used to tell "no GPU" apart from "GPU present but VRAM unmeasured" when
/// `amd-smi` produced nothing.
///
/// `examination.has_amd_gpu` cannot answer this on WSL: the hardware probes
/// that set it are skipped there (see [`rocm_core::Examination::probe_with_interpreter`]),
/// so the probe leaves it `false` on every WSL host, healthy or not. This
/// command reads the probe directly, never the `rocm examine --json` document
/// that fills the field in afterwards from the Windows-side GPU target, so it
/// would report a working machine as having no GPU at all -- `Blocked`
/// instead of the `Undetermined` a genuinely unmeasurable host deserves.
/// `rocm_sees_gpu`, not `has_amd_gpu`, is the WSL-native signal, per the same
/// reasoning `fix-wsl-6-host-driver-too-old` already uses in `diagnose/wsl.rs`.
/// Only `Some(false)` -- rocminfo positively enumerating no device -- counts
/// as "no GPU"; `None` means rocminfo was absent so the question went unasked,
/// which is not evidence of anything and must not read as a confident no.
fn examination_reports_amd_gpu(examination: &rocm_core::Examination) -> bool {
    match examination.wsl.as_ref() {
        Some(wsl) => wsl.rocm_sees_gpu != Some(false),
        None => examination.has_amd_gpu,
    }
}

/// Gathers everything [`classify_accelerator_memory`] needs about this host and
/// returns its verdict: dedicated VRAM, an APU's shared pool, or neither.
///
/// It exists to keep the reads and the decision apart. The classifier is a pure
/// function of its arguments so it can be tested against hosts nobody has —
/// an APU with an unreadable pool, a GPU-less box, a machine ROCm cannot see —
/// and this is the one place that actually touches the machine to supply them.
fn host_accelerator_memory(
    host_gpu_summary: &rocm_core::HostGpuSummary,
    examination: &rocm_core::Examination,
    vram: Option<&[GpuVramUsage]>,
) -> AcceleratorMemory {
    classify_accelerator_memory(
        vram,
        host_gpu_summary.gfx_target.as_deref(),
        examination_reports_amd_gpu(examination),
        rocm_core::usable_amd_gpu_indices().as_deref(),
        // Read unconditionally rather than only on the APU branch, so the
        // classification below stays a pure function of its arguments. It is one
        // file read on Linux and one DXGI enumeration on Windows -- no
        // subprocess, nothing this path waits on.
        rocm_core::detect_host_unified_memory_gib(),
    )
}

/// The host facts `rocm model` renders its recommendations against: the usable
/// GPU memory a model would be judged against, and installed system RAM.
///
/// Both were previously hardcoded to `None` at the call site, which left every
/// row's fit verdict reading "unknown" and the whole listing unable to narrow
/// to what the machine can run -- on a 2 TB-RAM host it reported host RAM
/// telemetry as unavailable.
///
/// Derived through [`classify_accelerator_memory`] rather than by reducing the
/// `amd-smi` rows here, so the listing and `rocm diagnose --model` cannot give
/// different answers about the same machine: they now take the same figure from
/// the same rule, including its "largest mask-visible card, never the sum"
/// decision and its refusal to read an APU's carve-out as the pool.
///
/// The *rule* is shared; the inputs are not identical, in two places. This
/// passes `None` for `AppPaths` where `assess_model_with_host_paths` threads a
/// discovered one through, which is inert only because `detect_host_gpu_summary`
/// ignores that argument on every platform branch today. If a branch ever reads
/// it, these two stop agreeing silently -- so the equivalence above is a
/// property of the classifier, not of the two call sites.
///
/// The second is the evidence-of-a-GPU argument, below: this reads it off the
/// detected gfx target rather than off an `Examination`. They agree on every
/// host where VRAM telemetry exists, because the argument is then not consulted
/// at all, and on every host where neither says there is a GPU. They can differ on
/// one shape -- a part WSL's `rocm_sees_gpu` positively denies while a gfx
/// target still names it -- where this would narrow and the diagnosis would not.
/// No fixture plants that host, so it is argued rather than tested.
///
/// An APU answers with its measured pool, flagged as shared. That pool is a
/// ceiling the operating system draws on too, so the listing says as much rather
/// than presenting it as memory set aside for the model; an APU whose pool could
/// not be read still reports `None` and stays unfiltered.
pub(crate) fn host_model_listing_facts() -> ModelListingHostFacts {
    #[cfg(feature = "e2e-test-hooks")]
    if let Some(forced) = simulated_listing_gpu() {
        return ModelListingHostFacts {
            // A stated figure is always a dedicated card: this hook says how
            // much, and nothing about where it came from. An APU is not
            // reachable this way and must not be faked here -- the scenarios
            // that need one plant a real sysfs host instead, so they run the
            // measurement rather than bypassing it. `Unreadable` states the
            // other verdict, a host with no figure at all, which leaves the
            // listing unfiltered exactly as an unmeasured machine does below.
            gpu: match forced {
                SimulatedListingGpu::Gib(total_gib) => Some(ListingGpuMemory {
                    total_gib,
                    is_shared_pool: false,
                }),
                SimulatedListingGpu::Unreadable => None,
            },
            host_ram_gib: rocm_core::detect_system_ram_gib(),
        };
    }
    let vram = gpu_vram_usage();
    let host_gpu_summary = detect_host_gpu_summary(None);
    let accelerator = classify_accelerator_memory(
        vram.as_deref(),
        host_gpu_summary.gfx_target.as_deref(),
        // Evidence that there is a GPU at all, which is what the classifier's
        // no-telemetry branch turns on. The examination is not probed for a
        // listing -- it is a whole host snapshot, and this command renders a
        // catalog -- so the cheap read already in hand stands in for it: a gfx
        // target naming the part.
        //
        // The gfx target alone, and not `vram.is_some() ||` beside it. This
        // argument is consulted at exactly one place: the branch
        // `classify_accelerator_memory` takes when its `vram` is `None`. A VRAM
        // row makes that branch unreachable, so a disjunct testing for one
        // could never change the answer -- it read as a second piece of live
        // evidence while being dead.
        //
        // That branch is where an integrated GPU with no ROCm build lands: it
        // ships no `amd-smi` and no VRAM counters, so VRAM alone reads it as
        // "no GPU" and leaves the listing unfiltered -- while `rocm diagnose
        // --model`, which asks the examination, judges the very same host
        // against its pool. That split told the user their memory could not be
        // read and pointed them at the command that had just read it.
        host_gpu_summary.gfx_target.is_some(),
        rocm_core::usable_amd_gpu_indices().as_deref(),
        // The same read `host_accelerator_memory` makes, for the same reason:
        // the classifier is a pure function of its arguments, so the aperture
        // has to be supplied here rather than looked up inside it.
        rocm_core::detect_host_unified_memory_gib(),
    );
    ModelListingHostFacts {
        gpu: ListingGpuMemory::from_accelerator(accelerator),
        host_ram_gib: rocm_core::detect_system_ram_gib(),
    }
}

/// What the listing knows about the machine it is recommending for.
pub(crate) struct ModelListingHostFacts {
    /// The GPU memory a recipe's declared minimum is weighed against, when the
    /// machine could be measured at all. `None` leaves the listing unfiltered.
    pub(crate) gpu: Option<ListingGpuMemory>,
    /// Installed system RAM, which softens a verdict but never decides one.
    pub(crate) host_ram_gib: Option<f64>,
}

/// A measured GPU memory figure and what kind of figure it is.
///
/// The two travel together rather than as separate arguments because they are
/// one answer. Passed apart, a caller can hand the renderer a shared ceiling
/// while leaving the flag at its default, and the listing then presents an
/// APU's pool as though it were memory private to the card -- which is the
/// claim this type exists to stop anyone making by accident.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ListingGpuMemory {
    pub(crate) total_gib: f64,
    /// A ceiling on memory shared with the operating system, not an allocation.
    pub(crate) is_shared_pool: bool,
}

impl ListingGpuMemory {
    /// `None` for every host the classifier could not put a figure on --
    /// no GPU, an unmeasured one, and an APU whose pool could not be read.
    /// Each of those leaves the listing unfiltered rather than narrowing it
    /// against a number nobody measured.
    fn from_accelerator(accelerator: AcceleratorMemory) -> Option<Self> {
        accelerator.measured_gib().map(|total_gib| Self {
            total_gib,
            is_shared_pool: accelerator.is_shared_pool(),
        })
    }

    /// Memory private to a discrete card. Test construction only -- production
    /// reaches this type through [`Self::from_accelerator`], so that the kind of
    /// figure is always decided by what was measured.
    #[cfg(test)]
    pub(crate) const fn dedicated(total_gib: f64) -> Self {
        Self {
            total_gib,
            is_shared_pool: false,
        }
    }

    /// An integrated GPU's ceiling on memory shared with the operating system.
    /// Test construction only, as above.
    #[cfg(test)]
    pub(crate) const fn shared_pool(total_gib: f64) -> Self {
        Self {
            total_gib,
            is_shared_pool: true,
        }
    }
}

/// E2E hook: `ROCM_E2E_FORCE_GPU_TOTAL_GIB` states outright how much GPU memory
/// the listing is selected against, overriding every measurement above. The
/// value `unreadable` states the opposite verdict: a host whose GPU memory could
/// not be read, so the listing has no figure to narrow on.
///
/// It was written when the narrowed listing had no live coverage anywhere. The
/// mock lane has no GPU, so `usable_amd_gpu_indices` reports none and
/// [`classify_accelerator_memory`] correctly discards any planted row as a card
/// no mask makes visible; the GPU lanes cannot be made small, and a lane whose
/// GPU `gpu_vram_usage` can read (through `amd-smi` or the DRM sysfs fallback)
/// measures its real memory, as the MI300X lane did when model-catalog-08 ran
/// there unplanted, so an unreadable host was no more reachable there than a
/// small one. Planting raw telemetry reached no verdict on any available lane --
/// only stating the verdict did, the unmeasured one included.
///
/// That is no longer the whole picture: a host planted under
/// `ROCM_CLI_TEST_HOST_ROOT` is measured end to end, which is how the
/// shared-pool scenarios reach a verdict without stating one. What survives is
/// the reason to keep *this* seam for the discrete-magnitude scenarios, whose
/// subject is the selection and the notices at an exact figure rather than the
/// classification.
///
/// What that costs: the scenarios behind this hook exercise the selection and
/// the notices, not the measurement. `classify_accelerator_memory` keeps its own
/// unit tests for the measurement, which this deliberately bypasses rather than
/// re-stages. Compiled only into the `e2e-test-hooks` binary.
///
/// **It states a verdict, so nothing reached through it exercises the
/// measurement.** That bounds what a scenario built on it can prove, which is
/// why the shared-pool ones are not: whether a host's memory is an integrated
/// GPU's pool is *classified*, so forcing it here would assert the answer
/// instead of running it.
#[cfg(feature = "e2e-test-hooks")]
fn simulated_listing_gpu() -> Option<SimulatedListingGpu> {
    parse_simulated_listing_gpu(&std::env::var("ROCM_E2E_FORCE_GPU_TOTAL_GIB").ok()?)
}

/// What `ROCM_E2E_FORCE_GPU_TOTAL_GIB` states about the host: its GPU memory
/// outright, or that it could not be read.
#[cfg(feature = "e2e-test-hooks")]
#[derive(Debug, PartialEq)]
enum SimulatedListingGpu {
    Gib(f64),
    Unreadable,
}

/// `None` means the value states nothing, so the host is measured as usual.
#[cfg(feature = "e2e-test-hooks")]
fn parse_simulated_listing_gpu(value: &str) -> Option<SimulatedListingGpu> {
    let value = value.trim();
    if value == "unreadable" {
        return Some(SimulatedListingGpu::Unreadable);
    }
    let total_gib: u32 = value.parse().ok()?;
    Some(SimulatedListingGpu::Gib(f64::from(total_gib)))
}

/// The pure classification behind [`host_accelerator_memory`], split out so it
/// can be exercised with fixed input instead of a live `amd-smi` subprocess.
/// Deciding whether a host is an APU and which figure represents its memory is
/// the actual judgement this command depends on; entangled with the
/// subprocess call it was untestable, and a checker that silently regressed
/// to always reporting `Dedicated` would leave every test green.
///
/// `unified_gib` is the host's GTT/shared-memory ceiling from
/// [`rocm_core::detect_host_unified_memory_gib`], passed in rather than read
/// here for the same reason: the "which pool" judgement stays testable without
/// a machine that has one. It is consulted **only** on the APU branch. The file
/// and the DXGI field behind it exist on discrete cards too, and a discrete
/// card's VRAM must never have an aperture added to it -- an RX 7900 reporting
/// 24 + 64 GiB would make everything fit. See
/// `the_gtt_aperture_never_reaches_a_discrete_card`.
fn classify_accelerator_memory(
    vram: Option<&[GpuVramUsage]>,
    gfx_target: Option<&str>,
    gpu_reported: bool,
    usable_indices: Option<&[u32]>,
    unified_gib: Option<f64>,
) -> AcceleratorMemory {
    let Some(vram) = vram else {
        if gpu_reported {
            // No `amd-smi` rows (a Windows host whose GPU has no ROCm build ships
            // none), so nothing says how much memory the card has -- except that
            // the gfx target names an APU, whose pool is read without them.
            if !gfx_target.is_some_and(rocm_core::gfx_is_apu_family) {
                // Not known to be an APU, so there is no second pool to fall
                // back on and no telemetry of any kind: `amd-smi metric --json`
                // is a real next step here.
                return AcceleratorMemory::Unknown;
            }
            // A mask that hides every card is "no GPU is visible", as on both
            // branches below: not a pool anyone can allocate from, and not a
            // reading failure to report either.
            if usable_indices.is_some_and(<[u32]>::is_empty) {
                return AcceleratorMemory::None;
            }
            let Some(gtt_total_gib) = unified_gib else {
                // An APU whose pool this host does not answer for -- the reader
                // attributes the figure to a single adapter or DRM card, so a
                // host pairing the APU with a discrete card lands here too. Not
                // `Unknown`: that variant's remediation is "run `amd-smi metric
                // --json`", and this is the one host class that has no
                // `amd-smi` to run -- having shipped none is why this branch was
                // taken at all. Sending it there is the circle
                // `model_readiness.rs`'s `UnifiedMemoryUnreadable` exists to
                // break, exactly as on the carve-out branch below.
                return AcceleratorMemory::UnifiedMemoryUnreadable;
            };
            return AcceleratorMemory::Unified { gtt_total_gib };
        }
        return AcceleratorMemory::None;
    };
    if vram_capacity_is_meaningful(gfx_target, vram.len()) {
        // `rocm serve` pins exactly one ordinal -- there is no tensor-parallel
        // path anywhere in this binary -- so summing every card's VRAM into one
        // figure can report a model READY when it would OOM on every individual
        // card. Narrow to the mask-visible rows (a `HIP_VISIBLE_DEVICES` mask
        // hides devices the same way it does for `rocm serve` itself) and take
        // the most capable one: that is the best case `--gpu auto` could
        // actually land on, so it is the right upper bound for "would this
        // fit", even though it cannot name which ordinal the verdict answers
        // for. `usable_indices` of `None` means the mask could not be probed,
        // so every reported row is treated as visible rather than refusing to
        // answer.
        let max_gib = vram
            .iter()
            .filter(|usage| usable_indices.is_none_or(|indices| indices.contains(&usage.index)))
            .map(|usage| usage.total_mb as f64 / 1024.0)
            .reduce(f64::max);
        // A mask that leaves no card is "no GPU is visible", the same answer
        // `has_usable_amd_gpu` gives -- not a card with 0 GiB, which a verdict
        // would then print as a measured figure ("this host offers 0 GiB").
        return max_gib.map_or(AcceleratorMemory::None, AcceleratorMemory::Dedicated);
    }
    // This is an APU: the carve-out `amd-smi` reports above is the wrong pool,
    // per `vram_capacity_is_meaningful`'s own doc. The right pool is the one
    // the kernel (Linux `mem_info_gtt_total`) or WDDM (`SharedSystemMemory`)
    // caps the allocator at, which is what `unified_gib` carries.
    //
    // A mask that leaves the APU's one device out is "no GPU is visible", as
    // for a discrete card above: that is the answer a command can change. It is
    // decided before the pool is reported, so a hidden device does not come
    // back with a figure attached.
    let masked_out = usable_indices
        .is_some_and(|indices| !vram.iter().any(|usage| indices.contains(&usage.index)));
    if masked_out {
        return AcceleratorMemory::None;
    }
    let Some(gtt_total_gib) = unified_gib else {
        // The pool is readable in general, but not on this host: an older
        // kernel without the file, a container with no DRM device passed
        // through, a driver whose answer was too small to be a pool. Total
        // system RAM is not a substitute -- the aperture is capped well below
        // installed RAM by BIOS/kernel policy, and asserting installed RAM as
        // the engine's pool trades the carve-out's under-estimate for an
        // over-estimate in exactly the direction that produces a false `Ready`
        // for a model that does not fit. Still not `Unknown` either: that
        // variant means no telemetry at all, for which "run `amd-smi metric
        // --json`" is a real next step, whereas here `amd-smi` already ran and
        // answered with the wrong pool and would answer identically forever.
        return AcceleratorMemory::UnifiedMemoryUnreadable;
    };
    AcceleratorMemory::Unified { gtt_total_gib }
}

/// Assess a model against this host, with `serve`'s own engine decision.
///
/// The engine is not re-derived here. `select_serve_engine` is the one place
/// that answers "which engine serves this model on this host", and passing it in
/// is what keeps `rocm diagnose --model` from confidently naming an engine
/// `rocm serve` would never pick. An engine ruled out by the platform gate is
/// reported as such rather than silently swapped for another: `serve` does not
/// fall back either, and a verdict that pretended otherwise would be wrong in
/// the user's favour.
pub(crate) fn assess_model_for_host(
    model_ref: &str,
    catalog: &ModelCatalogSource<'_>,
    host: &HostFacts,
    configured_default_engine: Option<&str>,
    host_gpu_summary: Option<&rocm_core::HostGpuSummary>,
) -> ModelReadiness {
    let engine_for = |recipe: &ModelRecipeRecord| {
        let selection = select_serve_engine(
            None,
            configured_default_engine,
            Some(recipe),
            host_gpu_summary,
        );
        HostEngineChoice {
            unsupported_here: unsupported_here_for(
                &selection.engine,
                engine_ruled_out_by_platform(&selection.engine),
            ),
            engine: selection.engine,
            source: selection.source.to_owned(),
        }
    };
    rocm_core::model_readiness::assess_model_readiness(model_ref, catalog, host, &engine_for)
}

/// Why the platform gate rules an engine out on this host, if it does.
///
/// Returned by [`engine_ruled_out_by_platform`], the one place that decides
/// *why*, so the `/model` adapter-availability note and the readiness verdict
/// -- which only decide how to word it -- cannot disagree about the same host
/// and engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PlatformRuleOut {
    Allowed,
    NativeWindowsVllm,
    /// AIM's Docker GPU passthrough exists only for Linux and WSL2.
    NativeWindowsAim,
    AimDockerUnavailable,
}

/// Whether, and why, the platform gate rules this engine out on this host.
pub(crate) fn engine_ruled_out_by_platform(engine: &str) -> PlatformRuleOut {
    engine_ruled_out_by_platform_with(engine, rocm_engine_aim::builtin_docker_daemon_reachable)
}

/// [`engine_ruled_out_by_platform`] with the Docker probe injected, so a caller
/// that asks about many engines in one pass (the `/model` listing) can answer
/// the same `docker info` once instead of once per recipe.
pub(crate) fn engine_ruled_out_by_platform_with(
    engine: &str,
    docker_reachable: impl FnOnce() -> bool,
) -> PlatformRuleOut {
    engine_ruled_out_by_platform_on(engine, rocm_core::runtime_is_windows(), docker_reachable)
}

/// [`engine_ruled_out_by_platform_with`] with the host's OS injected too.
///
/// `runtime_is_windows` is a `const fn` over the compile target, so a caller
/// that reads it directly can only ever be tested on one branch — and a
/// `cfg(windows)` test does not run in this repo's Linux CI at all. Taking
/// `windows` as a parameter is what lets both branches be asserted from
/// anywhere.
pub(crate) fn engine_ruled_out_by_platform_on(
    engine: &str,
    windows: bool,
    docker_reachable: impl FnOnce() -> bool,
) -> PlatformRuleOut {
    if windows && engine.eq_ignore_ascii_case("vllm") {
        PlatformRuleOut::NativeWindowsVllm
    } else if windows && engine.eq_ignore_ascii_case("aim") {
        PlatformRuleOut::NativeWindowsAim
    } else if engine.eq_ignore_ascii_case("aim") && !docker_reachable() {
        PlatformRuleOut::AimDockerUnavailable
    } else {
        PlatformRuleOut::Allowed
    }
}

/// The `unsupported_here` message for an engine, given why the platform gate
/// already ruled it out.
///
/// Split out from the `engine_for` closure in [`assess_model_for_host`] so it
/// can be unit-tested on both branches directly, instead of only indirectly
/// through whichever platform the test happens to run on. `ruled_out` is
/// passed in rather than re-derived from `engine` here, so a test can
/// exercise the "ruled out" branch on Linux CI and the "allowed" branch on a
/// Windows runner without either one being unreachable.
pub(crate) fn unsupported_here_for(engine: &str, ruled_out: PlatformRuleOut) -> Option<String> {
    match ruled_out {
        PlatformRuleOut::Allowed => None,
        PlatformRuleOut::AimDockerUnavailable => Some(format!(
            "{engine} needs a reachable Docker daemon to serve; start Docker or choose a different engine"
        )),
        PlatformRuleOut::NativeWindowsVllm | PlatformRuleOut::NativeWindowsAim => Some(format!(
            "{engine} has no adapter on native Windows; serve it from WSL or Linux"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "e2e-test-hooks")]
    #[test]
    fn the_listing_hook_can_state_a_figure_or_an_unreadable_host() {
        use SimulatedListingGpu::{Gib, Unreadable};
        assert_eq!(parse_simulated_listing_gpu("8"), Some(Gib(8.0)));
        assert_eq!(parse_simulated_listing_gpu(" 1 "), Some(Gib(1.0)));
        assert_eq!(parse_simulated_listing_gpu("unreadable"), Some(Unreadable));
        assert_eq!(parse_simulated_listing_gpu("garbage"), None);
    }

    /// Hosts whose engine choice differs, so the assertion below is exercised on
    /// more than one branch of `select_serve_engine`.
    fn engine_selection_hosts() -> Vec<(&'static str, rocm_core::HostGpuSummary)> {
        vec![
            (
                "Instinct MI300X",
                rocm_core::HostGpuSummary {
                    name: Some("AMD Instinct MI300X".to_owned()),
                    gfx_target: Some("gfx942".to_owned()),
                    therock_family: Some("gfx94X-dcgpu".to_owned()),
                },
            ),
            (
                "Strix Halo",
                rocm_core::HostGpuSummary {
                    name: Some("AMD Radeon 8060S".to_owned()),
                    gfx_target: Some("gfx1151".to_owned()),
                    therock_family: Some("gfx1151".to_owned()),
                },
            ),
            ("no detected GPU", rocm_core::HostGpuSummary::default()),
        ]
    }

    /// I3 — `rocm diagnose --model` never names an engine `rocm serve` would not
    /// select.
    ///
    /// Two layers agreeing about one decision. The defect this catches is not a
    /// wrong `select_serve_engine`, it is the readiness path re-deriving the
    /// choice from `recipe.preferred_engines` and drifting: that reads correctly
    /// and is wrong on exactly the hosts where serve overrides the recipe. So
    /// both real call sites are driven with the same inputs and compared, rather
    /// than either being called with literal arguments.
    #[test]
    fn the_engine_doctor_names_is_the_engine_serve_would_select() {
        let registry = rocm_core::builtin_model_recipe_registry();
        let host = HostFacts {
            accelerator_memory: AcceleratorMemory::Dedicated(192.0),
            system_ram_gib: Some(1024.0),
        };

        // Non-vacuity: at least one pair must be a case where serve OVERRIDES the
        // recipe's own first preference, because that is the only case a
        // re-derivation would get wrong. Native Windows has no such case --
        // `preferred_serve_engine_for_host_gpu_summary` never prefers vLLM there
        // -- so the check is stated where it exists and the equality assertion
        // below still runs everywhere.
        if !rocm_core::runtime_is_windows() {
            let overridden = engine_selection_hosts().into_iter().any(|(_, summary)| {
                registry.recipes.iter().any(|recipe| {
                    let selected = select_serve_engine(None, None, Some(recipe), Some(&summary));
                    recipe
                        .preferred_engines
                        .first()
                        .is_some_and(|preferred| !preferred.eq_ignore_ascii_case(&selected.engine))
                })
            });
            assert!(
                overridden,
                "no host/recipe pair here exercises serve overriding the recipe's preferred \
                 engine, so the comparison below cannot catch the readiness path re-deriving \
                 the choice itself"
            );
        }

        for (label, summary) in engine_selection_hosts() {
            for recipe in &registry.recipes {
                let expected = select_serve_engine(None, None, Some(recipe), Some(&summary));
                let report = assess_model_for_host(
                    &recipe.canonical_model_id,
                    &ModelCatalogSource::Available(&registry),
                    &host,
                    None,
                    Some(&summary),
                );
                assert_eq!(
                    report.engine.as_deref(),
                    Some(expected.engine.as_str()),
                    "on {label}, `rocm diagnose --model {}` names {:?} but `rocm serve` would \
                     select `{}`",
                    recipe.canonical_model_id,
                    report.engine,
                    expected.engine
                );
            }
        }
    }

    /// When the platform gate rules an engine out, the message names it and
    /// points at WSL/Linux -- the actual escape hatch, not a guess.
    #[test]
    fn unsupported_here_for_names_the_engine_when_ruled_out() {
        let message = unsupported_here_for("vllm", PlatformRuleOut::NativeWindowsVllm)
            .expect("a ruled-out engine gets a message");
        assert!(
            message.contains("vllm"),
            "the message has to name the engine it is talking about: {message:?}"
        );
        assert!(
            message.to_lowercase().contains("wsl") || message.to_lowercase().contains("linux"),
            "the message has to point at the actual escape hatch: {message:?}"
        );
    }

    /// AIM's Docker GPU passthrough only exists on Linux/WSL2, so native
    /// Windows must be ruled out (the Docker-reachability gate alone would pass
    /// on Docker Desktop and launch on CPU).
    #[test]
    fn unsupported_here_for_names_wsl_for_aim_on_native_windows() {
        let message = unsupported_here_for("aim", PlatformRuleOut::NativeWindowsAim)
            .expect("a ruled-out engine gets a message");
        assert!(
            message.contains("aim") && message.contains("WSL"),
            "{message:?}"
        );
    }

    /// When the platform gate allows an engine, there is nothing to report --
    /// asserted directly against the pure helper, not by relying on whichever
    /// OS this test happens to run on.
    #[test]
    fn unsupported_here_for_is_none_when_allowed() {
        assert_eq!(unsupported_here_for("vllm", PlatformRuleOut::Allowed), None);
        assert_eq!(
            unsupported_here_for("llamacpp", PlatformRuleOut::Allowed),
            None
        );
    }

    /// `aim` is ruled out for a different reason than `vllm` on Windows
    /// (Docker, not the OS), so the message has to say Docker, not WSL.
    ///
    /// Pins the wording only; that the gate actually fires on an unreachable
    /// daemon is proven by
    /// `engine_ruled_out_by_platform_gates_aim_on_docker_reachability`.
    #[test]
    fn unsupported_here_for_names_docker_for_aim() {
        let message = unsupported_here_for("aim", PlatformRuleOut::AimDockerUnavailable)
            .expect("a ruled-out engine gets a message");
        assert!(
            message.to_lowercase().contains("docker"),
            "the message has to name the actual reason, Docker: {message:?}"
        );
    }

    /// Child half of [`engine_ruled_out_by_platform_gates_aim_on_docker_reachability`].
    ///
    /// Runs in its own process so the hostile `PATH` (a fake `docker` that
    /// always fails) can be set with `Command::env` -- mutating `PATH`
    /// in-process would need `unsafe`, which the workspace denies.
    #[test]
    fn docker_unreachable_subprocess_helper() {
        if std::env::var_os("ROCM_AIM_DOCKER_UNREACHABLE_TEST_DIR").is_none() {
            return;
        }
        assert_eq!(
            engine_ruled_out_by_platform("aim"),
            PlatformRuleOut::AimDockerUnavailable,
            "docker is unreachable, so the platform gate must rule aim out"
        );
        let message =
            unsupported_here_for("aim", engine_ruled_out_by_platform("aim")).expect("ruled out");
        assert!(
            message.to_lowercase().contains("docker"),
            "the gate and its message must agree: {message:?}"
        );
    }

    /// Fix for the review finding that `unsupported_here_for_names_docker_for_aim`
    /// only pinned the message's wording, never the real
    /// `engine_ruled_out_by_platform("aim")` gate it is paired with in
    /// `assess_model_for_host`. This drives the gate itself against a `docker`
    /// that always fails, rather than hand-feeding it `ruled_out: true`.
    #[cfg(unix)]
    #[test]
    fn engine_ruled_out_by_platform_gates_aim_on_docker_reachability() {
        let dir = std::env::temp_dir().join(format!(
            "rocm-aim-docker-unreachable-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let fake_bin = dir.join("bin");
        std::fs::create_dir_all(&fake_bin).unwrap();
        rocm_core::fake_executable::write_fake_executable(
            &fake_bin.join("docker"),
            "#!/bin/sh\nexit 1\n",
        )
        .unwrap();

        let mut entries = vec![fake_bin];
        entries.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));

        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "model_fit::tests::docker_unreachable_subprocess_helper",
                "--nocapture",
            ])
            .env(
                "ROCM_AIM_DOCKER_UNREACHABLE_TEST_DIR",
                std::path::PathBuf::from("1"),
            )
            .env("PATH", std::env::join_paths(entries).unwrap())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(status.success(), "helper subprocess failed");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Regression test for the engine-consistency bug: `assess_model_on_this_host`
    /// used to call `AppPaths::discover()` twice -- once (implicitly `None`) for
    /// the GPU summary, once for the config lookup a few lines later -- so the
    /// two could read different directories. Writing a `default_engine` to one
    /// known `AppPaths` and driving both the config lookup and the GPU-summary
    /// lookup off that same value pins it down: if a future change reintroduces
    /// a second, independent `AppPaths::discover()` for either half, the
    /// configured engine this test writes to disk stops reaching the verdict.
    #[test]
    fn the_configured_default_engine_reaches_the_readiness_verdict_from_the_same_paths_as_the_gpu_summary()
     {
        let dir = std::env::temp_dir().join(format!(
            "rocm-diagnose-model-engine-consistency-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let paths = AppPaths {
            config_dir: dir.clone(),
            data_dir: dir.clone(),
            cache_dir: dir.clone(),
        };
        let config = RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..Default::default()
        };
        config
            .save(&paths)
            .expect("write a config.json under the temp AppPaths");

        let registry = rocm_core::builtin_model_recipe_registry();
        let recipe = registry
            .recipes
            .first()
            .expect("the builtin registry ships at least one recipe");
        let examination = rocm_core::Examination::default();

        // `configured_default` outranks the host GPU summary and the recipe's own
        // preference in `select_serve_engine`, so this stays deterministic
        // regardless of what this test happens to run on.
        let summary = detect_host_gpu_summary(Some(&paths));
        let expected = select_serve_engine(None, Some("vllm"), Some(recipe), Some(&summary));

        let readiness = assess_model_with_host_paths(
            &recipe.canonical_model_id,
            &examination,
            Some(&paths),
            &ContextRequest::default(),
            &LiveGgufSource::new(),
        );

        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(
            readiness.engine.as_deref(),
            Some(expected.engine.as_str()),
            "the config written under this AppPaths said default_engine = \"vllm\", but the \
             readiness verdict named {:?} -- the config lookup and the GPU-summary lookup must \
             read the same discovered AppPaths",
            readiness.engine
        );
    }

    /// An APU's `amd-smi` carve-out reading, used by the classification tests
    /// below: one device, a 4 GiB BIOS carve-out that is not the pool the
    /// engine allocates from.
    const APU_CARVEOUT: [GpuVramUsage; 1] = [GpuVramUsage {
        index: 0,
        used_mb: 2048,
        total_mb: 4096,
    }];

    /// A single dedicated GPU reports its measured total, unmodified.
    #[test]
    fn classify_accelerator_memory_reports_dedicated_vram_for_a_discrete_gpu() {
        let vram = [GpuVramUsage {
            index: 0,
            used_mb: 1024,
            total_mb: 16384,
        }];
        let result = classify_accelerator_memory(Some(&vram), Some("gfx942"), true, None, None);
        assert_eq!(result, AcceleratorMemory::Dedicated(16.0));
    }

    /// Whether the recipe's engine is one no platform gate rules out anywhere.
    ///
    /// A test that picks a recipe by memory minimum alone picks one by
    /// accident, and the accident is platform-shaped: the first builtin recipe
    /// above 8 GiB prefers vLLM, which the gate rules out on native Windows
    /// before memory is ever consulted. The verdict comes back `Blocked` for a
    /// reason that has nothing to do with the pool, so an assertion about the
    /// pool fails on Windows while passing everywhere else — which is what the
    /// first Windows CI run on this branch caught.
    ///
    /// **Not "ungated on this host".** That reads as the obvious fix and is a
    /// worse one: it would select a vLLM recipe on Linux and a Lemonade recipe
    /// on Windows, so neither lane would exercise what the other runs and the
    /// Linux lane could not catch a Windows regression again. Pinning the
    /// engine class instead keeps these tests the same test everywhere, leaving
    /// the memory arithmetic they are named for as the only thing that varies.
    ///
    /// Lemonade is that engine today: vLLM and AIM are both gated on native
    /// Windows, and AIM additionally on Docker reachability. The gate call is
    /// kept as a live guard rather than a comment — if Lemonade ever becomes
    /// conditional, the `expect` at the call site fires here instead of the
    /// assertion failing somewhere less obvious.
    fn recipe_engine_runs_everywhere(recipe: &rocm_core::ModelRecipeRecord) -> bool {
        recipe.preferred_engines.first().is_some_and(|engine| {
            engine.eq_ignore_ascii_case("lemonade")
                && engine_ruled_out_by_platform(engine) == PlatformRuleOut::Allowed
        })
    }

    /// The APU's pool is the aperture, and the carve-out rides along only as a
    /// label.
    ///
    /// The defect this guards against is the carve-out being treated as the
    /// pool: a 4 GiB figure refuses nearly every curated model on a machine
    /// that serves them. The aperture is what a recipe minimum is compared
    /// against, and `amd-smi`'s reading is kept beside it rather than instead
    /// of it.
    #[test]
    fn classify_accelerator_memory_reports_the_measured_unified_pool_for_an_apu() {
        let result = classify_accelerator_memory(
            Some(&APU_CARVEOUT),
            Some("gfx1151"),
            true,
            None,
            Some(60.0),
        );
        assert_eq!(
            result,
            AcceleratorMemory::Unified {
                gtt_total_gib: 60.0,
            },
            "the aperture is the pool and the carve-out is only a label: {result:?}"
        );
        // And it is the aperture, not the 4 GiB carve-out, that a recipe
        // minimum is compared against -- asserted on the verdict, which is what
        // a user actually sees, rather than on `measured_gib`. The carve-out
        // would refuse this model; the aperture does not.
        let registry = rocm_core::builtin_model_recipe_registry();
        let recipe = registry
            .recipes
            .iter()
            .find(|recipe| {
                recipe
                    .min_gpu_mem_gb
                    .is_some_and(|min| (8..=48).contains(&min))
                    && recipe_engine_runs_everywhere(recipe)
            })
            .expect("a recipe needing more than the carve-out and less than the aperture");
        let report = assess_model_for_host(
            &recipe.canonical_model_id,
            &ModelCatalogSource::Available(&registry),
            &HostFacts {
                accelerator_memory: result,
                system_ram_gib: Some(4096.0),
            },
            None,
            None,
        );
        assert_eq!(
            report.available_gpu_memory_gib,
            Some(60.0),
            "the verdict must be reached against the aperture: {report:#?}"
        );
        assert_ne!(
            report.verdict,
            rocm_core::model_readiness::ModelVerdict::Blocked,
            "comparing against the 4 GiB carve-out is what this change exists to stop: {report:#?}"
        );
    }

    /// The gap the variant now names, narrowed to its true meaning: the host is
    /// an APU and the aperture figure was absent or unparseable *here* (an older
    /// kernel with no `mem_info_gtt_total`, a container with no DRM device, a
    /// driver answering with something too small to be a pool).
    ///
    /// What must never happen instead: a fabricated figure (installed system
    /// RAM, which over-estimates in exactly the direction that produces a false
    /// `Ready`), the APU's own carve-out as `Dedicated`, or a collapse into the
    /// generic `Unknown`, whose "run `amd-smi metric --json`" remediation is a
    /// dead end here -- `amd-smi` already ran and named the wrong pool.
    #[test]
    fn classify_accelerator_memory_reports_unifiedmemoryunreadable_not_total_ram_for_an_apu() {
        let result =
            classify_accelerator_memory(Some(&APU_CARVEOUT), Some("gfx1151"), true, None, None);
        assert_eq!(
            result,
            AcceleratorMemory::UnifiedMemoryUnreadable,
            "an APU whose pool could not be read must say so, not fabricate a figure, and not \
             collapse into the generic Unknown either: {result:?}"
        );
        // A mask that leaves the APU visible changes nothing; one that hides it
        // is "no GPU is visible", as for a discrete card -- and still so when
        // the aperture *was* readable, so a hidden device never comes back with
        // a figure attached.
        assert_eq!(
            classify_accelerator_memory(
                Some(&APU_CARVEOUT),
                Some("gfx1151"),
                true,
                Some(&[0]),
                None
            ),
            AcceleratorMemory::UnifiedMemoryUnreadable
        );
        for unified in [None, Some(60.0)] {
            assert_eq!(
                classify_accelerator_memory(
                    Some(&APU_CARVEOUT),
                    Some("gfx1151"),
                    true,
                    Some(&[]),
                    unified
                ),
                AcceleratorMemory::None,
                "a mask that hides the APU is no GPU, whatever the aperture says"
            );
        }
    }

    /// The hazard the aperture read introduces, pinned: `mem_info_gtt_total`
    /// and `SharedSystemMemory` exist on a discrete card too, so the figure
    /// reaches this function on every host -- not only an APU. A discrete
    /// card's verdict must be its own VRAM and nothing else. Were the aperture
    /// added to it, an RX 7900 would report 24 + 64 GiB and every model would
    /// "fit"; were it allowed to replace it, a 24 GiB card would be judged on a
    /// pool it never allocates from.
    #[test]
    fn the_gtt_aperture_never_reaches_a_discrete_card() {
        let discrete = [GpuVramUsage {
            index: 0,
            used_mb: 0,
            total_mb: 24 * 1024,
        }];
        for aperture in [None, Some(64.0), Some(0.5)] {
            assert_eq!(
                classify_accelerator_memory(Some(&discrete), Some("gfx1100"), true, None, aperture),
                AcceleratorMemory::Dedicated(24.0),
                "a discrete card is judged on its VRAM alone, aperture {aperture:?}"
            );
        }
        // Same on the multi-GPU path, which `vram_capacity_is_meaningful`
        // routes through the dedicated branch even when the target looks like
        // an APU family: the per-card figure stands, unsummed and unraised.
        let apu_plus_dgpu = [
            GpuVramUsage {
                index: 0,
                used_mb: 0,
                total_mb: 4096,
            },
            GpuVramUsage {
                index: 1,
                used_mb: 0,
                total_mb: 8192,
            },
        ];
        assert_eq!(
            classify_accelerator_memory(
                Some(&apu_plus_dgpu),
                Some("gfx1151"),
                true,
                None,
                Some(64.0)
            ),
            AcceleratorMemory::Dedicated(8.0)
        );
    }

    /// No VRAM telemetry at all, but the examination positively saw an AMD
    /// GPU: unmeasurable, not absent. A readable aperture does not rescue this
    /// when nothing identifies the GPU as an APU -- attributing a shared pool to
    /// an unidentified or discrete GPU would be a guess.
    #[test]
    fn classify_accelerator_memory_reports_unknown_when_gpu_present_but_unmeasured() {
        for aperture in [None, Some(60.0)] {
            for gfx in [None, Some("gfx1100"), Some("gfx942")] {
                assert_eq!(
                    classify_accelerator_memory(None, gfx, true, None, aperture),
                    AcceleratorMemory::Unknown,
                    "aperture {aperture:?}, gfx {gfx:?}"
                );
            }
        }
    }

    /// A Windows APU without a ROCm build has no `amd-smi` rows, but its gfx
    /// target names it an APU and the DXGI/GTT pool is readable: that pool is
    /// the memory, not `Unknown`. Without a readable pool, or when a mask hides
    /// every card, it stays `Unknown`.
    #[test]
    fn an_apu_without_amd_smi_rows_reports_its_shared_pool() {
        assert_eq!(
            classify_accelerator_memory(None, Some("gfx90c"), true, None, Some(7.7)),
            AcceleratorMemory::Unified { gtt_total_gib: 7.7 }
        );
        assert_eq!(
            classify_accelerator_memory(None, Some("gfx90c"), true, Some(&[0]), Some(7.7)),
            AcceleratorMemory::Unified { gtt_total_gib: 7.7 }
        );
        // The pool is unreadable too. `amd-smi` shipped no rows, so "run
        // `amd-smi metric --json`" -- what `Unknown` asks for -- is the one
        // remediation this host can never carry out.
        assert_eq!(
            classify_accelerator_memory(None, Some("gfx90c"), true, None, None),
            AcceleratorMemory::UnifiedMemoryUnreadable
        );
        // A mask that leaves no card is "no GPU is visible", not a pool and not
        // a reading failure.
        assert_eq!(
            classify_accelerator_memory(None, Some("gfx90c"), true, Some(&[]), Some(7.7)),
            AcceleratorMemory::None
        );
        // Nothing says this is an APU, so there is no second pool to reach for
        // and `amd-smi` really is the next step.
        assert_eq!(
            classify_accelerator_memory(None, Some("gfx1100"), true, None, None),
            AcceleratorMemory::Unknown
        );
        assert_eq!(
            classify_accelerator_memory(None, None, true, None, Some(7.7)),
            AcceleratorMemory::Unknown
        );
        assert_eq!(
            classify_accelerator_memory(None, Some("gfx90c"), false, None, Some(7.7)),
            AcceleratorMemory::None
        );
    }

    /// No VRAM telemetry and no evidence of an AMD GPU: there is nothing to
    /// allocate a model from, whatever aperture the host happens to expose.
    #[test]
    fn classify_accelerator_memory_reports_none_when_no_gpu_is_present() {
        for aperture in [None, Some(60.0)] {
            assert_eq!(
                classify_accelerator_memory(None, None, false, None, aperture),
                AcceleratorMemory::None,
                "aperture {aperture:?}"
            );
        }
    }

    /// The end-to-end half of the ticket, one layer above the classification:
    /// an APU whose aperture clears a recipe's minimum is `Degraded`, never
    /// `Ready` -- the pool is shared with the operating system, so the figure
    /// is a ceiling and nothing here measured what is free. The same host with
    /// only its carve-out to go on is refused outright, which is the answer
    /// this change exists to stop giving.
    #[test]
    fn an_apu_whose_pool_clears_the_minimum_is_degraded_not_ready() {
        let registry = rocm_core::builtin_model_recipe_registry();
        let recipe = registry
            .recipes
            .iter()
            .find(|recipe| {
                recipe.min_gpu_mem_gb.is_some_and(|min| min >= 8)
                    && recipe_engine_runs_everywhere(recipe)
            })
            .expect("the builtin registry ships a recipe with a real GPU-memory minimum");
        let minimum = f64::from(recipe.min_gpu_mem_gb.expect("a minimum"));

        let ask = |accelerator_memory| {
            assess_model_for_host(
                &recipe.canonical_model_id,
                &ModelCatalogSource::Available(&registry),
                &HostFacts {
                    accelerator_memory,
                    // Above any recipe's recommendation, so the system-RAM
                    // softening cannot be what produces `Degraded` below.
                    system_ram_gib: Some(4096.0),
                },
                None,
                None,
            )
        };

        let apu = ask(AcceleratorMemory::Unified {
            gtt_total_gib: minimum + 48.0,
        });
        assert_eq!(
            apu.verdict,
            rocm_core::model_readiness::ModelVerdict::Degraded,
            "a pool shared with the OS is a ceiling, not an allocation, so it cannot promise \
             READY: {apu:#?}"
        );
        assert_eq!(apu.available_gpu_memory_gib, Some(minimum + 48.0));

        // The premise: the same arithmetic on a dedicated card IS ready, so the
        // assertion above is about the shared pool and not about the model.
        assert_eq!(
            ask(AcceleratorMemory::Dedicated(minimum + 48.0)).verdict,
            rocm_core::model_readiness::ModelVerdict::Ready
        );

        // And a pool genuinely below the minimum still blocks: a ceiling the
        // driver will not raise is as firm a refusal as a small card.
        assert_eq!(
            ask(AcceleratorMemory::Unified {
                gtt_total_gib: minimum / 4.0,
            })
            .verdict,
            rocm_core::model_readiness::ModelVerdict::Blocked
        );
    }

    /// The listing takes an APU's measured pool, and carries that it is a
    /// shared one.
    ///
    /// Before this, the conversion matched `Dedicated` alone and dropped
    /// everything else to `None`, so a measured APU was indistinguishable from
    /// a machine nothing could read and its listing stayed unfiltered -- a
    /// 7.7 GiB host offered 17-to-62 GiB models. Both halves are asserted
    /// because either one alone is wrong: the figure without the flag renders a
    /// shared ceiling as though it were dedicated VRAM.
    #[test]
    fn the_listing_weighs_an_apu_against_its_pool_and_says_the_pool_is_shared() {
        assert_eq!(
            ListingGpuMemory::from_accelerator(AcceleratorMemory::Unified { gtt_total_gib: 7.7 }),
            Some(ListingGpuMemory {
                total_gib: 7.7,
                is_shared_pool: true,
            })
        );
    }

    /// A discrete card's VRAM is carried unflagged, so the shared-memory
    /// caveat cannot appear on a machine it is false of.
    #[test]
    fn the_listing_does_not_call_a_discrete_card_shared() {
        assert_eq!(
            ListingGpuMemory::from_accelerator(AcceleratorMemory::Dedicated(16.0)),
            Some(ListingGpuMemory {
                total_gib: 16.0,
                is_shared_pool: false,
            })
        );
    }

    /// Every host the classifier could not put a figure on leaves the listing
    /// unfiltered, and `UnifiedMemoryUnreadable` is the one that matters here:
    /// it is an APU, so a conversion keyed on "is this an APU" rather than on
    /// "was it measured" would narrow it against a number nobody read. The
    /// other two are the pre-existing contract, asserted alongside so a change
    /// that narrows them cannot pass.
    #[test]
    fn the_listing_narrows_nothing_on_a_host_that_was_never_measured() {
        for accelerator in [
            AcceleratorMemory::UnifiedMemoryUnreadable,
            AcceleratorMemory::Unknown,
            AcceleratorMemory::None,
        ] {
            assert_eq!(
                ListingGpuMemory::from_accelerator(accelerator),
                None,
                "{accelerator:?} was never measured, so it cannot narrow a listing"
            );
        }
    }

    /// An APU paired with a discrete card (more than one GPU reported) keeps
    /// the discrete card's warning meaningful, per `vram_capacity_is_meaningful`
    /// -- the multi-GPU case cannot attribute the gfx target to one ordinal, so
    /// it is never treated as the unified-memory case even when the target
    /// looks like an APU family.
    #[test]
    fn classify_accelerator_memory_treats_multi_gpu_as_dedicated_even_with_apu_gfx_target() {
        let vram = [
            GpuVramUsage {
                index: 0,
                used_mb: 1024,
                total_mb: 4096,
            },
            GpuVramUsage {
                index: 1,
                used_mb: 2048,
                total_mb: 8192,
            },
        ];
        let result = classify_accelerator_memory(Some(&vram), Some("gfx1151"), true, None, None);
        assert_eq!(result, AcceleratorMemory::Dedicated(8.0));
    }

    /// The defect a reviewer caught: `rocm serve` pins exactly one GPU
    /// ordinal, never the sum of every card, so summing VRAM across GPUs can
    /// report a model READY when it would OOM on every individual card. On an
    /// 8x192 GiB host a sum of ~1536 GiB would clear even the largest curated
    /// recipe's minimum; the true per-card figure (192 GiB) is what the
    /// verdict must compare against. Were this still summing, the assertion
    /// below would see `Dedicated(1536.0)`, not `Dedicated(192.0)`.
    #[test]
    fn classify_accelerator_memory_takes_the_largest_card_not_the_sum() {
        let vram: Vec<GpuVramUsage> = (0..8)
            .map(|index| GpuVramUsage {
                index,
                used_mb: 0,
                total_mb: 192 * 1024,
            })
            .collect();
        let result = classify_accelerator_memory(Some(&vram), Some("gfx942"), true, None, None);
        assert_eq!(
            result,
            AcceleratorMemory::Dedicated(192.0),
            "a homogeneous 8-GPU host must report one card's capacity, not the sum of all \
             eight, or a model that OOMs on every card reads READY: {result:?}"
        );
    }

    /// A `HIP_VISIBLE_DEVICES`-style mask hides a GPU from `rocm serve` the
    /// same way it hides one from auto-selection (see
    /// `select_auto_gpu_index`'s own mask handling) -- but `amd-smi` enumerates
    /// at the driver level and knows nothing about that mask, so its rows
    /// still include the hidden card. Narrowing by `usable_indices` is what
    /// keeps a masked-out GPU's capacity from inflating the verdict for a
    /// model that could never actually land on it.
    #[test]
    fn classify_accelerator_memory_ignores_a_gpu_masked_out_by_the_visibility_filter() {
        let vram = [
            GpuVramUsage {
                index: 0,
                used_mb: 0,
                total_mb: 8 * 1024,
            },
            GpuVramUsage {
                index: 1,
                used_mb: 0,
                total_mb: 192 * 1024,
            },
        ];
        // Only index 0 is visible: the 192 GiB card at index 1 is masked out.
        let result =
            classify_accelerator_memory(Some(&vram), Some("gfx942"), true, Some(&[0]), None);
        assert_eq!(
            result,
            AcceleratorMemory::Dedicated(8.0),
            "a masked-out GPU's VRAM must not count toward the verdict: {result:?}"
        );
    }

    /// A mask that hides every card is "no GPU is visible", not a card with no
    /// memory: the fold over the visible rows used to start from 0.0 and report
    /// `Dedicated(0.0)`, which a verdict printed as a measured "0 MiB".
    #[test]
    fn classify_accelerator_memory_reports_none_when_the_mask_leaves_no_gpu() {
        let vram = [
            GpuVramUsage {
                index: 0,
                used_mb: 0,
                total_mb: 24 * 1024,
            },
            GpuVramUsage {
                index: 1,
                used_mb: 0,
                total_mb: 8 * 1024,
            },
        ];
        // `HIP_VISIBLE_DEVICES=""`: no usable device at all.
        assert_eq!(
            classify_accelerator_memory(Some(&vram), Some("gfx942"), true, Some(&[]), None),
            AcceleratorMemory::None
        );
        // A mask naming only a device `amd-smi` has no row for.
        assert_eq!(
            classify_accelerator_memory(Some(&vram), Some("gfx942"), true, Some(&[5]), None),
            AcceleratorMemory::None
        );
        // Unchanged: no mask, and a mask that leaves a card.
        assert_eq!(
            classify_accelerator_memory(Some(&vram), Some("gfx942"), true, None, None),
            AcceleratorMemory::Dedicated(24.0)
        );
        assert_eq!(
            classify_accelerator_memory(Some(&vram), Some("gfx942"), true, Some(&[1]), None),
            AcceleratorMemory::Dedicated(8.0)
        );
    }

    /// The end-to-end proof, one layer above `classify_accelerator_memory`'s own
    /// unit tests: not just that the function picks the right number, but that
    /// picking the wrong one would have changed the verdict a user actually
    /// sees. Two 8 GiB cards sum to 16 GiB, comfortably above `qwen3.5-4b`'s 12
    /// GiB minimum -- a verdict built on the sum would read READY, and `rocm
    /// serve` pins exactly one ordinal, so that model would OOM on every card
    /// this host has. No single card clears 12 GiB, so the correct verdict is
    /// BLOCKED. Were `classify_accelerator_memory` still summing, this would
    /// observe `Ready`, not `Blocked`.
    #[test]
    fn a_host_whose_vram_sum_clears_the_minimum_but_no_single_card_does_is_blocked_not_ready() {
        let vram = [
            GpuVramUsage {
                index: 0,
                used_mb: 0,
                total_mb: 8 * 1024,
            },
            GpuVramUsage {
                index: 1,
                used_mb: 0,
                total_mb: 8 * 1024,
            },
        ];
        let accelerator_memory =
            classify_accelerator_memory(Some(&vram), Some("gfx942"), true, None, None);
        // Premise check: if this is ever 16.0 (the sum) instead of 8.0 (the
        // largest single card), the scenario below no longer tests what it
        // claims to.
        assert_eq!(accelerator_memory, AcceleratorMemory::Dedicated(8.0));

        let host = HostFacts {
            accelerator_memory,
            system_ram_gib: Some(1024.0),
        };
        let registry = rocm_core::builtin_model_recipe_registry();
        let report = assess_model_for_host(
            "qwen3.5-4b",
            &ModelCatalogSource::Available(&registry),
            &host,
            None,
            None,
        );
        assert_eq!(
            report.verdict,
            rocm_core::model_readiness::ModelVerdict::Blocked,
            "qwen3.5-4b needs 12 GiB; two 8 GiB cards sum to 16 GiB (which would clear it) but \
             no single card does (8 GiB each) -- the verdict must be BLOCKED, not READY, or \
             `rocm serve` would pin one 8 GiB card to a model that does not fit on it: {report:#?}"
        );
    }

    /// `has_amd_gpu` is `false` on a WSL examination as the probe returns it
    /// (the probes that set it are skipped there), and what the WSL host's
    /// display adapter says is not what ROCm can enumerate, so
    /// `host_accelerator_memory` must read `rocm_sees_gpu` instead on a WSL
    /// host -- and only a confirmed `Some(false)` counts as
    /// "no GPU"; `None` means rocminfo was absent, which is not evidence of
    /// anything, per the same reasoning `fix-wsl-6-host-driver-too-old` in
    /// `diagnose/wsl.rs` already uses.
    #[test]
    fn examination_reports_amd_gpu_reads_rocm_sees_gpu_on_wsl() {
        let wsl_examination = |rocm_sees_gpu: Option<bool>| rocm_core::Examination {
            is_wsl: true,
            wsl: Some(rocm_core::examine::WslFacts {
                rocm_sees_gpu,
                ..Default::default()
            }),
            ..rocm_core::Examination::default()
        };

        assert!(
            !examination_reports_amd_gpu(&wsl_examination(Some(false))),
            "rocminfo positively enumerating no device must read as no GPU"
        );
        assert!(
            examination_reports_amd_gpu(&wsl_examination(Some(true))),
            "rocminfo positively enumerating a device must read as a GPU present"
        );
        assert!(
            examination_reports_amd_gpu(&wsl_examination(None)),
            "rocminfo absent (the question went unasked) must not read as a confident no"
        );
    }

    /// Off WSL, the bare-metal probes are what set `has_amd_gpu`, so this must
    /// keep using it rather than a WSL-only signal that was never populated.
    #[test]
    fn examination_reports_amd_gpu_reads_has_amd_gpu_off_wsl() {
        let mut examination = rocm_core::Examination::default();
        assert!(!examination_reports_amd_gpu(&examination));
        examination.has_amd_gpu = true;
        assert!(examination_reports_amd_gpu(&examination));
    }
}
