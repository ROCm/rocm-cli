// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Where a GGUF header comes from: a local file, or a Hugging Face repository
//! read by HTTP range requests.
//!
//! A remote file is found by one repository-listing request (plus a `HEAD`
//! request for a file the listing does not size), then read in windows.
//! [`GgufSource::probe_quantizations`] also reads a header for each quantization of a
//! repository, the listing and every header sharing one deadline.
//!
//! The point of the range reader is that a model's *shape* is in the first few
//! megabytes of a file that may be tens of gigabytes. [`RangedReader`] presents
//! the remote file as `Read + Seek` and fetches it in 4 MiB windows on demand, so
//! [`crate::gguf::parse_gguf_header`] stops reading where the header ends and
//! the weights are never requested. A server that ignores `Range` is refused
//! rather than streamed, because streaming it is exactly the download this
//! exists to avoid.

use crate::gguf::GgufHeader;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How much of the remote file one request asks for.
const WINDOW_BYTES: u64 = 4 * 1024 * 1024;
/// The most a header read may fetch in total. Real headers are a few megabytes
/// (mostly the tokenizer); a read that goes beyond this is not reading a header.
const MAX_FETCH_BYTES: u64 = crate::gguf::MAX_HEADER_BYTES;
/// A repository listing larger than this is not read.
const MAX_LISTING_BYTES: u64 = 16 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_TIMEOUT: Duration = Duration::from_mins(1);
/// How long listing a repository and reading a header may take in all. The
/// per-request timeout alone would let sixteen slow windows hold the command for
/// sixteen minutes.
///
/// Public because the figure is prose a user reads before running the command
/// -- `rocm diagnose --help` under `--model`, the README, `docs/manual-testing.md`
/// -- and a doc comment cannot interpolate a constant, so those copies are
/// literals that nothing but a test holds to this value. The two tests that do
/// are `the_readme_spells_the_read_budget_as_the_constant_sets_it` here and
/// `the_model_help_states_the_budget_the_repository_read_shares` in
/// `apps/rocm/src/cli.rs`.
pub const TOTAL_BUDGET: Duration = Duration::from_mins(2);
const DEFAULT_HUB: &str = "https://huggingface.co";
/// The most quantizations one repository probe reads a header for.
///
/// A GGUF repository publishes a dozen or so; each header is its own range
/// read, so an unbounded loop over a repository with a hundred files would make
/// a hundred requests. The ones past this are reported as not estimated, with
/// the reason, rather than left out.
pub const MAX_PROBED_QUANTIZATIONS: usize = 12;

/// A model reference that names a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufRef {
    /// A path on this machine.
    Local(PathBuf),
    /// `owner/repo` on Hugging Face, with the quantization label or file name
    /// after a colon. The variant is optional because a reference without one
    /// names the whole repository, which is answered for every quantization in
    /// it ([`GgufSource::probe_quantizations`]) rather than as one file.
    Hub {
        owner: String,
        repo: String,
        variant: Option<String>,
    },
}

/// Whether a string is a safe Hugging Face path component: the charset of
/// `is_safe_hf_component` in the lemonade engine, which is what `rocm serve`
/// applies to `owner/repo:variant`, so a reference serve would refuse is not sent
/// to the hub either.
fn is_safe_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && component
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Whether a string is a valid `:variant`: a quantization label, or a file name
/// ending in `.gguf` that may carry a repository sub-directory
/// (`dir/model-Q4_K_M.gguf`), which is the only way to name one of two files that
/// share a name in different directories. `rocm serve` takes no `/` in a variant;
/// here it is safe because every segment is checked and the whole is sent to the
/// hub as percent-encoded path segments, never to the filesystem.
///
/// A file name may also carry `+`, which hub file names do (`m+x-Q4_K_M.gguf`):
/// it reaches the hub percent-encoded, so it is as safe as the other characters,
/// and refusing it would leave such a file impossible to name exactly.
pub(crate) fn is_safe_variant(variant: &str) -> bool {
    if is_safe_component(variant) {
        return true;
    }
    let file_component = |component: &str| is_safe_component(&component.replace('+', "_"));
    variant.to_ascii_lowercase().ends_with(".gguf")
        && variant.split('/').count() <= 8
        && variant.split('/').all(file_component)
}

/// Read a model reference as a GGUF file, if it is shaped like one.
///
/// A file that exists on this machine is that file, whatever its name looks
/// like. Otherwise `owner/repo:variant` is a Hugging Face repository, a name
/// ending in `.gguf` is a local path (that does not exist, so it is reported as
/// not openable rather than sent to the hub), and a bare `owner/repo` is the
/// repository itself, which [`GgufSource::probe_quantizations`] answers for
/// every quantization in it. Returns `None` for names, aliases and anything
/// else, so a catalog model never reaches this module.
#[must_use]
pub fn parse_gguf_ref(model_ref: &str) -> Option<GgufRef> {
    parse_gguf_ref_with(model_ref, &|path| path.is_file())
}

/// [`parse_gguf_ref`] with the "does this file exist" question answered by the
/// caller, so a test can say a path exists without a working directory to put it
/// in.
fn parse_gguf_ref_with(model_ref: &str, is_file: &dyn Fn(&Path) -> bool) -> Option<GgufRef> {
    let trimmed = model_ref.trim();
    if trimmed.is_empty() {
        return None;
    }
    if is_file(Path::new(trimmed)) {
        return Some(GgufRef::Local(PathBuf::from(trimmed)));
    }
    let is_gguf_name = |name: &str| name.to_ascii_lowercase().ends_with(".gguf");
    if let Some((repo_path, variant)) = trimmed.split_once(':')
        && let Some((owner, repo)) = repo_path.split_once('/')
        && is_safe_component(owner)
        && is_safe_component(repo)
        && is_safe_variant(variant)
    {
        return Some(GgufRef::Hub {
            owner: owner.to_owned(),
            repo: repo.to_owned(),
            variant: Some(variant.to_owned()),
        });
    }
    if is_gguf_name(trimmed) {
        return Some(GgufRef::Local(PathBuf::from(trimmed)));
    }
    let (owner, repo) = trimmed.split_once('/')?;
    (is_safe_component(owner) && is_safe_component(repo)).then(|| GgufRef::Hub {
        owner: owner.to_owned(),
        repo: repo.to_owned(),
        variant: None,
    })
}

/// A file of a Hugging Face repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubFile {
    pub name: String,
    /// The size the listing reported; `None` when it did not.
    pub size: Option<u64>,
}

fn is_boundary(c: Option<char>, extra: &[char]) -> bool {
    c.is_none_or(|c| matches!(c, '-' | '.' | '/') || extra.contains(&c))
}

/// Whether `label` appears in `name` as a whole quantization label: bounded by
/// separators, so `Q4_0` does not match `Q4_0_4_4`.
fn has_label(name: &str, label: &str) -> bool {
    let name = name.to_ascii_lowercase();
    let label = label.to_ascii_lowercase();
    name.match_indices(&label).any(|(start, _)| {
        let before = name[..start].chars().next_back();
        let after = name[start + label.len()..].chars().next();
        is_boundary(before, &['_']) && is_boundary(after, &[])
    })
}

/// A name that matches only multimodal projectors, which are not models.
///
/// Raised by [`select_gguf_file`] as a typed error so a caller can tell it from
/// a file that could not be found or read, and offer one of `models` instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectorNamed {
    /// What the user named, as they wrote it.
    pub variant: String,
    /// The projector file or files that name matched, by full name in the
    /// repository: what the user actually pointed at.
    pub projectors: Vec<String>,
    /// The repository's model files (every GGUF that is not a projector), by
    /// full name.
    pub models: Vec<String>,
}

impl std::fmt::Display for ProjectorNamed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Capped as `names_for_error` caps a listing; `models` itself stays
        // complete.
        const SHOWN: usize = 8;
        let models = if self.models.is_empty() {
            "none: every GGUF file in it is a projector".to_owned()
        } else {
            let mut shown: Vec<&str> = self.models.iter().take(SHOWN).map(String::as_str).collect();
            if self.models.len() > SHOWN {
                shown.push("...");
            }
            shown.join(", ")
        };
        let mut named: Vec<String> = self
            .projectors
            .iter()
            .take(SHOWN)
            .map(|name| format!("`{name}`"))
            .collect();
        if self.projectors.len() > SHOWN {
            named.push("...".to_owned());
        }
        let named = named.join(", ");
        let is = if self.projectors.len() == 1 {
            "is a multimodal projector"
        } else {
            "are multimodal projectors"
        };
        write!(
            f,
            "{named} {is} (mmproj), not a language model, so `{}` cannot be estimated; name \
             the model's own GGUF file or its quantization (the repository's models: {models})",
            self.variant
        )
    }
}

impl std::error::Error for ProjectorNamed {}

/// Whether a GGUF file name is a multimodal projector (`mmproj`, in any case),
/// which ships beside a vision model and is not a language model itself.
#[must_use]
pub fn names_projector(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mmproj")
}

/// Pick the GGUF file a `variant` names out of a repository's files.
///
/// An exact file name, or a quantization label as `rocm serve` takes it. Never
/// picks between two quantizations: a label that matches several files is an
/// error listing them, except that the shards of one split model resolve to
/// their first shard. A multimodal projector (`mmproj` in its name, in any
/// case) is not a model: it is never picked, and a file name that matches only
/// projectors is refused as naming one ([`ProjectorNamed`]) rather than
/// reported as missing. A quantization label that matches only a projector is
/// reported as matching nothing.
///
/// # Errors
///
/// When nothing matches, the match is ambiguous, or the file named is a
/// projector.
pub fn select_gguf_file<'a>(files: &'a [HubFile], variant: &str) -> Result<&'a HubFile> {
    let is_projector = |file: &HubFile| names_projector(&file.name);
    let all_ggufs: Vec<&HubFile> = files
        .iter()
        .filter(|file| file.name.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    let ggufs: Vec<&HubFile> = all_ggufs
        .iter()
        .copied()
        .filter(|file| !is_projector(file))
        .collect();
    let matches: Vec<&HubFile> = if variant.to_ascii_lowercase().ends_with(".gguf") {
        // A name is unique in a repository, so one that matches in full is the
        // file asked for, even where another file in a directory has the same
        // last component (`m.gguf` at the root, `dir/m.gguf` below it). Searched
        // over every GGUF, projectors included, so that naming one is answered
        // for what it is.
        let exact: Vec<&HubFile> = all_ggufs
            .iter()
            .copied()
            .filter(|file| file.name == variant)
            .collect();
        let named = if exact.is_empty() {
            all_ggufs
                .iter()
                .copied()
                .filter(|file| file.name.rsplit('/').next() == Some(variant))
                .collect()
        } else {
            exact
        };
        // A projector named this way is not the model asked for. Where the name
        // also matches a model (a bare name both share), the model is the
        // answer; where it matches only projectors, the user is told what they
        // named rather than that it is missing.
        let models: Vec<&HubFile> = named
            .iter()
            .copied()
            .filter(|file| !is_projector(file))
            .collect();
        if models.is_empty() && !named.is_empty() {
            return Err(anyhow::Error::new(ProjectorNamed {
                variant: variant.to_owned(),
                projectors: named.iter().map(|file| file.name.clone()).collect(),
                models: ggufs.iter().map(|file| file.name.clone()).collect(),
            }));
        }
        models
    } else {
        ggufs
            .iter()
            .copied()
            .filter(|file| has_label(&file.name, variant))
            .collect()
    };
    match matches.as_slice() {
        [only] => Ok(only),
        // The repository's GGUF files are listed with the projectors among them,
        // marked as such, rather than left out (up to eight, then `...`).
        [] => bail!(
            "no GGUF file matching `{variant}` in the repository (it has: {})",
            names_for_error_marking_projectors(&all_ggufs)
        ),
        several => first_shard_of_one_set(several).ok_or_else(|| {
            anyhow!(
                "`{variant}` matches several files ({}); name one exactly, as \
                 `owner/repo:file.gguf` (or `owner/repo:dir/file.gguf` when the name is not \
                 unique)",
                names_for_error(several)
            )
        }),
    }
}

/// Split a shard's name `<stem>-00002-of-00004.gguf` into what the shards of one
/// model share (the stem and the total) and the shard's own index.
fn shard_parts(name: &str) -> Option<(String, u32)> {
    let of = name.rfind("-of-")?;
    let digits = |text: &str| -> Option<u32> {
        (text.len() == 5 && text.bytes().all(|b| b.is_ascii_digit()))
            .then(|| text.parse().ok())
            .flatten()
    };
    let index_start = of.checked_sub(5)?;
    let index = digits(name.get(index_start..of)?)?;
    let stem = name.get(..index_start)?.strip_suffix('-')?;
    let rest = name.get(of + 4..)?;
    let total_end = rest.find('.').unwrap_or(rest.len());
    let total = digits(rest.get(..total_end)?)?;
    Some((format!("{stem}|{total}|{}", &rest[total_end..]), index))
}

/// The first shard, when every candidate is a shard of the same split model.
/// Shards that belong to different models (two sets under one label) are
/// ambiguous, not one model: taking "the" first shard would size the wrong one.
fn first_shard_of_one_set<'a>(candidates: &[&'a HubFile]) -> Option<&'a HubFile> {
    let parts: Vec<(String, u32)> = candidates
        .iter()
        .map(|file| shard_parts(&file.name))
        .collect::<Option<_>>()?;
    let set = &parts.first()?.0;
    if parts.iter().any(|(other, _)| other != set) {
        return None;
    }
    candidates
        .iter()
        .zip(&parts)
        .find(|(_, (_, index))| *index == 1)
        .map(|(file, _)| *file)
}

/// [`names_for_error`], with each multimodal projector marked as one.
fn names_for_error_marking_projectors(files: &[&HubFile]) -> String {
    const SHOWN: usize = 8;
    let mut names: Vec<String> = files
        .iter()
        .take(SHOWN)
        .map(|file| {
            if names_projector(&file.name) {
                format!("{} (multimodal projector)", file.name)
            } else {
                file.name.clone()
            }
        })
        .collect();
    if files.len() > SHOWN {
        names.push("...".to_owned());
    }
    if names.is_empty() {
        "no GGUF files".to_owned()
    } else {
        names.join(", ")
    }
}

fn names_for_error(files: &[&HubFile]) -> String {
    const SHOWN: usize = 8;
    let mut names: Vec<&str> = files.iter().take(SHOWN).map(|f| f.name.as_str()).collect();
    if files.len() > SHOWN {
        names.push("...");
    }
    if names.is_empty() {
        "no GGUF files".to_owned()
    } else {
        names.join(", ")
    }
}

/// The language-model GGUFs of a repository, one entry per quantization,
/// smallest first.
///
/// Multimodal projectors are left out ([`names_projector`]): they are not
/// language models, so there is nothing to size them against. The shards of one
/// split model collapse to their lowest-numbered shard, so a four-way split is
/// one entry rather than four. A file the listing did not size sorts last,
/// because its size is only learnt by asking for it.
///
/// Smallest first is also the order [`LiveGgufSource::probe_quantizations`]
/// reads headers in: a run the budget cuts short then answers a contiguous run
/// of the smallest quantizations, which are the ones a host that cannot take
/// the whole repository is most likely to be able to run.
#[must_use]
pub fn repository_quantizations(files: &[HubFile]) -> Vec<HubFile> {
    let mut singles: Vec<HubFile> = Vec::new();
    let mut sets: BTreeMap<String, (u32, HubFile)> = BTreeMap::new();
    for file in files
        .iter()
        .filter(|file| file.name.to_ascii_lowercase().ends_with(".gguf"))
        .filter(|file| !names_projector(&file.name))
    {
        match shard_parts(&file.name) {
            Some((set, index)) => {
                let lowest = sets.entry(set).or_insert_with(|| (index, file.clone()));
                if index < lowest.0 {
                    *lowest = (index, file.clone());
                }
            }
            None => singles.push(file.clone()),
        }
    }
    let mut all = singles;
    all.extend(sets.into_values().map(|(_, file)| file));
    all.sort_by(|left, right| {
        left.size
            .is_none()
            .cmp(&right.size.is_none())
            .then(left.size.cmp(&right.size))
            .then_with(|| left.name.cmp(&right.name))
    });
    all
}

/// Why a quantization of a repository has no header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotProbed {
    /// The shared deadline passed before this file's header was read.
    BudgetSpent,
    /// The repository holds more quantizations than one command reads
    /// ([`MAX_PROBED_QUANTIZATIONS`]).
    TooManyQuantizations,
    /// The header was asked for and could not be read.
    Unreadable,
}

/// What reading one quantization's header found.
#[derive(Debug)]
pub enum QuantProbeOutcome {
    /// The header, read inside the budget.
    Read(Box<GgufHeader>),
    /// No header, and why not, in words.
    NotRead { reason: NotProbed, detail: String },
}

/// One quantization of a repository, as a probe found it.
#[derive(Debug)]
pub struct QuantProbe {
    /// The GGUF file in the repository, by full name.
    pub file: String,
    /// The size of the whole file in bytes, when it is known: from the listing,
    /// or from the `HEAD` the probe sent when the listing left it out. `None`
    /// for a file that was never reached.
    pub size: Option<u64>,
    pub outcome: QuantProbeOutcome,
}

/// Every language-model GGUF of a repository, each with its header or the
/// reason it has none.
#[derive(Debug)]
pub struct RepositoryProbe {
    /// One entry per quantization, smallest first, as
    /// [`repository_quantizations`] ordered them.
    pub quants: Vec<QuantProbe>,
    /// How many GGUF files of the repository are multimodal projectors, which
    /// are not language models and are left out of `quants`. Counted so a
    /// repository with nothing to size can say which kind of nothing it has.
    pub projectors: usize,
}

/// `Read + Seek`, as one object-safe trait.
pub trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

/// A GGUF that has been opened for header reading.
pub struct OpenedGguf {
    pub reader: Box<dyn ReadSeek>,
    /// The size of the whole file, in bytes.
    pub size: u64,
    /// What to call the file in a report.
    pub description: String,
}

/// A buffered reader whose relative seeks stay inside its buffer where they can.
///
/// The header parser skips every string it does not keep with a relative seek,
/// and a vocabulary is 128k to 262k of them. `BufReader::seek` drops the buffer
/// every time, so each skip became a syscall and the next read a refill: a
/// 300k-token header took seconds to read from disk. `seek_relative` keeps the
/// buffer when the target is inside it. The position is tracked here, because
/// a relative seek has to know where it lands to report it, and `BufReader`'s
/// own `stream_position` would ask the file, which is a seek too.
struct RelativeSeekBuf<R> {
    inner: BufReader<R>,
    /// Where the next read starts, from the start of the stream.
    position: u64,
}

impl<R> RelativeSeekBuf<R> {
    /// Over a stream positioned at its start.
    const fn new(inner: BufReader<R>) -> Self {
        Self { inner, position: 0 }
    }
}

impl<R: Read> Read for RelativeSeekBuf<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let read = self.inner.read(buf)?;
        self.position += read as u64;
        Ok(read)
    }
}

impl<R: Read + Seek> Seek for RelativeSeekBuf<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match pos {
            SeekFrom::Current(offset) => {
                let target = self.position.checked_add_signed(offset).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "seek before the start")
                })?;
                self.inner.seek_relative(offset)?;
                self.position = target;
            }
            other => self.position = self.inner.seek(other)?,
        }
        Ok(self.position)
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.position)
    }
}

/// Opens a GGUF named by a [`GgufRef`]. A trait so the estimate can be tested
/// without a network, and so the one real implementation is the only place that
/// reaches for one.
pub trait GgufSource {
    /// # Errors
    ///
    /// When the file cannot be found or reached, or (for a hub file named by
    /// its file name) is a multimodal projector: then the error is a
    /// [`ProjectorNamed`], which a caller can downcast to.
    fn open(&self, reference: &GgufRef) -> Result<OpenedGguf>;

    /// Read a GGUF header for each quantization a repository publishes, under
    /// one shared budget.
    ///
    /// A header per file, never one header reused with the others' sizes: the
    /// weights are the file's size less *its* header, and the input embedding
    /// is clamped against *its* next tensor, so a borrowed header would state
    /// another file's breakdown with this file's confidence. A quantization the
    /// budget or [`MAX_PROBED_QUANTIZATIONS`] left unread comes back as
    /// [`QuantProbeOutcome::NotRead`] with the reason, never as a guess.
    ///
    /// # Errors
    ///
    /// When the repository itself cannot be listed. A file that could not be
    /// read is an entry of the answer, not an error.
    fn probe_quantizations(&self, _owner: &str, _repo: &str) -> Result<RepositoryProbe> {
        bail!("this model source does not read Hugging Face repositories")
    }
}

/// The real source: the local filesystem and Hugging Face.
#[derive(Debug, Clone)]
pub struct LiveGgufSource {
    hub: String,
    /// How long listing a repository and reading a header may take in all.
    budget: Duration,
}

impl Default for LiveGgufSource {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveGgufSource {
    /// Uses `HF_ENDPOINT` as the Hugging Face base URL when it is set (the
    /// variable the Hugging Face tooling reads), else `https://huggingface.co`.
    #[must_use]
    pub fn new() -> Self {
        let hub = std::env::var("HF_ENDPOINT")
            .ok()
            .map(|value| value.trim().trim_end_matches('/').to_owned())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_HUB.to_owned());
        Self {
            hub,
            budget: TOTAL_BUDGET,
        }
    }

    /// A source against an explicit hub base URL.
    #[cfg(test)]
    #[must_use]
    pub fn with_hub(hub: &str) -> Self {
        Self {
            hub: hub.trim_end_matches('/').to_owned(),
            budget: TOTAL_BUDGET,
        }
    }

    /// The same source with a different total budget.
    ///
    /// [`TOTAL_BUDGET`] is sized for a command the user ran to get this answer
    /// and is waiting on. A caller reading a header as a best-effort step in
    /// front of something else — where failing costs nothing but the better
    /// answer — wants a far shorter one, so that an unreachable hub cannot hold
    /// its real work for two minutes. Tests also use it to show the reader is
    /// bound by the deadline `open` sets rather than by a fresh one.
    #[must_use]
    pub const fn with_budget(mut self, budget: Duration) -> Self {
        self.budget = budget;
        self
    }

    fn agent() -> ureq::Agent {
        // The same User-Agent the CLI's other downloads send. The agent follows
        // no redirect itself: [`send`] does, so that it can refuse one that
        // leaves https for plain http.
        ureq::AgentBuilder::new()
            .user_agent("rocm-cli")
            .redirects(0)
            .timeout_connect(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .build()
    }

    /// Where one file of a repository is fetched from: each path segment
    /// percent-encoded, never handed to the filesystem.
    fn hub_file_url(&self, owner: &str, repo: &str, name: &str) -> String {
        let path: Vec<String> = name
            .split('/')
            .map(crate::report_delivery::percent_encode)
            .collect();
        format!(
            "{}/{owner}/{repo}/resolve/main/{}",
            self.hub,
            path.join("/")
        )
    }

    /// Read one quantization's header, and the size it was sized against. The
    /// failure says whether the shared budget stopped the read or the file
    /// could not be read at all.
    fn read_one_header(
        &self,
        agent: &ureq::Agent,
        owner: &str,
        repo: &str,
        file: &HubFile,
        deadline: Instant,
    ) -> std::result::Result<(GgufHeader, u64), HubFailure> {
        let url = self.hub_file_url(owner, repo, &file.name);
        // The listing carries a size for a file the hub stores whole; if it
        // left one out, the file's own headers say -- at the cost of one more
        // request from the same budget.
        let size = match file.size {
            Some(size) => size,
            None => head_size(agent, &url, deadline)?,
        };
        let mut reader = RangedReader::new(agent.clone(), url, size).with_deadline(deadline);
        match crate::gguf::parse_gguf_header(&mut reader) {
            Ok(header) => Ok((header, size)),
            // Bytes that are not a GGUF header are the file's own answer, and
            // stay that whether the parse finished with the budget to spare or
            // with it long gone. Only a window the reader never got hold of
            // can be the budget, and the reader is the one that knows.
            Err(error) => {
                let error = anyhow!("the GGUF header could not be read: {error}");
                Err(if reader.stopped_by_the_budget() {
                    HubFailure::budget(error)
                } else {
                    HubFailure::unreadable(error)
                })
            }
        }
    }

    fn list_files(
        &self,
        agent: &ureq::Agent,
        owner: &str,
        repo: &str,
        deadline: Instant,
    ) -> Result<Vec<HubFile>> {
        let url = format!("{}/api/models/{owner}/{repo}?blobs=true", self.hub);
        let response = send(
            agent,
            "GET",
            &url,
            deadline,
            None,
            &format!("`{owner}/{repo}`"),
        )?;
        let mut text = Vec::new();
        // One byte past the cap, so a listing that is exactly too long is told
        // apart from one that fits instead of being cut short and misread as bad
        // JSON. Read as bytes: the cut can fall inside a multi-byte character,
        // and reading it as text would report that, not the size.
        response
            .into_reader()
            .take(MAX_LISTING_BYTES + 1)
            .read_to_end(&mut text)
            .with_context(|| format!("could not read the file list of `{owner}/{repo}`"))?;
        if text.len() as u64 > MAX_LISTING_BYTES {
            bail!(
                "the file list of `{owner}/{repo}` is larger than {} MiB, which is not read",
                MAX_LISTING_BYTES / (1024 * 1024)
            );
        }
        let body: Value = serde_json::from_slice(&text)
            .with_context(|| format!("the file list of `{owner}/{repo}` was not JSON"))?;
        let siblings = body
            .get("siblings")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("the file list of `{owner}/{repo}` has no `siblings`"))?;
        // A name the hub lists is put into a request path, so a name that could
        // climb out of the repository (`..`), or hide in a terminal (a control,
        // bidirectional or zero-width character), is dropped here rather than
        // offered, requested or printed.
        // A real repository has none; a hostile mirror is what could.
        Ok(siblings
            .iter()
            .filter_map(|sibling| {
                let name = sibling.get("rfilename")?.as_str()?;
                is_safe_listed_name(name).then(|| HubFile {
                    name: name.to_owned(),
                    size: sibling.get("size").and_then(Value::as_u64),
                })
            })
            .collect())
    }
}

/// Whether a file name from a repository listing may be requested and shown: no
/// empty, `.` or `..` path segment, and no character that changes how a terminal
/// shows the text around it, or that it does not show at all:
/// `terminal::is_display_altering` decides which.
fn is_safe_listed_name(name: &str) -> bool {
    !name.is_empty()
        && !name.chars().any(crate::terminal::is_display_altering)
        && name
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

fn describe_http_error(error: &ureq::Error, what: &str) -> anyhow::Error {
    match error {
        // The hub answers 401 for a repository that does not exist as well as
        // for one that is gated or private, so the two cannot be told apart. No
        // token is ever sent, so authentication is not something to offer.
        ureq::Error::Status(401 | 403 | 404, _) => anyhow!(
            "{what} was not found, or its repository is gated or private; no token is sent, so \
             only public repositories can be read"
        ),
        ureq::Error::Status(code, _) => anyhow!("the hub answered {code} for {what}"),
        ureq::Error::Transport(transport) => {
            anyhow!("could not reach the hub for {what}: {transport}")
        }
    }
}

/// What to say when a path that does not exist is shaped like a file in a Hugging
/// Face repository (`owner/repo/dir/file.gguf`): the hub form of the same name.
/// Empty for anything else.
fn hub_hint(path: &Path) -> String {
    let Some(text) = path.to_str() else {
        return String::new();
    };
    let parts: Vec<&str> = text.split('/').collect();
    if path.is_absolute()
        || parts.len() < 3
        || !text.to_ascii_lowercase().ends_with(".gguf")
        || !parts.iter().all(|part| is_safe_component(part))
    {
        return String::new();
    }
    format!(
        " (if you meant a file in a Hugging Face repository, write it `{}/{}:{}`, with a colon \
         after the repository)",
        parts[0],
        parts[1],
        parts[2..].join("/")
    )
}

impl GgufSource for LiveGgufSource {
    fn open(&self, reference: &GgufRef) -> Result<OpenedGguf> {
        match reference {
            GgufRef::Local(path) => {
                // Checked before opening: opening a named pipe blocks until
                // something writes to it, and a directory opens and then fails
                // on its first read.
                let metadata = std::fs::metadata(path).with_context(|| {
                    format!("could not open {}{}", path.display(), hub_hint(path))
                })?;
                if !metadata.is_file() {
                    bail!("{} is not a regular file", path.display());
                }
                let file = File::open(path)
                    .with_context(|| format!("could not open {}", path.display()))?;
                let size = metadata.len();
                Ok(OpenedGguf {
                    reader: Box::new(RelativeSeekBuf::new(BufReader::new(file))),
                    size,
                    description: path.display().to_string(),
                })
            }
            GgufRef::Hub {
                owner,
                repo,
                variant,
            } => {
                let Some(variant) = variant else {
                    bail!(
                        "`{owner}/{repo}` names a repository, not one file: \
                         `probe_quantizations` answers for every quantization in it, and `open` \
                         needs one named, as `{owner}/{repo}:QUANT` (for example \
                         `{owner}/{repo}:Q4_K_M`) or a file name ending in .gguf"
                    );
                };
                let agent = Self::agent();
                let deadline = Instant::now() + self.budget;
                let files = self.list_files(&agent, owner, repo, deadline)?;
                let file = select_gguf_file(&files, variant)?;
                let url = self.hub_file_url(owner, repo, &file.name);
                // The listing carries a size for a file the hub stores whole; if
                // it left one out, the file's own headers say.
                let size = match file.size {
                    Some(size) => size,
                    None => head_size(&agent, &url, deadline)?,
                };
                Ok(OpenedGguf {
                    reader: Box::new(RangedReader::new(agent, url, size).with_deadline(deadline)),
                    size,
                    description: format!("{owner}/{repo}: {}", file.name),
                })
            }
        }
    }

    fn probe_quantizations(&self, owner: &str, repo: &str) -> Result<RepositoryProbe> {
        let agent = Self::agent();
        // One deadline for the listing and every header after it. A deadline
        // per file would let a repository of a dozen quantizations hold the
        // command for twenty-four minutes.
        let deadline = Instant::now() + self.budget;
        let files = self.list_files(&agent, owner, repo, deadline)?;
        let projectors = files
            .iter()
            .filter(|file| file.name.to_ascii_lowercase().ends_with(".gguf"))
            .filter(|file| names_projector(&file.name))
            .count();
        let candidates = repository_quantizations(&files);
        let mut quants = Vec::with_capacity(candidates.len());
        for (index, file) in candidates.iter().enumerate() {
            let not_read = |reason, detail| QuantProbe {
                file: file.name.clone(),
                size: file.size,
                outcome: QuantProbeOutcome::NotRead { reason, detail },
            };
            if index >= MAX_PROBED_QUANTIZATIONS {
                quants.push(not_read(
                    NotProbed::TooManyQuantizations,
                    format!(
                        "only the {MAX_PROBED_QUANTIZATIONS} smallest quantizations of a \
                         repository are read in one command; ask about this one by name to size \
                         it"
                    ),
                ));
                continue;
            }
            // Checked before the request rather than left to the request's own
            // timeout, so a budget that is already spent costs no connection.
            if Instant::now() >= deadline {
                quants.push(not_read(
                    NotProbed::BudgetSpent,
                    budget_spent_detail(self.budget),
                ));
                continue;
            }
            match self.read_one_header(&agent, owner, repo, file, deadline) {
                Ok((header, size)) => quants.push(QuantProbe {
                    file: file.name.clone(),
                    size: Some(size),
                    outcome: QuantProbeOutcome::Read(Box::new(header)),
                }),
                // A read the shared deadline stopped is the budget running
                // out, not the file being unreadable: the next quantization
                // would fail the same way whatever it holds. Which of the two
                // it was comes from the read itself and not from the clock
                // here -- a `404`, or a file whose bytes are not a GGUF, is
                // unreadable even when the deadline passed while it was being
                // found out, and telling that row "the budget ran out; ask
                // about this quantization by name" would promise a remedy that
                // runs into the same failure.
                Err(failure) if failure.budget_expired => quants.push(not_read(
                    NotProbed::BudgetSpent,
                    budget_spent_detail(self.budget),
                )),
                Err(failure) => {
                    quants.push(not_read(
                        NotProbed::Unreadable,
                        format!("{:#}", failure.error),
                    ));
                }
            }
        }
        Ok(RepositoryProbe { quants, projectors })
    }
}

/// What a quantization the shared deadline cut off is told.
fn budget_spent_detail(budget: Duration) -> String {
    format!(
        "the {} seconds a repository read has in all ran out before this file's header was \
         reached; ask about this quantization by name to size it on its own",
        budget.as_secs()
    )
}

/// How long is left before `deadline`, as the timeout for the next request.
fn time_left(deadline: Instant) -> io::Result<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(io::Error::other(format!(
            "reading the header took longer than {} seconds",
            TOTAL_BUDGET.as_secs()
        )));
    }
    Ok(left.min(REQUEST_TIMEOUT))
}

/// The most redirects one request follows: the hub sends `resolve/main` to its
/// CDN, and a chain longer than this is a loop or a mirror that is not one.
const MAX_REDIRECTS: usize = 5;

/// A hub read that failed, and whether the shared budget is what stopped it.
///
/// The two are different answers to the user. A quantization the budget cut
/// off is read by naming it on its own, because that gives the one header this
/// command skipped a budget to itself; a quantization whose file could not be
/// read gets the same failure again however it is asked for, and telling it as
/// the budget sends the reader round a loop.
///
/// Carried from where the failure happened rather than worked out afterwards
/// from the clock. A read that fails at all is likely to be the one that spent
/// the budget, so "the deadline has passed" is true of a file the hub answered
/// `404` for and of a file whose bytes are not a GGUF just as often as it is
/// true of a read the clock really stopped. What failed says which; when it
/// failed does not.
#[derive(Debug)]
struct HubFailure {
    error: anyhow::Error,
    /// The shared deadline is what stopped this read: the request was refused
    /// before it went out because the budget was already spent, or it timed
    /// out on a timeout that is never longer than what the budget had left.
    budget_expired: bool,
}

impl HubFailure {
    /// A failure the file, the hub or the response is responsible for, which
    /// asking again for this file alone would only repeat.
    const fn unreadable(error: anyhow::Error) -> Self {
        Self {
            error,
            budget_expired: false,
        }
    }

    /// A failure the shared budget is responsible for.
    const fn budget(error: anyhow::Error) -> Self {
        Self {
            error,
            budget_expired: true,
        }
    }
}

impl std::fmt::Display for HubFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.error)
    }
}

// Written out rather than left to anyhow's blanket conversion, which this type
// deliberately does not qualify for: a caller that does not care which of the
// two it was -- `open`, `list_files` -- gets the error and drops the question,
// and one that does has to take `HubFailure` and keep it.
impl From<HubFailure> for anyhow::Error {
    fn from(failure: HubFailure) -> Self {
        failure.error
    }
}

/// Whether the shared deadline is what stopped a request, rather than the hub
/// answering for the file.
///
/// A status is the hub's own answer -- `404` for a file that is not there,
/// `401` for a repository that is gated, a server error -- and stays that
/// answer however late it lands. Only a transport failure can be the clock,
/// and only with the deadline behind it: the timeout every request is given is
/// what is left of the budget, capped, so a transport failure before the
/// deadline is a hub that is unreachable or a connection that broke.
///
/// The deadline is necessary and not sufficient. `ureq` reports every
/// connection-level failure as `Transport` -- DNS lookups that failed, a
/// refused connection, a TLS handshake that broke -- and each of those is
/// permanent, so attributing one to the budget tells the reader to retry by
/// name when retrying cannot help. The cause is what separates them, exactly
/// as [`is_a_read_timeout`] separates a body read the socket deadline stopped
/// from one that merely ended early: the budget firing always surfaces as an
/// `io` error of timeout kind, whether the socket deadline tripped
/// (`ureq::ErrorKind::Io`) or `TcpStream::connect_timeout` did
/// (`ureq::ErrorKind::ConnectionFailed` carrying `io::ErrorKind::TimedOut`),
/// while a refusal carries `ConnectionRefused` and a DNS failure carries
/// neither.
fn stopped_by_the_budget(error: &ureq::Error, now: Instant, deadline: Instant) -> bool {
    matches!(error, ureq::Error::Transport(_))
        && now >= deadline
        && underlying_io_error(error).is_some_and(is_a_read_timeout)
}

/// The `io::Error` a `ureq` failure carries, wherever it sits in the chain.
///
/// `ureq` wraps the cause rather than re-reporting its kind, and the depth
/// differs by path -- a body read puts it one level down, `connect_timeout`
/// two -- so the chain is walked rather than the source inspected once.
fn underlying_io_error(error: &dyn std::error::Error) -> Option<&io::Error> {
    let mut cause = error.source();
    while let Some(error) = cause {
        if let Some(io) = error.downcast_ref::<io::Error>() {
            return Some(io);
        }
        cause = error.source();
    }
    None
}

/// Whether an `io` failure reading a response body is the socket's own deadline
/// firing. That deadline is what is left of the shared budget, so a body read
/// it stops is the budget running out; a body that simply ended early is not.
fn is_a_read_timeout(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    )
}

/// Whether a body read that failed is the shared budget running out, rather
/// than a response that broke.
///
/// The body-read half of what [`stopped_by_the_budget`] decides for a request,
/// and a named function for the same reason it is: both conjuncts matter, and
/// while this one lived inline in `RangedReader::fill` only two of its four
/// combinations were ever driven. The deadline is necessary and not
/// sufficient. A socket carries what is left of the shared budget, so a read
/// *its* deadline stopped is the budget -- but a body that ended for any other
/// reason is a broken response however late it lands, and a timeout with
/// budget still on the clock is a hub too slow for its own per-request cap
/// rather than the run being out of time. Calling either one the budget tells
/// the reader to come back with more of it, which would not help.
fn body_read_was_the_budget(error: &io::Error, now: Instant, deadline: Instant) -> bool {
    is_a_read_timeout(error) && now >= deadline
}

/// Send one request and follow its redirects by hand, each hop under what is
/// left of `deadline`, keeping the `Range` header on every hop.
///
/// By hand because the agent cannot say where a redirect is going until it has
/// gone there, and [`redirect_target`] must refuse one that leaves https for
/// plain http: `HF_ENDPOINT` is an environment variable, and a mirror that is
/// not trusted must not be able to send the request out in the clear.
fn send(
    agent: &ureq::Agent,
    method: &str,
    url: &str,
    deadline: Instant,
    range: Option<&str>,
    what: &str,
) -> std::result::Result<ureq::Response, HubFailure> {
    let mut current = url.to_owned();
    for _ in 0..=MAX_REDIRECTS {
        let left = time_left(deadline).map_err(|error| HubFailure::budget(anyhow!("{error}")))?;
        let mut request = agent.request(method, &current).timeout(left);
        if let Some(range) = range {
            request = request.set("Range", range);
        }
        let response = request.call().map_err(|error| {
            let described = describe_http_error(&error, what);
            if stopped_by_the_budget(&error, Instant::now(), deadline) {
                HubFailure::budget(described)
            } else {
                HubFailure::unreadable(described)
            }
        })?;
        if !matches!(response.status(), 301 | 302 | 303 | 307 | 308) {
            return Ok(response);
        }
        let location = response.header("Location").ok_or_else(|| {
            HubFailure::unreadable(anyhow!("the hub redirected {what} without saying where"))
        })?;
        current = redirect_target(&current, location, what).map_err(HubFailure::unreadable)?;
    }
    Err(HubFailure::unreadable(anyhow!(
        "the hub redirected {what} more than {MAX_REDIRECTS} times"
    )))
}

/// Where a redirect from `current` to `location` goes, or why it is refused: it
/// must stay on http(s), and a request that began on https never ends on http.
fn redirect_target(current: &str, location: &str, what: &str) -> Result<String> {
    let location = location.trim();
    let (scheme, rest) = current
        .split_once("://")
        .ok_or_else(|| anyhow!("{what} is at `{current}`, which is not a URL"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let lower = location.to_ascii_lowercase();
    let target = if lower.starts_with("http://") || lower.starts_with("https://") {
        location.to_owned()
    } else if location.starts_with("//") {
        format!("{scheme}:{location}")
    } else if location.starts_with('/') {
        format!("{scheme}://{authority}{location}")
    } else if location.contains("://") {
        bail!("the hub redirected {what} to something that is not http(s)");
    } else {
        let path = rest[authority.len()..]
            .split(['?', '#'])
            .next()
            .unwrap_or("");
        let directory = path.rsplit_once('/').map_or("", |(directory, _)| directory);
        format!("{scheme}://{authority}{directory}/{location}")
    };
    if scheme.eq_ignore_ascii_case("https") && target.to_ascii_lowercase().starts_with("http://") {
        bail!(
            "the hub redirected {what} from https to plain http, which is refused: no token is \
             sent, but the request must not leave an encrypted connection"
        );
    }
    Ok(target)
}

/// The size of a remote file from its `Content-Length`, without fetching it.
fn head_size(
    agent: &ureq::Agent,
    url: &str,
    deadline: Instant,
) -> std::result::Result<u64, HubFailure> {
    let response = send(agent, "HEAD", url, deadline, None, "the model file")?;
    response
        .header("Content-Length")
        .and_then(|value| value.trim().parse().ok())
        .ok_or_else(|| {
            // A `HEAD` that came back is the hub answering about this file, so
            // what it left out is the file's own answer, not the clock.
            HubFailure::unreadable(anyhow!(
                "the hub did not report how large the model file is"
            ))
        })
}

/// A remote file as `Read + Seek`, fetched in windows by `Range` request.
pub struct RangedReader {
    agent: ureq::Agent,
    url: String,
    len: u64,
    position: u64,
    window: Vec<u8>,
    window_start: u64,
    fetched: u64,
    deadline: Instant,
    /// Whether the shared budget stopped one of the fetches made through this
    /// reader. Remembered rather than returned: `Read` answers in `io::Error`,
    /// and `parse_gguf_header` reports what it could not parse, so the reason
    /// a window never arrived would otherwise be a sentence inside a sentence
    /// by the time a caller had to act on it.
    budget_expired: bool,
}

impl RangedReader {
    #[must_use]
    pub fn new(agent: ureq::Agent, url: String, len: u64) -> Self {
        Self {
            agent,
            url,
            len,
            position: 0,
            window: Vec::new(),
            window_start: 0,
            fetched: 0,
            deadline: Instant::now() + TOTAL_BUDGET,
            budget_expired: false,
        }
    }

    /// Whether the shared budget, rather than the file or the hub, is what
    /// stopped a fetch this reader made.
    #[must_use]
    const fn stopped_by_the_budget(&self) -> bool {
        self.budget_expired
    }

    /// Stop reading at `deadline`, however many windows are left.
    #[must_use]
    pub const fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = deadline;
        self
    }

    /// Bytes requested from the server so far.
    #[cfg(test)]
    #[must_use]
    pub const fn fetched(&self) -> u64 {
        self.fetched
    }

    fn fill(&mut self) -> io::Result<()> {
        let end = self.position.saturating_add(WINDOW_BYTES).min(self.len);
        let wanted = end - self.position;
        if self.fetched.saturating_add(wanted) > MAX_FETCH_BYTES {
            return Err(io::Error::other(format!(
                "the header is larger than {} MiB; this is not a GGUF header read",
                MAX_FETCH_BYTES / (1024 * 1024)
            )));
        }
        let range = format!("bytes={}-{}", self.position, end - 1);
        let response = match send(
            &self.agent,
            "GET",
            &self.url,
            self.deadline,
            Some(&range),
            "the model file",
        ) {
            Ok(response) => response,
            Err(failure) => {
                self.budget_expired |= failure.budget_expired;
                return Err(io::Error::other(format!("{:#}", failure.error)));
            }
        };
        // 200 means the server ignored the range and would send the whole file.
        if response.status() != 206 {
            return Err(io::Error::other(format!(
                "the server answered {} to a range request; it does not support reading part of \
                 a file, and the whole file is not downloaded to read its header",
                response.status()
            )));
        }
        // A 206 says which bytes it carries. One that starts somewhere else would
        // be parsed as if it began at `position` -- a header read from the wrong
        // offset -- so it is refused, as the download path refuses it.
        let start = crate::download::content_range_start(&response);
        if start != Some(self.position) {
            return Err(io::Error::other(format!(
                "the server answered a range that starts at {} when {} was asked for",
                start.map_or_else(|| "an unstated offset".to_owned(), |at| at.to_string()),
                self.position
            )));
        }
        // `wanted` is at most WINDOW_BYTES already; the clamp states that bound
        // where the allocation is made. A comparison rather than `min`, so a
        // static analyser sees the bound as well as a reader does.
        let capacity = if wanted <= WINDOW_BYTES {
            wanted
        } else {
            WINDOW_BYTES
        };
        let mut window = Vec::with_capacity(usize::try_from(capacity).unwrap_or(0));
        // A body that ends early surfaces as `UnexpectedEof`, which would read as
        // "the header ends here". It is the connection that ended.
        if let Err(error) = response.into_reader().take(wanted).read_to_end(&mut window) {
            // The headers arrived inside the budget and the body did not. The
            // socket carries what is left of the shared deadline, so a read it
            // timed out is the budget running out; a connection that ended for
            // any other reason is the response being broken.
            self.budget_expired |= body_read_was_the_budget(&error, Instant::now(), self.deadline);
            return Err(io::Error::other(format!(
                "the connection ended after {} of the {wanted} bytes asked for: {error}",
                window.len()
            )));
        }
        if window.len() as u64 != wanted {
            // Not `UnexpectedEof`: that reads as "the header ends here", which
            // would blame the file for a connection that dropped.
            return Err(io::Error::other(format!(
                "the connection ended after {} of the {wanted} bytes asked for",
                window.len()
            )));
        }
        self.fetched += wanted;
        self.window = window;
        self.window_start = self.position;
        Ok(())
    }
}

impl Read for RangedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.position >= self.len || buf.is_empty() {
            return Ok(0);
        }
        let window_end = self.window_start + self.window.len() as u64;
        if self.position < self.window_start || self.position >= window_end {
            self.fill()?;
        }
        let offset = usize::try_from(self.position - self.window_start)
            .map_err(|_| io::Error::other("offset out of range"))?;
        let count = buf.len().min(self.window.len() - offset);
        buf[..count].copy_from_slice(&self.window[offset..offset + count]);
        self.position += count as u64;
        Ok(count)
    }
}

impl Seek for RangedReader {
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        let next = match target {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            SeekFrom::End(delta) => self.len.checked_add_signed(delta),
        };
        let next = next.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before the start of the file",
            )
        })?;
        self.position = next;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_builder::llama_like;
    use crate::gguf::{GgufError, parse_gguf_header};
    use std::io::{Cursor, Write as _};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn file(name: &str, size: u64) -> HubFile {
        HubFile {
            name: name.to_owned(),
            size: Some(size),
        }
    }

    /// The README spells the cap out as a figure, and so does `--model`'s help
    /// in `apps/rocm/src/cli.rs`: a doc comment cannot interpolate a constant,
    /// so both are literals and neither is generated. `docs/manual-testing.md`
    /// points the reader at that help rather than restating the figure. A
    /// number copied into prose has nothing holding it to
    /// [`MAX_PROBED_QUANTIZATIONS`], so this does for the README, and
    /// `the_model_help_states_the_cap_on_quantizations_read_in_one_command` in
    /// `cli.rs` does for the help: raising the cap without the README, or
    /// editing the README's figure on its own, fails here.
    #[test]
    fn the_readme_spells_the_probe_cap_as_the_constant_sets_it() {
        const PHRASE: &str = " smallest quantizations at most";
        let readme = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md"),
        )
        .expect("README.md at the repo root");
        // One place says it, so there is no second copy for a wrong figure to
        // hide in, and the assertion below cannot be satisfied by the sentence
        // it was not meant for.
        assert_eq!(
            readme.matches(PHRASE).count(),
            1,
            "the README has to say `N{PHRASE}` exactly once"
        );
        let expected = format!("{MAX_PROBED_QUANTIZATIONS}{PHRASE}");
        let at = readme.find(&expected).unwrap_or_else(|| {
            panic!(
                "the README does not say `{expected}`; the code reads {MAX_PROBED_QUANTIZATIONS}"
            )
        });
        // `12` must be the whole figure, not the tail of `112`.
        assert!(
            !readme[..at].ends_with(|c: char| c.is_ascii_digit()),
            "the README's figure is longer than {MAX_PROBED_QUANTIZATIONS}"
        );
    }

    /// The companion to the cap test above, for the other figure the same new
    /// prose states. [`TOTAL_BUDGET`] bounds the whole repository read, and the
    /// README spells it out in words twice -- once for a single remote file and
    /// once for the repository answer. Neither is generated, so without this
    /// the budget could be changed and both sentences left behind.
    #[test]
    fn the_readme_spells_the_read_budget_as_the_constant_sets_it() {
        // Literals, not a phrase built from `TOTAL_BUDGET`. A derived string
        // matches whatever the constant happens to say, so it would hold for
        // every value of it and pin nothing; these have to be rewritten by
        // hand when the budget moves, which is the point. The assertion below
        // is what makes the constant and the words meet.
        const SPELLED_MINUTES: u64 = 2;
        const PHRASES: [&str; 2] = ["two-minute budget", "two minutes in all"];
        assert_eq!(
            TOTAL_BUDGET.as_secs(),
            SPELLED_MINUTES * 60,
            "the README says {PHRASES:?} and `--model`'s help says `{}`; TOTAL_BUDGET no \
             longer agrees with that, so every copy of the figure has to be rewritten",
            PHRASES[0]
        );
        let readme = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md"),
        )
        .expect("README.md at the repo root");
        for phrase in PHRASES {
            // Exactly once, so there is no second copy for a stale figure to
            // hide in -- the same rule the cap's test above applies.
            assert_eq!(
                readme.matches(phrase).count(),
                1,
                "the README has to say `{phrase}` exactly once"
            );
        }
    }

    #[test]
    fn a_reference_is_read_as_a_hub_repository_a_path_or_neither() {
        assert_eq!(
            parse_gguf_ref("owner/repo:Q4_K_M"),
            Some(GgufRef::Hub {
                owner: "owner".into(),
                repo: "repo".into(),
                variant: Some("Q4_K_M".into())
            })
        );
        assert_eq!(
            parse_gguf_ref("owner/repo:model-Q4_K_M.gguf"),
            Some(GgufRef::Hub {
                owner: "owner".into(),
                repo: "repo".into(),
                variant: Some("model-Q4_K_M.gguf".into())
            })
        );
        // A bare repository is recognised as the repository itself, which is
        // answered for every quantization in it rather than as one file.
        assert_eq!(
            parse_gguf_ref("owner/repo"),
            Some(GgufRef::Hub {
                owner: "owner".into(),
                repo: "repo".into(),
                variant: None
            })
        );
        // A path ending in .gguf is a file even though it looks like owner/repo.
        assert_eq!(
            parse_gguf_ref("models/thing.gguf"),
            Some(GgufRef::Local(PathBuf::from("models/thing.gguf")))
        );
        assert_eq!(
            parse_gguf_ref("/abs/path/Thing.GGUF"),
            Some(GgufRef::Local(PathBuf::from("/abs/path/Thing.GGUF")))
        );
        for not_a_gguf in [
            "qwen",
            "",
            "  ",
            "a/b/c",
            "../x/y:Q4",
            "owner/..:Q4",
            "o/r:a/b",
        ] {
            assert_eq!(parse_gguf_ref(not_a_gguf), None, "{not_a_gguf:?}");
        }
    }

    /// `m.gguf` at the root and `dir/m.gguf` share a last component. Naming the
    /// full path of either picks that one; the bare name picks the root file, which
    /// matches in full, instead of reporting the two as ambiguous.
    #[test]
    fn a_full_path_match_beats_a_match_on_the_last_component() {
        let files = [file("dir/m.gguf", 4), file("m.gguf", 4)];
        assert_eq!(select_gguf_file(&files, "m.gguf").unwrap().name, "m.gguf");
        assert_eq!(
            select_gguf_file(&files, "dir/m.gguf").unwrap().name,
            "dir/m.gguf"
        );
        // With no root file the bare name finds the one nested file it names...
        let nested = [file("dir/m.gguf", 4), file("dir/other.gguf", 4)];
        assert_eq!(
            select_gguf_file(&nested, "m.gguf").unwrap().name,
            "dir/m.gguf"
        );
        // ...and is ambiguous when it is the last component of two.
        let two = [file("a/m.gguf", 4), file("b/m.gguf", 4)];
        assert!(select_gguf_file(&two, "m.gguf").is_err());
    }

    #[test]
    fn listed_names_that_could_climb_out_of_the_repository_or_hide_in_a_terminal_are_dropped() {
        for name in [
            "../m-Q4_K_M.gguf",
            "a/../m-Q4_K_M.gguf",
            "./m-Q4_K_M.gguf",
            "a//m-Q4_K_M.gguf",
            "/m-Q4_K_M.gguf",
            "m-Q4_K_M\n.gguf",
            "m-Q4_K_M\u{1b}[2J.gguf",
            "m-\u{202E}fuggQ4_K_M.gguf",
            "m-Q4_K_M\u{200B}.gguf",
            "m-Q4_K_M\u{2066}.gguf",
            // Both ends of each range, and the byte order mark.
            "m-Q4_K_M\u{200F}.gguf",
            "m-Q4_K_M\u{202A}.gguf",
            "m-Q4_K_M\u{2069}.gguf",
            "m-Q4_K_M\u{FEFF}.gguf",
            // What the shared terminal predicates add: line and paragraph
            // separators, invisible operators, the soft hyphen, tag characters.
            "m-Q4_K_M\u{2028}.gguf",
            "m-Q4_K_M\u{2029}.gguf",
            "m-Q4_K_M\u{2060}.gguf",
            "m-Q4_K_M\u{2064}.gguf",
            "m-Q4\u{00AD}_K_M.gguf",
            "m-Q4_K_M\u{E0041}.gguf",
            // Invisible but outside `Cf`, which the shared predicate adds:
            // a Hangul filler draws as blank space, a variation selector draws
            // nothing.
            "m-Q4_K_M\u{3164}.gguf",
            "m-Q4_K_M\u{FE0F}.gguf",
        ] {
            assert!(!is_safe_listed_name(name), "{name:?}");
        }
        for name in ["m-Q4_K_M.gguf", "dir/m-Q4_K_M.gguf", "a.b/c_d-e.gguf"] {
            assert!(is_safe_listed_name(name), "{name:?}");
        }
    }

    /// The same through a listing a hub sent: the hostile names are not offered,
    /// so the one safe file is the only match and nothing but it is requested.
    #[test]
    fn a_hostile_listing_is_not_followed_out_of_the_repository() {
        let listing = r#"{"siblings":[
            {"rfilename":"../m-Q4_K_M.gguf","size":1048576},
            {"rfilename":"a/../m-Q4_K_M.gguf","size":1048576},
            {"rfilename":"m-Q4_K_M\u001b[2J.gguf","size":1048576},
            {"rfilename":"ok-Q4_K_M.gguf","size":1048576}]}"#;
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Honour,
            listing.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        assert_eq!(opened.description, "o/r: ok-Q4_K_M.gguf");
        parse_gguf_header(&mut opened.reader).unwrap();
        let requests = hub.requests.lock().unwrap().clone();
        assert!(
            !requests.is_empty()
                && requests
                    .iter()
                    .all(|request| request.ends_with("/o/r/resolve/main/ok-Q4_K_M.gguf")),
            "{requests:?}"
        );
    }

    /// A projector is never picked as the model, but a name that matches only
    /// projectors says what it named, rather than that the repository has no
    /// such file (which is what filtering projectors out before the match used to
    /// say, with the file missing from the list too).
    #[test]
    fn a_name_that_matches_only_projectors_is_refused_as_naming_a_projector() {
        let files = [
            file("m-Q4_K_M.gguf", 5),
            file("mmproj-m-f16.gguf", 1),
            file("vision/MMPROJ-Q8_0.gguf", 1),
            file("x/mmproj.gguf", 1),
            file("y/mmproj.gguf", 1),
        ];
        // What was typed, and the real file (or files) it points at, which the
        // refusal names.
        for (named, real) in [
            (
                "mmproj-m-f16.gguf",
                "`mmproj-m-f16.gguf` is a multimodal projector",
            ),
            (
                "vision/MMPROJ-Q8_0.gguf",
                "`vision/MMPROJ-Q8_0.gguf` is a multimodal projector",
            ),
            (
                "MMPROJ-Q8_0.gguf",
                "`vision/MMPROJ-Q8_0.gguf` is a multimodal projector",
            ),
            (
                "mmproj.gguf",
                "`x/mmproj.gguf`, `y/mmproj.gguf` are multimodal projectors",
            ),
        ] {
            let error = select_gguf_file(&files, named).unwrap_err().to_string();
            assert!(error.starts_with(real), "{named}: {error}");
            assert!(
                error.contains(&format!("so `{named}` cannot be estimated")),
                "{named}: {error}"
            );
            assert!(!error.contains("no GGUF file matching"), "{named}: {error}");
            assert!(!error.contains("matches several files"), "{named}: {error}");
            // The model is listed as the alternative, and no projector is.
            let models = error.split("the repository's models:").nth(1).unwrap_or("");
            assert!(models.contains("m-Q4_K_M.gguf"), "{named}: {error}");
            assert!(
                !models.to_ascii_lowercase().contains("mmproj"),
                "{named}: {error}"
            );
        }
        // The model itself is still picked by name and by label.
        assert_eq!(
            select_gguf_file(&files, "m-Q4_K_M.gguf").unwrap().name,
            "m-Q4_K_M.gguf"
        );
        assert_eq!(
            select_gguf_file(&files, "Q4_K_M").unwrap().name,
            "m-Q4_K_M.gguf"
        );
        // A name that matches nothing at all is still "no such file", and the
        // listing shows every real file, the projectors marked as such.
        for absent in ["other.gguf", "F16"] {
            let missing = select_gguf_file(&files, absent).unwrap_err().to_string();
            assert!(missing.contains("no GGUF file matching"), "{missing}");
            assert!(
                missing.contains("m-Q4_K_M.gguf, mmproj-m-f16.gguf (multimodal projector)"),
                "{missing}"
            );
            assert!(
                missing.contains("vision/MMPROJ-Q8_0.gguf (multimodal projector)"),
                "{missing}"
            );
        }
    }

    /// A bare name shared by a model and a projector picks the model, as it did
    /// before projectors were searched by name at all.
    #[test]
    fn a_bare_name_shared_with_a_projector_picks_the_model() {
        let files = [file("a/m.gguf", 5), file("mmproj/m.gguf", 1)];
        assert_eq!(select_gguf_file(&files, "m.gguf").unwrap().name, "a/m.gguf");
    }

    /// A repository with nothing but projectors says so, not that it has no GGUF.
    #[test]
    fn a_repository_of_only_projectors_says_it_has_no_model() {
        let files = [file("mmproj-a.gguf", 1)];
        let error = select_gguf_file(&files, "mmproj-a.gguf")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("every GGUF file in it is a projector"),
            "{error}"
        );
        // Asked for something else, it lists the real file rather than claiming
        // the repository has no GGUF.
        let other = select_gguf_file(&files, "Q4_K_M").unwrap_err().to_string();
        assert!(
            other.contains("it has: mmproj-a.gguf (multimodal projector)"),
            "{other}"
        );
    }

    /// A letter before a label is not a boundary: `F16` does not match `BF16`,
    /// in either order of listing.
    #[test]
    fn a_label_inside_a_longer_label_is_not_matched() {
        for files in [
            [file("m-BF16.gguf", 16), file("m-F16.gguf", 16)],
            [file("m-F16.gguf", 16), file("m-BF16.gguf", 16)],
        ] {
            assert_eq!(select_gguf_file(&files, "F16").unwrap().name, "m-F16.gguf");
            assert_eq!(
                select_gguf_file(&files, "BF16").unwrap().name,
                "m-BF16.gguf"
            );
        }
        let only_bf16 = [file("m-BF16.gguf", 16)];
        assert!(select_gguf_file(&only_bf16, "F16").is_err());
    }

    /// A shard's numbering is the last `-of-` in its name, so a model whose own
    /// name contains `-of-` is still recognised as one split model.
    #[test]
    fn the_shards_of_a_model_with_of_in_its_name_are_one_model() {
        let shards = [
            file("Chain-of-Thought-Q4_K_M-00002-of-00003.gguf", 1),
            file("Chain-of-Thought-Q4_K_M-00001-of-00003.gguf", 1),
            file("Chain-of-Thought-Q4_K_M-00003-of-00003.gguf", 1),
        ];
        assert_eq!(
            select_gguf_file(&shards, "Q4_K_M").unwrap().name,
            "Chain-of-Thought-Q4_K_M-00001-of-00003.gguf"
        );
    }

    /// `_` before a label is a boundary as `-` and `.` are: llama.cpp's own
    /// conversions name files `model_Q4_K_M.gguf` as often as `model-Q4_K_M.gguf`.
    #[test]
    fn a_label_after_an_underscore_is_matched() {
        let files = [file("model_Q4_K_M.gguf", 5), file("model_Q8_0.gguf", 8)];
        assert_eq!(
            select_gguf_file(&files, "Q4_K_M").unwrap().name,
            "model_Q4_K_M.gguf"
        );
    }

    /// A listed name is sent percent-encoded, one segment at a time: a `+` sent
    /// raw is read as a space by some servers, and a space breaks the request.
    #[test]
    fn a_listed_file_name_is_requested_percent_encoded() {
        let listing = r#"{"siblings":[{"rfilename":"dir/m+x-Q4_K_M.gguf","size":1048576}]}"#;
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Honour,
            listing.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        parse_gguf_header(&mut opened.reader).unwrap();
        let requests = hub.requests.lock().unwrap().clone();
        assert!(
            !requests.is_empty()
                && requests
                    .iter()
                    .all(|request| request.ends_with("/o/r/resolve/main/dir/m%2Bx-Q4_K_M.gguf")),
            "{requests:?}"
        );
    }

    /// A loopback server that answers a range request's headers at once, with
    /// a `Content-Length` it then does not honour: the body never comes, and
    /// the connection is held open for `stall`. The shape of a hub that got as
    /// far as answering and then stopped sending.
    fn headers_then_stall_server(stall: Duration) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                thread::spawn(move || {
                    let mut byte = [0_u8; 1];
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        if stream.read(&mut byte).unwrap_or(0) == 0 {
                            return;
                        }
                        request.push(byte[0]);
                    }
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-15/1048576\r\n\
                         Content-Length: 16\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.flush();
                    thread::sleep(stall);
                });
            }
        });
        base
    }

    /// A body the socket's own deadline cut off is the shared budget running
    /// out; a body that simply ended is the response being broken. Both leave
    /// the same line of [`RangedReader::fill`] as an `io` error, so the reader
    /// is where the two have to be told apart -- by the time it reaches
    /// `probe_quantizations` the reason is a sentence inside a sentence, and a
    /// row that says "the budget ran out" offers a remedy the other one does
    /// not have.
    #[test]
    fn a_body_the_deadline_cut_off_is_the_budget_and_one_that_ended_early_is_not() {
        let base = headers_then_stall_server(Duration::from_secs(5));
        let mut stalled =
            RangedReader::new(LiveGgufSource::agent(), format!("{base}/m.gguf"), 1 << 20)
                .with_deadline(Instant::now() + Duration::from_millis(300));
        let mut buffer = [0_u8; 16];
        let began = Instant::now();
        let error = stalled
            .read(&mut buffer)
            .expect_err("the body never arrived");
        assert!(
            began.elapsed() < Duration::from_secs(4),
            "the deadline did not cut the body read off: {:?}",
            began.elapsed()
        );
        assert!(
            stalled.stopped_by_the_budget(),
            "a body the deadline cut off is the budget: {error}"
        );
        // The same line, a different cause: the hub answers the range and the
        // connection ends partway through the body, with the budget nowhere
        // near spent. Nothing about that is the clock.
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::ShortBody,
            listing_of(&[("m-Q4_K_M.gguf", 1 << 20)]),
        );
        let mut broken = RangedReader::new(
            LiveGgufSource::agent(),
            format!("{}/o/r/resolve/main/m-Q4_K_M.gguf", hub.base),
            1 << 20,
        )
        .with_deadline(Instant::now() + Duration::from_secs(30));
        let error = broken.read(&mut buffer).expect_err("the body was short");
        assert!(
            !broken.stopped_by_the_budget(),
            "a connection that ended early is the response, not the clock: {error}"
        );
    }

    /// Which of the two answers a failed read gets is decided by what failed,
    /// not by when it failed. A status is the hub's own answer about the file
    /// and stays that however late it lands; only a transport failure can be
    /// the clock, and only with the deadline behind it.
    ///
    /// The distinction is the row's remedy. "The budget ran out" tells the
    /// reader to name this quantization on its own, which for a `404` or a
    /// gated repository walks into the same failure again -- and a read that
    /// fails at all is a likely one to have been running when the shared
    /// deadline passed, so the clock on its own would get this wrong often.
    ///
    /// A refused connection is the case the clock alone gets wrong in the
    /// other direction, and it is why the deadline is necessary and not
    /// sufficient: a broken mirror or a bad `HF_ENDPOINT` is permanent, lands
    /// as `Transport` like a timeout does, and is most likely to be the read
    /// still running when a shared budget expires. Classified by the clock it
    /// would be called the budget and get the retry-by-name remedy, which
    /// cannot help. The cause is what separates them.
    ///
    /// Mutation: drop the `underlying_io_error(...).is_some_and(...)` term
    /// from `stopped_by_the_budget` and the refusal assertion below goes red;
    /// drop the `now >= deadline` term and the still-running one does.
    #[test]
    fn a_status_the_hub_chose_is_never_the_budget_however_late_it_lands() {
        let a_while = Duration::from_mins(1);
        let spent = Instant::now()
            .checked_sub(a_while)
            .expect("the clock reaches back a minute");
        let running = Instant::now() + a_while;
        let status = ureq::Error::Status(404, ureq::Response::new(404, "Not Found", "").unwrap());
        assert!(
            !stopped_by_the_budget(&status, Instant::now(), spent),
            "a 404 is the hub's answer about this file, whenever it arrives"
        );
        let unreachable = ureq::AgentBuilder::new()
            .build()
            .get("http://127.0.0.1:1/nothing-listens-here")
            .timeout(Duration::from_millis(500))
            .call()
            .expect_err("nothing listens on port 1");
        assert!(
            matches!(unreachable, ureq::Error::Transport(_)),
            "premise: this has to be a transport failure, not a status: {unreachable:?}"
        );
        // The premise the assertion under it rests on, asserted rather than
        // assumed: a refusal has to be reaching this function as a non-timeout
        // `io` cause, or the function would be being given the easy case.
        assert_eq!(
            underlying_io_error(&unreachable).map(io::Error::kind),
            Some(io::ErrorKind::ConnectionRefused),
            "premise: a refused connection carries its own `io` kind: {unreachable:?}"
        );
        assert!(
            !stopped_by_the_budget(&unreachable, Instant::now(), spent),
            "a refused connection is permanent and stays permanent once the deadline passes; \
             calling it the budget offers a retry that cannot work"
        );
        assert!(
            !stopped_by_the_budget(&unreachable, Instant::now(), running),
            "a hub that cannot be reached while the budget still has time left is not the budget"
        );
        // The other side of the same coin: the budget firing really does reach
        // here as a timeout-kind `io` cause, so tightening the classifier did
        // not make "the budget ran out" unreachable. A one-second read timeout
        // against a server that accepts and never answers is the budget's own
        // shape -- the socket deadline is what is left of it.
        let (base, _connections) = stalling_server(Duration::from_secs(5));
        let timed_out = ureq::AgentBuilder::new()
            .build()
            .get(&format!("{base}/stalls"))
            .timeout(Duration::from_secs(1))
            .call()
            .expect_err("the server never answers");
        assert_eq!(
            underlying_io_error(&timed_out).map(io::Error::kind),
            Some(io::ErrorKind::TimedOut),
            "premise: a request the clock stopped carries a timeout `io` kind: {timed_out:?}"
        );
        assert!(
            stopped_by_the_budget(&timed_out, Instant::now(), spent),
            "a request the clock stopped, with the deadline behind it, is the budget"
        );
        // And the deadline term earns its place. A request can time out on its
        // own per-request cap ([`REQUEST_TIMEOUT`]) while the shared budget
        // still has minutes left: that is one slow file, and the next
        // quantization is still worth asking for. Without this the classifier
        // would call the first slow file a spent budget and report every row
        // after it as unreached.
        assert!(
            !stopped_by_the_budget(&timed_out, Instant::now(), running),
            "a request stopped by its own per-request cap while the shared budget still has \
             time left is one slow file, not the budget running out"
        );
    }

    /// The body-read classifier, over all four combinations of its two
    /// conjuncts.
    ///
    /// Its sibling [`stopped_by_the_budget`] has each term independently
    /// exercised by the test above; this one, while it lived inline in
    /// `RangedReader::fill`, had only two: "deadline already passed, and a
    /// timeout kind" and "short body, non-timeout kind". The two that were
    /// never driven are the ones a mutation hides in -- dropping either
    /// conjunct still passes both of the old cases.
    ///
    /// The errors are built rather than provoked over a socket: what is being
    /// decided here is a pure function of a kind and a clock, and reaching the
    /// "timeout with budget still on the clock" case through a real server
    /// would mean a per-request cap shorter than the shared budget and a server
    /// that stalls for exactly the gap between them.
    #[test]
    fn a_body_read_is_the_budget_only_when_the_clock_agrees_with_the_kind() {
        let a_while = Duration::from_mins(1);
        let spent = Instant::now()
            .checked_sub(a_while)
            .expect("the clock reaches back a minute");
        let running = Instant::now() + a_while;

        let timed_out = io::Error::from(io::ErrorKind::TimedOut);
        let would_block = io::Error::from(io::ErrorKind::WouldBlock);
        // What a body that simply ended early surfaces as, which is the case
        // the whole classifier exists to keep out of the budget's name.
        let short_body = io::Error::from(io::ErrorKind::UnexpectedEof);

        assert!(
            body_read_was_the_budget(&timed_out, Instant::now(), spent),
            "the socket deadline is what is left of the budget, so a read it stopped after the \
             deadline is the budget"
        );
        assert!(
            body_read_was_the_budget(&would_block, Instant::now(), spent),
            "a non-blocking socket reports the same stop as WouldBlock"
        );
        assert!(
            !body_read_was_the_budget(&timed_out, Instant::now(), running),
            "a read stopped by its own per-request cap while the shared budget still has time \
             left is one slow file, and the next quantization is still worth asking for"
        );
        assert!(
            !body_read_was_the_budget(&short_body, Instant::now(), spent),
            "a body that ended early is a broken response however late it lands; calling it the \
             budget offers a retry that cannot work"
        );
        assert!(
            !body_read_was_the_budget(&short_body, Instant::now(), running),
            "and it is not the budget before the deadline either"
        );
    }

    /// A loopback server that accepts every connection, counts it, and answers
    /// nothing for `stall`: the shape of a hub that has stopped responding.
    fn stalling_server(stall: Duration) -> (String, Arc<Mutex<usize>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let connections = Arc::new(Mutex::new(0));
        let counted = Arc::clone(&connections);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                *counted.lock().unwrap() += 1;
                thread::spawn(move || {
                    thread::sleep(stall);
                    drop(stream);
                });
            }
        });
        (base, connections)
    }

    /// The listing request is bound by the read's deadline, not only by the
    /// agent's one-minute timeout: a spent deadline makes no request at all, and
    /// a hub that stops answering is cut off when the deadline passes.
    #[test]
    fn the_listing_request_is_bound_by_the_deadline() {
        let (base, connections) = stalling_server(Duration::from_secs(3));
        let source = LiveGgufSource::with_hub(&base);
        let agent = LiveGgufSource::agent();
        let error = source
            .list_files(&agent, "o", "r", Instant::now())
            .unwrap_err()
            .to_string();
        assert!(error.contains("took longer than"), "{error}");
        assert_eq!(
            *connections.lock().unwrap(),
            0,
            "a request after the deadline"
        );
        let began = Instant::now();
        assert!(
            source
                .list_files(
                    &agent,
                    "o",
                    "r",
                    Instant::now() + Duration::from_millis(300)
                )
                .is_err()
        );
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "waited {:?} for a hub that never answered",
            began.elapsed()
        );
    }

    /// The same bound on the `HEAD` request for a file the listing did not size.
    #[test]
    fn the_head_request_is_bound_by_the_deadline() {
        let (base, connections) = stalling_server(Duration::from_secs(3));
        let url = format!("{base}/o/r/resolve/main/m.gguf");
        let agent = LiveGgufSource::agent();
        let error = head_size(&agent, &url, Instant::now())
            .unwrap_err()
            .to_string();
        assert!(error.contains("took longer than"), "{error}");
        assert_eq!(
            *connections.lock().unwrap(),
            0,
            "a request after the deadline"
        );
        let began = Instant::now();
        assert!(head_size(&agent, &url, Instant::now() + Duration::from_millis(300)).is_err());
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "waited {:?} for a hub that never answered",
            began.elapsed()
        );
    }

    /// Counts the seeks that reach the file under the buffer.
    struct CountingSeeks<R> {
        inner: R,
        seeks: Arc<Mutex<usize>>,
    }

    impl<R: Read> Read for CountingSeeks<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl<R: Seek> Seek for CountingSeeks<R> {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            *self.seeks.lock().unwrap() += 1;
            self.inner.seek(pos)
        }
    }

    /// Skipping a large vocabulary stays inside the read buffer: the file under
    /// it is sought a handful of times, not once per token, which is what made a
    /// real header take seconds to read from disk.
    #[test]
    fn a_local_header_is_skipped_through_without_seeking_the_file_per_token() {
        let tokens = 50_000;
        let file = llama_like(tokens).header_bytes();
        let seeks = Arc::new(Mutex::new(0));
        let mut reader = RelativeSeekBuf::new(BufReader::new(CountingSeeks {
            inner: Cursor::new(file),
            seeks: Arc::clone(&seeks),
        }));
        let header = parse_gguf_header(&mut reader).unwrap();
        assert_eq!(header.tensor_count, 3);
        // The same header read straight from memory: the wrapper changes how
        // the bytes are reached, never what is read.
        let direct =
            parse_gguf_header(&mut Cursor::new(llama_like(tokens).header_bytes())).unwrap();
        assert_eq!(header.data_offset, direct.data_offset);
        assert_eq!(header.token_embd, direct.token_embd);
        let seeks = *seeks.lock().unwrap();
        assert!(
            seeks < tokens / 100,
            "{seeks} seeks reached the file for {tokens} tokens"
        );
    }

    /// The position reported is where the reads and skips have reached, and
    /// asking for it never reaches the file under the buffer.
    #[test]
    fn the_buffered_reader_tracks_its_position_without_asking_the_file() {
        let seeks = Arc::new(Mutex::new(0));
        let mut reader = RelativeSeekBuf::new(BufReader::new(CountingSeeks {
            inner: Cursor::new(vec![7_u8; 100_000]),
            seeks: Arc::clone(&seeks),
        }));
        let mut byte = [0_u8; 10];
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(reader.seek(SeekFrom::Current(90)).unwrap(), 100);
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(reader.seek(SeekFrom::Current(-5)).unwrap(), 105);
        let before = *seeks.lock().unwrap();
        for _ in 0..1000 {
            assert_eq!(reader.stream_position().unwrap(), 105);
        }
        assert_eq!(
            *seeks.lock().unwrap(),
            before,
            "asking the position sought the file"
        );
        // A skip past the buffer still lands where it was asked to.
        assert_eq!(reader.seek(SeekFrom::Current(50_000)).unwrap(), 50_105);
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(reader.stream_position().unwrap(), 50_115);
    }

    /// A `+` is allowed in an exact file name, which is how a hub file such as
    /// `m+x-Q4_K_M.gguf` is named; it is sent percent-encoded.
    #[test]
    fn an_exact_file_name_with_a_plus_can_be_named() {
        assert!(matches!(
            parse_gguf_ref_with("o/r:dir/m+x-Q4_K_M.gguf", &|_| false),
            Some(GgufRef::Hub { variant: Some(ref v), .. }) if v == "dir/m+x-Q4_K_M.gguf"
        ));
        // Not in a bare quantization label, which `rocm serve` also reads.
        assert!(parse_gguf_ref_with("o/r:Q4+K", &|_| false).is_none());
    }

    #[test]
    fn a_quantization_label_picks_one_file_and_never_a_lookalike() {
        let files = [
            file("m-Q4_0.gguf", 4),
            file("m-Q4_0_4_4.gguf", 4),
            file("m-Q4_K_M.gguf", 5),
            file("m-Q8_0.gguf", 8),
            file("README.md", 1),
            file("mmproj-Q8_0.gguf", 1),
        ];
        assert_eq!(
            select_gguf_file(&files, "Q4_K_M").unwrap().name,
            "m-Q4_K_M.gguf"
        );
        assert_eq!(
            select_gguf_file(&files, "q4_k_m").unwrap().name,
            "m-Q4_K_M.gguf"
        );
        assert_eq!(
            select_gguf_file(&files, "Q4_0").unwrap().name,
            "m-Q4_0.gguf"
        );
        // The vision projector shares the label and is not the model.
        assert_eq!(
            select_gguf_file(&files, "Q8_0").unwrap().name,
            "m-Q8_0.gguf"
        );
        assert_eq!(
            select_gguf_file(&files, "m-Q8_0.gguf").unwrap().name,
            "m-Q8_0.gguf"
        );
        let missing = select_gguf_file(&files, "IQ2_XS").unwrap_err().to_string();
        assert!(
            missing.contains("no GGUF file matching `IQ2_XS`") && missing.contains("m-Q4_K_M.gguf"),
            "{missing}"
        );
    }

    #[test]
    fn two_files_for_one_label_are_refused_but_the_shards_of_one_model_are_not() {
        let twins = [file("a/m-Q4_K_M.gguf", 1), file("b/m-Q4_K_M.gguf", 1)];
        let error = select_gguf_file(&twins, "Q4_K_M").unwrap_err().to_string();
        assert!(error.contains("matches several files"), "{error}");
        // The exact name still resolves one of them.
        assert_eq!(
            select_gguf_file(&twins, "a/m-Q4_K_M.gguf").unwrap().name,
            "a/m-Q4_K_M.gguf"
        );
        let shards = [
            file("Q4_K_M/m-Q4_K_M-00002-of-00002.gguf", 1),
            file("Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", 1),
        ];
        assert_eq!(
            select_gguf_file(&shards, "Q4_K_M").unwrap().name,
            "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf"
        );
    }

    #[test]
    fn a_bare_repository_is_refused_without_touching_the_network() {
        // No server is listening on this port: a refusal that came from a
        // connection error rather than from the missing variant would show it.
        let source = LiveGgufSource::with_hub("http://127.0.0.1:1");
        let error = source
            .open(&GgufRef::Hub {
                owner: "o".into(),
                repo: "r".into(),
                variant: None,
            })
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("names a repository, not one file"),
            "{error}"
        );
    }

    #[test]
    fn a_local_file_is_opened_with_its_size() {
        let dir = std::env::temp_dir().join(format!("rocm-gguf-local-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let bytes = llama_like(5).file(100);
        std::fs::write(&path, &bytes).unwrap();
        let mut opened = LiveGgufSource::with_hub("http://127.0.0.1:1")
            .open(&GgufRef::Local(path))
            .unwrap();
        assert_eq!(opened.size, bytes.len() as u64);
        assert_eq!(
            parse_gguf_header(&mut opened.reader).unwrap().block_count,
            Some(32)
        );
        let missing = LiveGgufSource::new()
            .open(&GgufRef::Local(dir.join("absent.gguf")))
            .err()
            .unwrap()
            .to_string();
        assert!(missing.contains("could not open"), "{missing}");
        // An ordinary missing file is not told it might be a hub reference...
        assert!(!missing.contains("Hugging Face"), "{missing}");
        // ...but one shaped like a file in a repository is shown its hub form.
        let hubby = LiveGgufSource::new()
            .open(&GgufRef::Local(PathBuf::from("owner/repo/dir/file.gguf")))
            .err()
            .unwrap()
            .to_string();
        assert!(hubby.contains("`owner/repo:dir/file.gguf`"), "{hubby}");
        let two = LiveGgufSource::new()
            .open(&GgufRef::Local(PathBuf::from("owner/file.gguf")))
            .err()
            .unwrap()
            .to_string();
        assert!(!two.contains("Hugging Face"), "{two}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// How the fake hub answers a request for the model file.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Serve {
        /// A correct `206` for the range asked.
        Honour,
        /// A `200` with the whole (here tiny) body, ignoring `Range`.
        IgnoreRange,
        /// A `206` whose `Content-Range` starts one byte after the asked offset.
        WrongRange,
        /// A `206` that promises the whole range and drops the connection partway.
        ShortBody,
        /// A `206` whose `Content-Range` names the whole range but whose body, with
        /// a `Content-Length` that matches it, is only half of it: nothing breaks
        /// at the HTTP level, the body is simply short.
        ShortConsistent,
        /// A `401`, as for a gated repository.
        Unauthorized,
        /// A `403`, as for a repository that refuses the request.
        Forbidden,
        /// A `206` that arrives after a pause.
        Slow,
        /// A `206` with no `Content-Range`, so which bytes it carries is unstated.
        NoContentRange,
        /// A `HEAD` answered with no `Content-Length`; ranges are honoured.
        HeadWithoutLength,
        /// A `206` whose `Content-Range` is right but whose body, with no
        /// `Content-Length`, goes on past the range: the bytes asked for, then
        /// 8 MiB of `0xFF`, then the connection closes.
        Overlong,
    }

    /// A hub on loopback. The "model" is a real header followed by zeros out to
    /// `virtual_size`, served only as far as a range asks for it, so a client that
    /// tried to read the weights would show in `ranges`.
    struct FakeHub {
        base: String,
        ranges: Arc<Mutex<Vec<String>>>,
        /// Every request line that reached the model file, with its method.
        requests: Arc<Mutex<Vec<String>>>,
    }

    fn fake_hub(header: Vec<u8>, virtual_size: u64, honour_range: bool) -> FakeHub {
        let serve = if honour_range {
            Serve::Honour
        } else {
            Serve::IgnoreRange
        };
        let listing = format!(
            r#"{{"siblings":[{{"rfilename":"m-Q4_K_M.gguf","size":{virtual_size}}},{{"rfilename":"README.md","size":10}}]}}"#
        );
        fake_hub_with(header, virtual_size, serve, listing)
    }

    fn fake_hub_with(header: Vec<u8>, virtual_size: u64, serve: Serve, listing: String) -> FakeHub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&ranges);
        let logged = Arc::clone(&requests);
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
                    let body = listing.clone();
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                } else if path.starts_with("/o/r/resolve/main/") {
                    logged.lock().unwrap().push(format!("{method} {path}"));
                    if method == "HEAD" && serve == Serve::HeadWithoutLength {
                        let _ = write!(stream, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    if method == "HEAD" {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Length: {virtual_size}\r\nConnection: close\r\n\r\n"
                        );
                        continue;
                    }
                    seen.lock()
                        .unwrap()
                        .push(range.clone().unwrap_or_else(|| "none".into()));
                    match (range, serve) {
                        (_, Serve::Unauthorized) => {
                            let _ = write!(
                                stream,
                                "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                        }
                        (_, Serve::Forbidden) => {
                            let _ = write!(
                                stream,
                                "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                        }
                        (
                            Some(range),
                            Serve::Honour
                            | Serve::WrongRange
                            | Serve::ShortBody
                            | Serve::ShortConsistent
                            | Serve::Slow
                            | Serve::NoContentRange
                            | Serve::HeadWithoutLength
                            | Serve::Overlong,
                        ) => {
                            let (start, end) = range.split_once('-').unwrap();
                            let (start, end): (u64, u64) =
                                (start.parse().unwrap(), end.parse().unwrap());
                            let mut body: Vec<u8> = (start..=end)
                                .map(|at| header.get(at as usize).copied().unwrap_or(0))
                                .collect();
                            if serve == Serve::ShortConsistent {
                                body.truncate(body.len() / 2);
                            }
                            let claimed_start = if serve == Serve::WrongRange {
                                start + 1
                            } else {
                                start
                            };
                            if serve == Serve::Slow {
                                thread::sleep(Duration::from_millis(1500));
                            }
                            let content_range = if serve == Serve::NoContentRange {
                                String::new()
                            } else {
                                format!(
                                    "Content-Range: bytes {claimed_start}-{end}/{virtual_size}\r\n"
                                )
                            };
                            if serve == Serve::Overlong {
                                let _ = write!(
                                    stream,
                                    "HTTP/1.1 206 Partial Content\r\n{content_range}Connection: close\r\n\r\n"
                                );
                                let _ = stream.write_all(&body);
                                let _ = stream.write_all(&vec![0xFF_u8; 8 << 20]);
                                continue;
                            }
                            let _ = write!(
                                stream,
                                "HTTP/1.1 206 Partial Content\r\n{content_range}Content-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            if serve == Serve::ShortBody {
                                let _ = stream.write_all(&body[..body.len() / 2]);
                            } else {
                                let _ = stream.write_all(&body);
                            }
                        }
                        _ => {
                            let _ = write!(
                                stream,
                                "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nGGUF"
                            );
                        }
                    }
                } else {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                }
            }
        });
        FakeHub {
            base,
            ranges,
            requests,
        }
    }

    /// A loopback server that answers every request with a `302` to the same
    /// path on `target`, as the hub's `resolve/main` answers with a CDN host.
    /// Counts the requests it redirected.
    fn redirecting_server(target: String) -> (String, Arc<Mutex<usize>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let redirected = Arc::new(Mutex::new(0));
        let counted = Arc::clone(&redirected);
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
                let path = text.split_whitespace().nth(1).unwrap_or("/").to_owned();
                *counted.lock().unwrap() += 1;
                let _ = write!(
                    stream,
                    "HTTP/1.1 302 Found\r\nLocation: {target}{path}\r\nContent-Length: \
                     0\r\nConnection: close\r\n\r\n"
                );
            }
        });
        (base, redirected)
    }

    /// The hub answers `resolve/main` with a redirect to its CDN. The listing,
    /// the `HEAD` and every range request follow it to the other host, and the
    /// range requests still carry their `Range` there.
    #[test]
    fn a_redirect_to_another_host_is_followed_with_the_range_kept() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Honour,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf"}]}"#.to_owned(),
        );
        let (front, redirected) = redirecting_server(hub.base.clone());
        let mut opened = LiveGgufSource::with_hub(&front)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        assert_eq!(
            opened.size,
            1 << 20,
            "the HEAD's size, read after the redirect"
        );
        let header = parse_gguf_header(&mut opened.reader).unwrap();
        assert_eq!(header.block_count, Some(32));
        let ranges = hub.ranges.lock().unwrap().clone();
        assert!(
            !ranges.is_empty() && ranges.iter().all(|range| range != "none"),
            "{ranges:?}"
        );
        // The listing, the HEAD and each range request went through the front.
        assert!(*redirected.lock().unwrap() >= 2 + ranges.len());
    }

    #[test]
    fn only_the_header_is_requested_from_a_file_far_larger_than_it() {
        // 40 000 tokens makes the header a few hundred KB: bigger than nothing,
        // far smaller than the 8 GiB the server claims the file to be.
        let header = llama_like(40_000).header_bytes();
        let virtual_size: u64 = 8 * 1024 * 1024 * 1024;
        let hub = fake_hub(header.clone(), virtual_size, true);
        let source = LiveGgufSource::with_hub(&hub.base);
        let mut opened = source
            .open(&GgufRef::Hub {
                owner: "o".into(),
                repo: "r".into(),
                variant: Some("Q4_K_M".into()),
            })
            .unwrap();
        assert_eq!(opened.size, virtual_size);
        assert_eq!(opened.description, "o/r: m-Q4_K_M.gguf");
        let parsed = parse_gguf_header(&mut opened.reader).unwrap();
        assert_eq!(parsed.block_count, Some(32));
        let ranges = hub.ranges.lock().unwrap().clone();
        assert!(
            !ranges.is_empty() && ranges.iter().all(|r| r != "none"),
            "{ranges:?}"
        );
        let fetched: u64 = ranges
            .iter()
            .map(|r| {
                let (start, end) = r.split_once('-').unwrap();
                end.parse::<u64>().unwrap() - start.parse::<u64>().unwrap() + 1
            })
            .sum();
        assert!(
            fetched <= 2 * WINDOW_BYTES && fetched < virtual_size / 1000,
            "{fetched} bytes were requested for a header of {} bytes: {ranges:?}",
            header.len()
        );
    }

    #[test]
    fn a_server_that_ignores_range_is_refused_rather_than_streamed() {
        let hub = fake_hub(llama_like(10).header_bytes(), 1 << 30, false);
        let source = LiveGgufSource::with_hub(&hub.base);
        let mut opened = source
            .open(&GgufRef::Hub {
                owner: "o".into(),
                repo: "r".into(),
                variant: Some("Q4_K_M".into()),
            })
            .unwrap();
        let error = parse_gguf_header(&mut opened.reader)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("does not support reading part of a file"),
            "{error}"
        );
    }

    #[test]
    fn a_missing_repository_is_reported_as_not_found() {
        let hub = fake_hub(Vec::new(), 1, true);
        let source = LiveGgufSource::with_hub(&hub.base);
        let error = source
            .open(&GgufRef::Hub {
                owner: "nobody".into(),
                repo: "nothing".into(),
                variant: Some("Q4_K_M".into()),
            })
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("was not found, or its repository is gated or private"),
            "{error}"
        );
    }

    #[test]
    fn the_reader_never_fetches_more_than_its_budget() {
        let mut reader = RangedReader::new(
            ureq::AgentBuilder::new().build(),
            "http://127.0.0.1:1/unused".into(),
            1 << 40,
        );
        reader.fetched = MAX_FETCH_BYTES;
        let mut buf = [0_u8; 1];
        let error = reader.read(&mut buf).unwrap_err().to_string();
        assert!(error.contains("not a GGUF header read"), "{error}");
    }

    #[test]
    fn seeking_within_the_window_costs_no_request_and_past_the_end_reads_nothing() {
        let header = llama_like(10).header_bytes();
        let hub = fake_hub(header, 1 << 20, true);
        let mut reader = RangedReader::new(
            ureq::AgentBuilder::new().build(),
            format!("{}/o/r/resolve/main/m-Q4_K_M.gguf", hub.base),
            1 << 20,
        );
        let mut four = [0_u8; 4];
        reader.read_exact(&mut four).unwrap();
        assert_eq!(&four, b"GGUF");
        reader.seek(SeekFrom::Current(100)).unwrap();
        reader.read_exact(&mut four).unwrap();
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_exact(&mut four).unwrap();
        assert_eq!(hub.ranges.lock().unwrap().len(), 1);
        assert_eq!(reader.fetched(), 1 << 20);
        reader.seek(SeekFrom::Start(1 << 21)).unwrap();
        assert_eq!(reader.read(&mut four).unwrap(), 0);
        assert!(reader.seek(SeekFrom::Current(-(1 << 30))).is_err());
    }

    #[test]
    fn a_file_that_exists_wins_over_the_hub_reading_of_its_name() {
        // `m/x:y.gguf` has the shape of `owner/repo:variant`. When such a file is
        // there it is the file; when it is not, the same string is the hub's.
        let exists = |path: &Path| path == Path::new("m/x:y.gguf");
        assert_eq!(
            parse_gguf_ref_with("m/x:y.gguf", &exists),
            Some(GgufRef::Local(PathBuf::from("m/x:y.gguf")))
        );
        assert_eq!(
            parse_gguf_ref_with("m/x:y.gguf", &|_| false),
            Some(GgufRef::Hub {
                owner: "m".into(),
                repo: "x".into(),
                variant: Some("y.gguf".into())
            })
        );
        // A `.gguf` name that does not exist is a path that cannot be opened, not
        // a repository to ask the hub about.
        assert_eq!(
            parse_gguf_ref_with("nosuch.gguf", &|_| false),
            Some(GgufRef::Local(PathBuf::from("nosuch.gguf")))
        );
    }

    #[test]
    fn a_variant_may_carry_a_directory_only_when_it_names_a_gguf_file() {
        assert_eq!(
            parse_gguf_ref("o/r:b/m-Q4_K_M.gguf"),
            Some(GgufRef::Hub {
                owner: "o".into(),
                repo: "r".into(),
                variant: Some("b/m-Q4_K_M.gguf".into())
            })
        );
        // None of these is a hub name: a directory without a file name, a
        // traversal, an empty segment, a backslash, an escape. The ones ending in
        // `.gguf` are read as local paths (which then cannot be opened), never
        // sent to the hub.
        for rejected in [
            "o/r:b/Q4_K_M",
            "o/r:../m.gguf",
            "o/r:b/../m.gguf",
            "o/r:/m.gguf",
            "o/r:b//m.gguf",
            "o/r:b\\m.gguf",
            "o/r:b/m%2F.gguf",
        ] {
            assert!(
                !matches!(parse_gguf_ref(rejected), Some(GgufRef::Hub { .. })),
                "{rejected:?}"
            );
        }
    }

    #[test]
    fn shards_of_two_different_models_are_not_one_model() {
        let two_sets = [
            file("a/m-Q4_K_M-00001-of-00002.gguf", 1),
            file("a/m-Q4_K_M-00002-of-00002.gguf", 1),
            file("b/m-Q4_K_M-00001-of-00003.gguf", 1),
            file("b/m-Q4_K_M-00002-of-00003.gguf", 1),
            file("b/m-Q4_K_M-00003-of-00003.gguf", 1),
        ];
        let error = select_gguf_file(&two_sets, "Q4_K_M")
            .unwrap_err()
            .to_string();
        assert!(error.contains("matches several files"), "{error}");
        // Naming one shard exactly still selects it.
        assert_eq!(
            select_gguf_file(&two_sets, "b/m-Q4_K_M-00001-of-00003.gguf")
                .unwrap()
                .name,
            "b/m-Q4_K_M-00001-of-00003.gguf"
        );
        // The same stem with a different shard count is a different split.
        let recut = [
            file("m-Q4_K_M-00001-of-00002.gguf", 1),
            file("m-Q4_K_M-00001-of-00003.gguf", 1),
        ];
        assert!(select_gguf_file(&recut, "Q4_K_M").is_err());
        // A match that is not shards at all is never "the first shard".
        let mixed = [
            file("m-Q4_K_M-00001-of-00002.gguf", 1),
            file("other-Q4_K_M.gguf", 1),
        ];
        assert!(select_gguf_file(&mixed, "Q4_K_M").is_err());
    }

    fn hub_ref(variant: &str) -> GgufRef {
        parse_gguf_ref(&format!("o/r:{variant}")).unwrap()
    }

    #[test]
    fn an_exact_file_in_a_directory_is_reachable_from_the_reference_string() {
        // Two files share a name in different directories. The label is
        // ambiguous, and the error says how to be exact; doing what it says,
        // as the user would type it, reads that file and no other.
        let listing = r#"{"siblings":[{"rfilename":"a/m-Q4_K_M.gguf","size":1048576},{"rfilename":"b/m-Q4_K_M.gguf","size":1048576}]}"#;
        let header = llama_like(10).header_bytes();
        let hub = fake_hub_with(header, 1 << 20, Serve::Honour, listing.to_owned());
        let source = LiveGgufSource::with_hub(&hub.base);
        let error = source.open(&hub_ref("Q4_K_M")).err().unwrap().to_string();
        assert!(
            error.contains("matches several files") && error.contains("owner/repo:dir/file.gguf"),
            "{error}"
        );
        let mut opened = source.open(&hub_ref("b/m-Q4_K_M.gguf")).unwrap();
        assert_eq!(opened.description, "o/r: b/m-Q4_K_M.gguf");
        parse_gguf_header(&mut opened.reader).unwrap();
        let requests = hub.requests.lock().unwrap().clone();
        assert!(
            !requests.is_empty()
                && requests
                    .iter()
                    .all(|request| request.ends_with("/o/r/resolve/main/b/m-Q4_K_M.gguf")),
            "{requests:?}"
        );
    }

    #[test]
    fn a_range_that_starts_elsewhere_is_refused_rather_than_read_from_the_wrong_offset() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::WrongRange,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let error = parse_gguf_header(&mut opened.reader).unwrap_err();
        assert!(
            matches!(&error, GgufError::Io(_)) && error.to_string().contains("starts at"),
            "{error}"
        );
    }

    /// A `206` that does not say which bytes it carries is refused like one that
    /// names the wrong ones: the reader cannot know it starts where it asked.
    #[test]
    fn a_partial_answer_with_no_content_range_is_refused() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::NoContentRange,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let error = parse_gguf_header(&mut opened.reader).unwrap_err();
        assert!(
            matches!(&error, GgufError::Io(_)) && error.to_string().contains("an unstated offset"),
            "{error}"
        );
    }

    /// A file the listing gave no size for, whose `HEAD` gives none either, is
    /// refused with a reason rather than read as zero bytes long.
    #[test]
    fn a_head_with_no_content_length_is_refused() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::HeadWithoutLength,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf"}]}"#.to_owned(),
        );
        let error = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .err()
            .expect("a file of unknown size is not opened")
            .to_string();
        assert!(error.contains("did not report how large"), "{error}");
    }

    #[test]
    fn a_connection_that_drops_is_not_reported_as_a_header_that_ends() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::ShortBody,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let error = parse_gguf_header(&mut opened.reader).unwrap_err();
        // `Truncated` is "the GGUF header ends before it is complete": a claim
        // about the file that a dropped connection does not support.
        assert!(
            matches!(&error, GgufError::Io(_)) && error.to_string().contains("connection ended"),
            "{error}"
        );
    }

    #[test]
    fn a_short_but_well_formed_body_is_reported_as_the_connection_ending() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::ShortConsistent,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let error = parse_gguf_header(&mut opened.reader).unwrap_err();
        // The body ended cleanly, so the HTTP layer reported nothing: it is the
        // length check that says fewer bytes came than were asked for, and it must
        // not say the header ends (`Truncated`), which blames the file.
        assert!(
            matches!(&error, GgufError::Io(_))
                && error.to_string().contains("connection ended after")
                && !error.to_string().contains("bytes asked for:"),
            "{error}"
        );
    }

    #[test]
    fn a_gated_file_is_said_to_be_unreadable_without_offering_a_token() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Unauthorized,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let error = parse_gguf_header(&mut opened.reader)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("gated or private") && error.contains("no token is sent"),
            "{error}"
        );
        assert!(
            !error.contains("authentication"),
            "no token is sent, so authentication is not on offer: {error}"
        );
    }

    /// The hub answers 403 as well as 401 for a repository it will not serve to
    /// an anonymous client; both read as "gated or private", and neither as a
    /// generic status.
    #[test]
    fn a_forbidden_file_is_said_to_be_gated_or_private_like_an_unauthorized_one() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Forbidden,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let error = parse_gguf_header(&mut opened.reader)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("gated or private") && !error.contains("answered 403"),
            "{error}"
        );
    }

    /// `open` sets one deadline for the listing and the reads that follow; the
    /// reader it returns is bound by it, not by a fresh budget of its own.
    #[test]
    fn the_reader_open_returns_is_bound_by_the_budget_open_was_given() {
        let slow = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Slow,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&slow.base)
            .with_budget(Duration::from_millis(500))
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let began = Instant::now();
        assert!(parse_gguf_header(&mut opened.reader).is_err());
        assert!(
            began.elapsed() < Duration::from_millis(1400),
            "waited for the slow reply"
        );
    }

    #[test]
    fn a_variant_directory_may_be_at_most_eight_segments_deep() {
        let deep = |segments: usize| {
            let dirs = vec!["d"; segments - 1].join("/");
            format!("o/r:{dirs}/m-Q4_K_M.gguf")
        };
        assert!(matches!(
            parse_gguf_ref(&deep(8)),
            Some(GgufRef::Hub { .. })
        ));
        assert!(!matches!(
            parse_gguf_ref(&deep(9)),
            Some(GgufRef::Hub { .. })
        ));
    }

    /// The hub's redirect to its CDN may be relative, absolute or
    /// scheme-relative; none may carry the request from https to plain http.
    #[test]
    fn a_redirect_may_not_leave_https_for_plain_http() {
        let from = "https://hub.example/o/r/resolve/main/m.gguf?download=1";
        let refused = |location: &str| {
            redirect_target(from, location, "the model file")
                .unwrap_err()
                .to_string()
        };
        assert!(
            refused("http://cdn.example/x").contains("from https to plain http"),
            "an absolute downgrade"
        );
        assert!(
            refused("HTTP://cdn.example/x").contains("from https to plain http"),
            "the scheme is not case-sensitive"
        );
        assert!(refused("ftp://cdn.example/x").contains("not http(s)"));
        let allowed = |current: &str, location: &str| {
            redirect_target(current, location, "the model file").unwrap()
        };
        assert_eq!(
            allowed(from, "https://cdn.example/x"),
            "https://cdn.example/x"
        );
        assert_eq!(allowed(from, "//cdn.example/x"), "https://cdn.example/x");
        assert_eq!(
            allowed(from, "/api/x?y=http://z"),
            "https://hub.example/api/x?y=http://z"
        );
        assert_eq!(
            allowed(from, "other.gguf"),
            "https://hub.example/o/r/resolve/main/other.gguf"
        );
        // A plain-http mirror may stay on http, and may move up to https.
        assert_eq!(
            allowed("http://127.0.0.1:9/a/b", "http://127.0.0.1:8/c"),
            "http://127.0.0.1:8/c"
        );
        assert_eq!(
            allowed("http://127.0.0.1:9/a/b", "https://cdn.example/c"),
            "https://cdn.example/c"
        );
    }

    /// A server that redirects to itself is followed `MAX_REDIRECTS` times and
    /// then refused, relative `Location` and all.
    #[test]
    fn a_redirect_loop_is_stopped_after_the_limit() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let hits = Arc::new(Mutex::new(0_usize));
        let counted = Arc::clone(&hits);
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
                *counted.lock().unwrap() += 1;
                let _ = write!(
                    stream,
                    "HTTP/1.1 302 Found\r\nLocation: /again\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
            }
        });
        let error = send(
            &LiveGgufSource::agent(),
            "GET",
            &format!("{base}/start"),
            Instant::now() + Duration::from_secs(20),
            None,
            "the model file",
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("more than 5 times"), "{error}");
        assert_eq!(*hits.lock().unwrap(), MAX_REDIRECTS + 1);
    }

    #[test]
    fn a_listing_without_a_size_falls_back_to_the_files_own_length() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Honour,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf"}]}"#.to_owned(),
        );
        let opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        assert_eq!(opened.size, 1 << 20);
        let requests = hub.requests.lock().unwrap().clone();
        assert!(
            requests.iter().any(|request| request.starts_with("HEAD ")),
            "{requests:?}"
        );
    }

    #[test]
    fn a_file_the_listing_gave_no_size_for_is_still_named_in_a_refusal() {
        // A sibling the listing gave no size for is still a file the repository
        // has, so the "it has: ..." list names it.
        let files = [
            HubFile {
                name: "sized-Q8_0.gguf".into(),
                size: Some(1),
            },
            HubFile {
                name: "unsized-Q6_K.gguf".into(),
                size: None,
            },
        ];
        let error = select_gguf_file(&files, "Q2_K").unwrap_err().to_string();
        assert!(
            error.contains("sized-Q8_0.gguf") && error.contains("unsized-Q6_K.gguf"),
            "{error}"
        );
    }

    #[test]
    fn a_listing_beyond_the_cap_is_refused_not_cut_short() {
        let cap = usize::try_from(MAX_LISTING_BYTES).unwrap();
        // ASCII padding, and two-byte characters placed so that the cut falls
        // inside one: the size is what is reported either way, not bad text.
        for padding in ["x".repeat(cap), "é".repeat(cap / 2 + 1)] {
            let listing = format!(r#"{{"siblings":[],"pad":"{padding}"}}"#);
            let hub = fake_hub_with(Vec::new(), 1, Serve::Honour, listing);
            let error = LiveGgufSource::with_hub(&hub.base)
                .open(&hub_ref("Q4_K_M"))
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("is larger than 16 MiB"), "{error}");
        }
    }

    /// A range answer that runs on past the bytes asked for is read only as far
    /// as asked. The header spans two windows, so a window that kept the extra
    /// bytes would hand the parser `0xFF` where the second window should begin.
    #[test]
    fn a_range_answer_longer_than_asked_is_read_only_as_far_as_asked() {
        let header = llama_like(400_000).header_bytes();
        assert!(
            header.len() as u64 > WINDOW_BYTES,
            "the header must span two windows"
        );
        let hub = fake_hub_with(
            header.clone(),
            1 << 30,
            Serve::Overlong,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1073741824}]}"#.to_owned(),
        );
        let mut opened = LiveGgufSource::with_hub(&hub.base)
            .open(&hub_ref("Q4_K_M"))
            .unwrap();
        let parsed = parse_gguf_header(&mut opened.reader).unwrap();
        let direct = parse_gguf_header(&mut Cursor::new(header)).unwrap();
        assert_eq!(parsed.data_offset, direct.data_offset);
        assert!(hub.ranges.lock().unwrap().len() >= 2);
    }

    /// A listing that never ends is cut at the cap and refused as too large,
    /// promptly: the read stops one byte past the cap rather than waiting for a
    /// body that does not end.
    #[test]
    fn an_endless_listing_is_cut_at_the_cap() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                thread::spawn(move || {
                    let mut request = Vec::new();
                    let mut byte = [0_u8; 1];
                    while !request.ends_with(b"\r\n\r\n") {
                        if stream.read(&mut byte).unwrap_or(0) == 0 {
                            return;
                        }
                        request.push(byte[0]);
                    }
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: \
                         close\r\n\r\n{{\"siblings\":[],\"pad\":\""
                    );
                    // Twice the cap, then the connection is held open: a reader
                    // with no cap would wait here until its timeout.
                    let chunk = vec![b'x'; 1 << 20];
                    for _ in 0..((2 * MAX_LISTING_BYTES) >> 20) {
                        if stream.write_all(&chunk).is_err() {
                            return;
                        }
                    }
                    thread::sleep(Duration::from_secs(90));
                });
            }
        });
        let began = Instant::now();
        let error = LiveGgufSource::with_hub(&base)
            .open(&hub_ref("Q4_K_M"))
            .err()
            .expect("an endless listing is refused")
            .to_string();
        assert!(error.contains("is larger than 16 MiB"), "{error}");
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "took {:?}",
            began.elapsed()
        );
    }

    #[test]
    fn the_whole_read_has_a_deadline_not_only_each_request() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Honour,
            r#"{"siblings":[{"rfilename":"m-Q4_K_M.gguf","size":1048576}]}"#.to_owned(),
        );
        let url = format!("{}/o/r/resolve/main/m-Q4_K_M.gguf", hub.base);
        let mut spent = RangedReader::new(ureq::AgentBuilder::new().build(), url, 1 << 20)
            .with_deadline(Instant::now());
        let mut buf = [0_u8; 4];
        let error = spent.read(&mut buf).unwrap_err().to_string();
        assert!(error.contains("took longer than"), "{error}");
        assert!(
            hub.requests.lock().unwrap().is_empty(),
            "a request was made after the deadline"
        );
        // A reply slower than what is left is cut off, not waited for.
        let slow = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Slow,
            String::new(),
        );
        let url = format!("{}/o/r/resolve/main/m-Q4_K_M.gguf", slow.base);
        let mut reader = RangedReader::new(ureq::AgentBuilder::new().build(), url, 1 << 20)
            .with_deadline(Instant::now() + Duration::from_millis(300));
        let began = Instant::now();
        assert!(reader.read(&mut buf).is_err());
        assert!(
            began.elapsed() < Duration::from_millis(1400),
            "waited for the slow reply"
        );
    }

    #[test]
    fn a_path_that_is_not_a_regular_file_is_refused_without_being_opened() {
        let dir = std::env::temp_dir().join(format!("rocm-gguf-kind-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = LiveGgufSource::with_hub("http://127.0.0.1:1");
        let error = source
            .open(&GgufRef::Local(dir.clone()))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("is not a regular file"), "{error}");
        // Opening a named pipe would block until something wrote to it.
        #[cfg(unix)]
        {
            let fifo = dir.join("pipe.gguf");
            let made = std::process::Command::new("mkfifo").arg(&fifo).status();
            if made.is_ok_and(|status| status.success()) {
                let error = source
                    .open(&GgufRef::Local(fifo))
                    .err()
                    .unwrap()
                    .to_string();
                assert!(error.contains("is not a regular file"), "{error}");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn path_segments_are_percent_encoded() {
        let encode = crate::report_delivery::percent_encode;
        assert_eq!(encode("m Q4+K.gguf"), "m%20Q4%2BK.gguf");
        assert_eq!(encode("a-b_c.d~e"), "a-b_c.d~e");
    }

    /// A listing of `(name, size)` pairs, as the hub returns it.
    fn listing_of(files: &[(&str, u64)]) -> String {
        let siblings: Vec<String> = files
            .iter()
            .map(|(name, size)| format!(r#"{{"rfilename":"{name}","size":{size}}}"#))
            .collect();
        format!(r#"{{"siblings":[{}]}}"#, siblings.join(","))
    }

    /// Which files of the repository were actually fetched, in request order
    /// and without the repeats a multi-window read would make.
    fn files_fetched(hub: &FakeHub) -> Vec<String> {
        let mut seen: Vec<String> = Vec::new();
        for request in hub.requests.lock().unwrap().iter() {
            let name = request
                .rsplit("/resolve/main/")
                .next()
                .unwrap_or(request)
                .to_owned();
            if !seen.contains(&name) {
                seen.push(name);
            }
        }
        seen
    }

    /// Which quantizations a repository offers, and in what order they are
    /// read: projectors are not models, the shards of one split model are one
    /// entry, and the smallest comes first.
    #[test]
    fn a_repositorys_quantizations_drop_projectors_collapse_shards_and_sort_smallest_first() {
        let files = [
            file("m-Q8_0.gguf", 8),
            file("mmproj-m-f16.gguf", 2),
            file("m-Q2_K.gguf", 2),
            file("notes.md", 1),
            file("m-F16-00002-of-00003.gguf", 5),
            file("m-F16-00001-of-00003.gguf", 5),
            file("m-F16-00003-of-00003.gguf", 5),
            HubFile {
                name: "m-unsized.gguf".to_owned(),
                size: None,
            },
        ];
        let names: Vec<String> = repository_quantizations(&files)
            .into_iter()
            .map(|file| file.name)
            .collect();
        assert_eq!(
            names,
            [
                "m-Q2_K.gguf",
                "m-F16-00001-of-00003.gguf",
                "m-Q8_0.gguf",
                "m-unsized.gguf",
            ],
            "projectors and non-GGUFs are left out, the three shards are one entry (the first), \
             and a file the listing did not size comes last"
        );
    }

    /// The repository arm reads one header per quantization -- never one header
    /// reused for the rest -- and reads them smallest first. The hub's own
    /// request log is the evidence: one file fetched per quantization, in size
    /// order.
    #[test]
    fn every_quantization_of_a_repository_gets_its_own_header_read_smallest_first() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Honour,
            listing_of(&[
                ("m-Q8_0.gguf", 3 << 20),
                ("mmproj-m-f16.gguf", 1 << 20),
                ("m-Q2_K.gguf", 1 << 20),
                ("m-Q4_K_M.gguf", 2 << 20),
            ]),
        );
        let probe = LiveGgufSource::with_hub(&hub.base)
            .probe_quantizations("o", "r")
            .unwrap();
        assert_eq!(probe.projectors, 1, "the projector is counted, not sized");
        let read: Vec<(&str, bool)> = probe
            .quants
            .iter()
            .map(|quant| {
                (
                    quant.file.as_str(),
                    matches!(quant.outcome, QuantProbeOutcome::Read(_)),
                )
            })
            .collect();
        assert_eq!(
            read,
            [
                ("m-Q2_K.gguf", true),
                ("m-Q4_K_M.gguf", true),
                ("m-Q8_0.gguf", true),
            ]
        );
        // Each quantization is sized against its own file's size, which is what
        // makes a per-file header necessary rather than one header scaled.
        let sizes: Vec<Option<u64>> = probe.quants.iter().map(|quant| quant.size).collect();
        assert_eq!(sizes, [Some(1 << 20), Some(2 << 20), Some(3 << 20)]);
        assert_eq!(
            files_fetched(&hub),
            ["m-Q2_K.gguf", "m-Q4_K_M.gguf", "m-Q8_0.gguf"],
            "the projector must never be fetched, and the order is smallest first"
        );
    }

    /// The cap on how many quantizations one command reads is a cap on
    /// requests, not only on what the output says: the files past it are never
    /// asked for, and each is reported as not estimated with the reason.
    #[test]
    fn a_repository_larger_than_the_cap_stops_requesting_and_says_which_were_not_read() {
        let over = MAX_PROBED_QUANTIZATIONS + 3;
        let names: Vec<String> = (0..over)
            .map(|index| format!("m-Q{index:02}_K.gguf"))
            .collect();
        let files: Vec<(&str, u64)> = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.as_str(), (index as u64 + 1) << 20))
            .collect();
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            Serve::Honour,
            listing_of(&files),
        );
        let probe = LiveGgufSource::with_hub(&hub.base)
            .probe_quantizations("o", "r")
            .unwrap();
        assert_eq!(probe.quants.len(), over, "every quantization gets a row");
        assert_eq!(
            files_fetched(&hub).len(),
            MAX_PROBED_QUANTIZATIONS,
            "the cap must stop the requests, not just the wording"
        );
        for quant in &probe.quants[MAX_PROBED_QUANTIZATIONS..] {
            assert!(
                matches!(
                    quant.outcome,
                    QuantProbeOutcome::NotRead {
                        reason: NotProbed::TooManyQuantizations,
                        ..
                    }
                ),
                "{quant:?}"
            );
        }
        assert!(
            probe.quants[..MAX_PROBED_QUANTIZATIONS]
                .iter()
                .all(|quant| matches!(quant.outcome, QuantProbeOutcome::Read(_))),
            "{:?}",
            probe.quants
        );
    }

    /// The budget is shared by the whole repository read, so a hub too slow to
    /// answer them all stops making requests rather than spending a fresh
    /// deadline on each file. The request log is the proof: the quantizations
    /// after the budget ran out were never asked for.
    #[test]
    fn a_repository_read_that_runs_out_of_budget_stops_requesting() {
        let hub = fake_hub_with(
            llama_like(10).header_bytes(),
            1 << 20,
            // Every answer for a model file takes 1.5 s.
            Serve::Slow,
            listing_of(&[
                ("m-Q2_K.gguf", 1 << 20),
                ("m-Q4_K_M.gguf", 2 << 20),
                ("m-Q5_K_M.gguf", 3 << 20),
                ("m-Q8_0.gguf", 4 << 20),
                ("m-F16.gguf", 5 << 20),
            ]),
        );
        let began = Instant::now();
        let probe = LiveGgufSource::with_hub(&hub.base)
            .with_budget(Duration::from_secs(2))
            .probe_quantizations("o", "r")
            .unwrap();
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "a deadline per file would have taken 7.5 s: {:?}",
            began.elapsed()
        );
        assert_eq!(probe.quants.len(), 5, "every quantization still gets a row");
        let fetched = files_fetched(&hub);
        assert!(
            fetched.len() < 5,
            "the budget did not stop the requests: {fetched:?}"
        );
        assert!(
            probe
                .quants
                .iter()
                .any(|quant| matches!(quant.outcome, QuantProbeOutcome::Read(_))),
            "premise: at least one header must be read before the budget runs out, or this \
             proves nothing about stopping: {:?}",
            probe.quants
        );
        for quant in &probe.quants {
            if fetched.contains(&quant.file) {
                // The other half, and the one that discriminates. This hub
                // answers every request it is given -- slowly, never with a
                // refusal -- so a row it did serve may not come back blaming
                // the file. `Unreadable` here would mean the clock running out
                // mid-request had been classified as the hub saying no, which
                // is the misreading the row's whole purpose is to avoid: it
                // sends the user to fix a file that is fine. A loop that
                // checked only the unfetched rows never reached a row that had
                // been through the classifier at all.
                assert!(
                    !matches!(
                        quant.outcome,
                        QuantProbeOutcome::NotRead {
                            reason: NotProbed::Unreadable,
                            ..
                        }
                    ),
                    "`{}` was fetched from a hub that answers everything, so running out of \
                     time may not be reported as the file being unreadable: {quant:?}",
                    quant.file
                );
            } else {
                assert!(
                    matches!(
                        quant.outcome,
                        QuantProbeOutcome::NotRead {
                            reason: NotProbed::BudgetSpent,
                            ..
                        }
                    ),
                    "`{}` was never fetched, so it has to say the budget ran out: {quant:?}",
                    quant.file
                );
            }
        }
    }
}
