// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The archive-content half of `cargo xtask verify-dist`: whether a release
//! archive holds exactly one top-level directory, no unsafe or duplicate entry,
//! and the required bundle files, non-empty, with the executables executable.
//!
//! Both archive kinds are read on every host, because a Linux job verifies the
//! Windows `.zip` it downloaded and a Windows job its own. Reading never extracts
//! anything: only entry metadata is looked at, so a hostile name cannot reach the
//! file system.
//!
//! A path is a duplicate when two entries normalise to it. For a `.zip` there is
//! one more case: the `zip` crate keeps one record per byte-identical name, so
//! two central-directory records with one name reach [`read_zip_members`] as a
//! single member. The crate reports that fact through
//! `ZipArchive::has_duplicate_names`, which is where [`ZipMembers`] takes it from;
//! it does not say which name repeats.
//!
//! A `.tar.gz` is read through every gzip member, as Python's gzip reader reads
//! it, so a tar stream split across members at an entry boundary is one archive.
//!
//! The tar records are read raw, and a member's name and size are derived here the
//! way the script's Python `tarfile` derives them, not taken from the `tar` crate's
//! own view of an entry: the crate joins a ustar prefix only for ustar magic, keeps
//! the first of a repeated pax record where `tarfile` keeps the last, attaches the
//! extension records pending before a global header to the global header, and
//! applies a long name or pax header only when its own header has GNU or ustar magic
//! (`read_tar_members`, `read_member`). Where the two cannot be made to agree, the
//! archive is refused: a pax global header that sets `path`, `size` or a
//! `GNU.sparse.*` record, one that follows an entry's extension records, repeated
//! `path` or `size` records, a `GNU.sparse.*` record, a pax `path` that contradicts
//! a GNU long name, a pax `size` that is not the header's own, a directory header
//! that states a size, and a GNU sparse entry. An entry's type is read as `tarfile`
//! reads it as well: a NUL type byte with a trailing slash on the header's own name is
//! a directory.
//!
//! # The invariant the reader is built on
//!
//! A name the gate compares, counts or joins is the same string to the script's
//! Python reader, or the archive is refused. The gate never takes a name from the
//! `tar` or `zip` crate's own decoding where that can differ from Python's: it
//! builds the name from the raw bytes by rules that are `tarfile`'s and
//! `zipfile`'s own, or a refusal. The reader can be checked against this list as a
//! whole:
//!
//! - **Every member name is valid UTF-8 and holds no NUL**, in a tar and in a zip
//!   (`utf8_member_name`, `zip_member_name`). `tarfile` reads a name with
//!   `surrogateescape` and keeps two names that differ only in a byte that is not
//!   UTF-8 apart, where a lossy copy gives both one `U+FFFD` (and two such roots
//!   one directory); `zipfile` ends a name at its first NUL, where the crate keeps
//!   it (and two names that differ after it are a repeated path).
//! - **A tar name is built as `tarfile` builds it**: the header name, the ustar
//!   `prefix` (whatever the magic) and a GNU long name each end at their first NUL;
//!   the prefix is joined to the header name; a long name replaces the result; a pax
//!   `path` replaces that only when it agrees with the long name.
//! - **A zip name is ASCII, or flagged as UTF-8 and valid UTF-8.** `zipfile` reads
//!   an unflagged name as cp437 and the crate reads it as UTF-8 when it can, so a
//!   non-ASCII unflagged name is two different strings. A name does not end in a
//!   backslash, which is a directory to `zipfile` on a Windows host and a file on a
//!   Linux one, and its entry has no Unicode Path extra field, which the Python
//!   versions that read it (3.13 does) apply to the name and the crate applies too.
//! - **Type and size are read as `tarfile` reads them**, or the archive is refused,
//!   as listed above.
//! - **A pax payload is parsed by the gate's own parser**, `tarfile`'s grammar
//!   (`parse_pax_records` in [`crate::verify_dist_pax`], whose docs compare each
//!   point with `tarfile`), for a local and a global header alike, and never by the
//!   `tar` crate's `PaxExtensions`, which takes a signed length, ends its records
//!   at a blank line and takes a record with no newline. A payload that does not
//!   fit the grammar is refused. The grammar is applied to the whole block the
//!   record sits in, its data and the padding after it, as `tarfile` reads it
//!   (`Extension::apply`, `Capture`): a pax record in the padding is a record, a
//!   long name with no NUL in its data runs on into the padding, and anything but
//!   NULs after the records is refused.
//! - **What is then compared is the normalised name** (`normalized_archive_name`, a
//!   port of the script's): `\` is `/`, `.` and `..` components collapse, and an
//!   empty, absolute, `..` or drive-qualified path is refused. Case, trailing dots
//!   and spaces and Unicode normalisation are not judged, as the script did not.
//!
//! The names of the files around the archive (the archive itself, its sidecars and
//! the other files in `dist`) follow the same rule in [`crate::verify_dist`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use flate2::read::MultiGzDecoder;
use tar::EntryType;
use zip::read::ZipFile;
use zip::{ExtraField, ZipArchive};

use crate::verify_dist_pax::{Capture, Tee, parse_pax_records};

/// Files every Linux bundle must carry. First-party engines are built into
/// `rocm`, so no `rocm-engine-*` binary is part of the shipped bundle.
const LINUX_REQUIRED: &[&str] = &[
    "bin/rocm",
    "bin/rocmd",
    "README.md",
    "LICENSE.TXT",
    "install.sh",
];
/// Files every Windows bundle must carry.
const WINDOWS_REQUIRED: &[&str] = &[
    "bin/rocm.exe",
    "bin/rocmd.exe",
    "README.md",
    "LICENSE.TXT",
    "install.ps1",
];
/// The Linux files that must have an execute bit. A zip entry's mode is not
/// checked.
const LINUX_EXECUTABLES: &[&str] = &["bin/rocm", "bin/rocmd", "install.sh"];

/// What kind of entry an archive member is, reduced to what the checks need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Directory,
    /// A device, FIFO, symbolic link or hard link: never part of a release bundle.
    Special,
    /// Anything else the format can hold. It still takes part in the path checks.
    Other,
}

/// One archive member, as read from the archive's own headers.
struct Member {
    name: String,
    kind: Kind,
    size: u64,
    /// The permission bits. Only tar entries carry any that are checked.
    mode: u32,
}

/// The facts about one regular file in the bundle.
struct FileFacts {
    size: u64,
    mode: u32,
}

/// POSIX `normpath`, without touching the file system: repeated separators
/// collapse, `.` components are dropped and `a/..` pairs cancel. A leading `..` is
/// kept, exactly two leading slashes are kept, and three or more become one. What
/// it leaves behind (a leading `..`, a leading `/`) is exactly what the checks
/// below reject.
fn posix_normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".to_owned();
    }
    let mut initial_slashes = usize::from(path.starts_with('/'));
    if path.starts_with("//") && !path.starts_with("///") {
        initial_slashes = 2;
    }
    let mut kept: Vec<&str> = Vec::new();
    for component in path.split('/') {
        if component.is_empty() || component == "." {
            continue;
        }
        if component != ".."
            || (initial_slashes == 0 && kept.is_empty())
            || kept.last().is_some_and(|last| *last == "..")
        {
            kept.push(component);
        } else if !kept.is_empty() {
            kept.pop();
        }
    }
    let joined = kept.join("/");
    let normalized = format!("{}{joined}", "/".repeat(initial_slashes));
    if normalized.is_empty() {
        ".".to_owned()
    } else {
        normalized
    }
}

/// The entry name with backslashes read as separators and `.`/`..`/repeated
/// separators collapsed, or an error for a name that is empty, absolute, escapes
/// the archive, or names a drive.
fn normalized_archive_name(name: &str) -> Result<String> {
    let normalized = posix_normpath(&name.replace('\\', "/"));
    if normalized.is_empty() || normalized == "." {
        bail!("archive contains an empty path entry: {name:?}");
    }
    if normalized.starts_with('/') || name.starts_with('\\') {
        bail!("archive contains an absolute path entry: {name:?}");
    }
    let parts: Vec<&str> = normalized.split('/').collect();
    if parts
        .iter()
        .any(|part| part.is_empty() || *part == "." || *part == "..")
    {
        bail!("archive contains an unsafe path entry: {name:?}");
    }
    if parts.first().is_some_and(|first| first.contains(':')) {
        bail!("archive contains a drive-qualified path entry: {name:?}");
    }
    Ok(normalized)
}

/// The path below the bundle directory, or `None` for the directory itself.
fn relative_bundle_path<'a>(path: &'a str, top_level: &str) -> Result<Option<&'a str>> {
    if path == top_level {
        return Ok(None);
    }
    match path
        .strip_prefix(top_level)
        .and_then(|rest| rest.strip_prefix('/'))
    {
        Some(relative) => Ok(Some(relative)),
        None => bail!("archive path escaped top-level directory: {path}"),
    }
}

/// The one top-level directory every entry sits under.
fn validate_top_level(paths: &BTreeSet<String>, archive_name: &str) -> Result<String> {
    let top_levels: BTreeSet<&str> = paths
        .iter()
        .map(|path| path.split('/').next().unwrap_or(path))
        .collect();
    if top_levels.len() != 1 {
        let joined = top_levels.into_iter().collect::<Vec<_>>().join(", ");
        bail!("{archive_name} must contain exactly one top-level directory; found {joined}");
    }
    Ok(top_levels
        .into_iter()
        .next()
        .map(str::to_owned)
        .unwrap_or_default())
}

/// Whether the file name ends in `.zip`, in any letter case.
fn is_zip_name(name: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("zip"))
}

/// The required and executable files for an archive, by its extension.
fn required_for_archive(name: &str) -> Result<(&'static [&'static str], &'static [&'static str])> {
    if is_zip_name(name) {
        Ok((WINDOWS_REQUIRED, &[]))
    } else if name.to_lowercase().ends_with(".tar.gz") {
        Ok((LINUX_REQUIRED, LINUX_EXECUTABLES))
    } else {
        bail!("unsupported archive extension: {name}")
    }
}

fn archive_file_name(archive: &Path) -> String {
    archive
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The most a tar extension record (a pax header, a GNU long name or link) may
/// hold. A real one is a few records or one path; the bound keeps a record that
/// claims gigabytes from being read into memory.
const MAX_EXTENSION_BYTES: u64 = 64 * 1024;

/// Where a tar header holds its type byte, its name and its ustar `prefix`.
const TYPEFLAG: usize = 156;
const NAME: std::ops::Range<usize> = 0..100;
const PREFIX: std::ops::Range<usize> = 345..500;

const GNU_LONG_NAME: u8 = b'L';
const GNU_LONG_LINK: u8 = b'K';
const PAX_LOCAL: u8 = b'x';
/// A Solaris pax header: `tarfile` reads it as a pax `x` header, and the `tar`
/// crate does not know it.
const PAX_LOCAL_SOLARIS: u8 = b'X';
const PAX_GLOBAL: u8 = b'g';
const GNU_SPARSE: u8 = b'S';

fn invalid_pax(message: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

/// The bytes of a C-string field up to its first NUL, as `tarfile` reads one.
fn until_nul(bytes: &[u8]) -> &[u8] {
    bytes
        .iter()
        .position(|byte| *byte == 0)
        .map_or(bytes, |end| &bytes[..end])
}

/// Whether a pax key is one of the sparse-file records, `GNU.sparse.name`,
/// `GNU.sparse.size`, `GNU.sparse.realsize` and the rest. The script's `tarfile`
/// applied the first as the entry's name and the other two as its size; this
/// reader applies none of them.
fn is_sparse_key(key: &[u8]) -> bool {
    key.starts_with(b"GNU.sparse.")
}

/// Whether a pax record sets what the gate judges an entry by, its name or size,
/// as `tarfile` reads it.
fn sets_name_or_size(key: &[u8]) -> bool {
    matches!(key, b"path" | b"size") || is_sparse_key(key)
}

/// The `path` and `size` records of a pax header, as the bytes after the `=`.
#[derive(Default)]
struct PaxRecords {
    path: Option<Vec<u8>>,
    size: Option<Vec<u8>>,
}

/// The extension records read since the last entry, which describe the entry that
/// comes next. The reader gathers them itself, from the raw records, because the
/// `tar` crate's own gathering applies them to whatever record follows, a global
/// header included, and only when a header's magic is GNU or ustar.
#[derive(Default)]
struct Pending {
    /// A GNU long name (`L`), cut at its first NUL as `tarfile` reads it.
    long_name: Option<Vec<u8>>,
    /// Whether a GNU long link (`K`) was read. A link target is not judged.
    long_link: bool,
    /// The records of a pax local header (`x`, or a Solaris `X`).
    pax: Option<PaxRecords>,
}

impl Pending {
    const fn is_empty(&self) -> bool {
        self.long_name.is_none() && !self.long_link && self.pax.is_none()
    }
}

/// The data of an extension record, up to [`MAX_EXTENSION_BYTES`].
fn read_extension(
    entry: &mut tar::Entry<'_, impl std::io::Read>,
    what: &str,
) -> std::io::Result<Vec<u8>> {
    use std::io::Read;

    if entry.size() > MAX_EXTENSION_BYTES {
        return Err(invalid_pax(format!(
            "a {what} holds {} bytes, more than the {MAX_EXTENSION_BYTES} read",
            entry.size()
        )));
    }
    let mut data = Vec::new();
    entry.read_to_end(&mut data)?;
    Ok(data)
}

/// The records of a pax local header, refusing the ones `tarfile` and this reader
/// would read differently.
///
/// Both apply `path` and `size`, so one of each is fine. They part ways when a
/// record repeats (`tarfile` keeps the last), and on a `GNU.sparse.*` record
/// (`tarfile` applies it as the name or size, and this reader does not).
fn parse_local_pax(data: &[u8]) -> std::io::Result<PaxRecords> {
    let mut records = PaxRecords::default();
    for record in parse_pax_records(data)? {
        let key = record.key.as_slice();
        let shown = String::from_utf8_lossy(key);
        if is_sparse_key(key) {
            return Err(invalid_pax(format!(
                "a pax header sets `{shown}`, a sparse-file record that `tarfile` applies as the \
                 entry's name or size and this reader does not"
            )));
        }
        let slot = match key {
            b"path" => &mut records.path,
            b"size" => &mut records.size,
            _ => continue,
        };
        if slot.replace(record.value).is_some() {
            return Err(invalid_pax(format!(
                "a pax header sets `{shown}` more than once, and `tarfile` keeps the last where \
                 this reader keeps the first"
            )));
        }
    }
    Ok(records)
}

/// Refuse a pax global header that sets `path`, `size` or a `GNU.sparse.*` record.
///
/// The script's `tarfile` applied a global header's `path` and `size` (and the
/// sparse records that stand for them) to every entry after it, so it judged those
/// entries under the header's name and length and rejected an absolute or `..` path,
/// a second top-level directory, a repeated name, or a required file of size 0 that
/// way. This reader yields the header as metadata and applies none of them, so it
/// would judge the entries' own names and sizes and accept all of those. Refusing
/// the header is at least as strict as the script, and `cargo xtask package` writes
/// no global header (its `Builder` calls are in `package.rs`; the test
/// `a_bundle_built_by_xtask_package_passes_the_gate_that_follows_it` passes a bundle
/// it built through this reader), so it cannot refuse a bundle `package` builds.
/// Records that set anything else, such as the `comment` `git archive` writes, are
/// metadata and pass.
fn reject_overriding_global_header(data: &[u8]) -> std::io::Result<()> {
    for record in parse_pax_records(data)? {
        if sets_name_or_size(&record.key) {
            return Err(invalid_pax(format!(
                "a pax global header sets `{}`, which changes every later entry",
                String::from_utf8_lossy(&record.key)
            )));
        }
    }
    Ok(())
}

/// Refuse a global header that the extension records written just before it
/// would govern.
///
/// A pax `x` header or GNU long name describes the entry that follows it, and
/// `tarfile` carries one past a global header to that entry, so it judged an entry
/// under a `path` or `size` set before the global header. This reader hands the
/// records on only to the entry that follows them directly, so a global header in
/// between would drop them. Records that set neither, a comment or a long link
/// name, change nothing the gate judges and pass.
fn reject_extension_lost_to_global_header(pending: &Pending) -> std::io::Result<()> {
    if let Some(pax) = &pending.pax {
        for (key, set) in [("path", &pax.path), ("size", &pax.size)] {
            if set.is_some() {
                return Err(invalid_pax(format!(
                    "a pax header sets `{key}` and is followed by a pax global header, not by the \
                     entry it governs"
                )));
            }
        }
    }
    if pending.long_name.is_some() {
        return Err(invalid_pax(
            "a GNU long name is followed by a pax global header, not by the entry it governs"
                .to_owned(),
        ));
    }
    Ok(())
}

/// A pax `size` as a number, which must be plain digits: `tarfile` also takes
/// signs and underscores there, and reads a malformed value as 0.
fn plain_number(value: &[u8]) -> Option<u64> {
    if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(value).ok()?.parse().ok()
}

/// A tar name as the string the gate compares, counts and joins, which must be the
/// same string to `tarfile`.
///
/// A header name, a ustar prefix and a GNU long name end at their first NUL, as
/// `tarfile` ends them, so a NUL can only remain in a pax `path`, which `tarfile`
/// keeps whole. And `tarfile` reads a name with `surrogateescape`, which keeps the
/// bytes of one that is not UTF-8 apart: two roots that differ only in such a byte
/// are two roots to it, and one `U+FFFD` root to a lossy copy.
fn utf8_member_name(bytes: Vec<u8>) -> std::io::Result<String> {
    if bytes.contains(&0) {
        return Err(invalid_pax(format!(
            "the name {:?} holds a NUL byte",
            String::from_utf8_lossy(&bytes)
        )));
    }
    String::from_utf8(bytes).map_err(|error| {
        invalid_pax(format!(
            "the name {:?} is not valid UTF-8",
            String::from_utf8_lossy(error.as_bytes())
        ))
    })
}

/// The member a header describes, with what the extension records before it say.
///
/// The name is read as `tarfile` reads it: the header's own name up to its first
/// NUL, behind the ustar `prefix` whatever the header's magic, replaced by a GNU
/// long name, then by a pax `path`. The crate joins the prefix only for ustar
/// magic, so on any other header it would judge the name without it.
fn read_member(
    entry: &tar::Entry<'_, impl std::io::Read>,
    pending: Pending,
) -> std::io::Result<Member> {
    let header = entry.header();
    let block = header.as_bytes();
    let header_name = until_nul(&block[NAME]);
    let mut name = header_name.to_vec();
    let prefix = until_nul(&block[PREFIX]);
    if !prefix.is_empty() {
        let mut joined = prefix.to_vec();
        joined.push(b'/');
        joined.extend_from_slice(&name);
        name = joined;
    }
    let mut size = entry.size();
    let long_name = pending.long_name;
    if let Some(long) = &long_name {
        name.clone_from(long);
    }
    if let Some(pax) = pending.pax {
        if let Some(path) = pax.path {
            if long_name.is_some_and(|long| long != path) {
                return Err(invalid_pax(
                    "a GNU long name and a pax `path` name different paths for one entry, and \
                     `tarfile` and this reader pick different ones"
                        .to_owned(),
                ));
            }
            name = path;
        }
        if let Some(value) = pax.size {
            let pax_size = plain_number(&value)
                .ok_or_else(|| invalid_pax("a pax `size` that is not a plain number".to_owned()))?;
            if pax_size != size {
                return Err(invalid_pax(format!(
                    "a pax `size` of {pax_size} where the header says {size}: `tarfile` finds the \
                     next header after the pax size, and this reader reads past the header's"
                )));
            }
            size = pax_size;
        }
    }
    let typeflag = block[TYPEFLAG];
    if typeflag == GNU_SPARSE {
        return Err(invalid_pax(
            "a GNU sparse entry, whose size `tarfile` takes from a header field and whose \
             extra header blocks it reads, which this reader does not"
                .to_owned(),
        ));
    }
    // A NUL type byte is a regular file to the `tar` crate. `tarfile` reads one whose
    // own header name ends in a slash as a directory, the V7 form of one, and looks at
    // no other name: not the prefix, a long name or a pax path.
    let legacy_directory = typeflag == 0 && header_name.ends_with(b"/");
    let kind = if legacy_directory {
        Kind::Directory
    } else {
        match header.entry_type() {
            EntryType::Regular | EntryType::Continuous => Kind::File,
            EntryType::Directory => Kind::Directory,
            EntryType::Char
            | EntryType::Block
            | EntryType::Fifo
            | EntryType::Symlink
            | EntryType::Link => Kind::Special,
            _ => Kind::Other,
        }
    };
    // This reader skips a header's data blocks whatever its type. `tarfile` skips them
    // only for a regular file or a type it does not know, so after a directory with data
    // it reads the blocks as headers, and the entries in them are ones the gate never saw.
    if kind == Kind::Directory && size > 0 {
        return Err(invalid_pax(format!(
            "a directory header states a size of {size}: `tarfile` reads the data blocks after it \
             as headers where this reader skips them"
        )));
    }
    Ok(Member {
        name: utf8_member_name(name)?,
        kind,
        size,
        mode: header.mode()?,
    })
}

/// An extension record that has been read and not yet applied, because what
/// `tarfile` reads of it includes the padding that follows its data, which comes
/// with the next header.
struct Extension {
    /// The record's type byte: a GNU long name or link, or a pax header.
    kind: u8,
    /// Its data, the bytes the header's size field counts.
    payload: Vec<u8>,
}

impl Extension {
    /// Apply the record, read the way `tarfile` reads it: the block it sits in, the
    /// payload and the padding after it. `tarfile` ends a long name at the first NUL
    /// of the whole block, so a name with no NUL in its payload goes on into the
    /// padding, and it reads a pax record out of the padding too. The `tar` crate
    /// hands over the payload alone.
    fn apply(
        self,
        padding: &[u8],
        pending: &mut Pending,
        ends_in_global_header: &mut bool,
    ) -> std::io::Result<()> {
        let block = [self.payload.as_slice(), padding].concat();
        match self.kind {
            GNU_LONG_NAME => {
                if pending
                    .long_name
                    .replace(until_nul(&block).to_vec())
                    .is_some()
                {
                    return Err(invalid_pax(
                        "two GNU long names describe one entry".to_owned(),
                    ));
                }
            }
            GNU_LONG_LINK => {
                if std::mem::replace(&mut pending.long_link, true) {
                    return Err(invalid_pax(
                        "two GNU long links describe one entry".to_owned(),
                    ));
                }
            }
            PAX_LOCAL | PAX_LOCAL_SOLARIS => {
                if pending.pax.replace(parse_local_pax(&block)?).is_some() {
                    return Err(invalid_pax("two pax headers describe one entry".to_owned()));
                }
            }
            // A pax global header is metadata, not a member, and `tarfile` does not
            // list it either. One that overrides what is judged, or that cuts off
            // the records before it, is refused.
            _ => {
                reject_overriding_global_header(&block)?;
                reject_extension_lost_to_global_header(pending)?;
                *pending = Pending::default();
                *ends_in_global_header = true;
            }
        }
        Ok(())
    }
}

/// What an extension record is called in a message.
const fn extension_name(kind: u8) -> &'static str {
    match kind {
        GNU_LONG_NAME => "GNU long name",
        GNU_LONG_LINK => "GNU long link",
        PAX_GLOBAL => "pax global header",
        _ => "pax header",
    }
}

/// Every member of a `.tar.gz`, in archive order.
///
/// The stream is read through every gzip member, as Python's gzip reader reads it:
/// a tar stream split across members at an entry boundary is one archive.
///
/// The records are read raw (`Entries::raw`), and the extension records are
/// applied here: the `tar` crate otherwise decides what a record means from its
/// header's magic and attaches the pending records to whatever comes next, which is
/// not what `tarfile` does and so not what the script judged. An extension record is
/// applied once the padding after its data is known, which the stream hands over
/// while the next header is read (`Capture`).
fn read_tar_members(archive: &Path) -> std::io::Result<Vec<Member>> {
    let capture = Capture::default();
    let stream = Tee::new(MultiGzDecoder::new(File::open(archive)?), capture.clone());
    let mut package = tar::Archive::new(stream);
    let mut members = Vec::new();
    let mut pending = Pending::default();
    // Whether the last record read was a global header, with no entry after it yet.
    let mut ends_in_global_header = false;
    let mut deferred: Option<Extension> = None;
    for entry in package.entries()?.raw(true) {
        let mut entry = entry?;
        if let Some(extension) = deferred.take() {
            let padding = capture.padding_after(extension.payload.len());
            extension.apply(&padding, &mut pending, &mut ends_in_global_header)?;
        }
        let typeflag = entry.header().as_bytes()[TYPEFLAG];
        if matches!(
            typeflag,
            GNU_LONG_NAME | GNU_LONG_LINK | PAX_LOCAL | PAX_LOCAL_SOLARIS | PAX_GLOBAL
        ) {
            let payload = read_extension(&mut entry, extension_name(typeflag))?;
            capture.start();
            deferred = Some(Extension {
                kind: typeflag,
                payload,
            });
        } else {
            ends_in_global_header = false;
            members.push(read_member(&entry, std::mem::take(&mut pending))?);
        }
    }
    if let Some(extension) = deferred.take() {
        let padding = capture.padding_after(extension.payload.len());
        extension.apply(&padding, &mut pending, &mut ends_in_global_header)?;
    }
    // `tarfile` fetches the entry a header precedes and fails when the archive ends
    // first ("end of file header"), so an archive cut off there was rejected.
    if !pending.is_empty() {
        return Err(invalid_pax(
            "members found describing a future member but no future member found".to_owned(),
        ));
    }
    if ends_in_global_header {
        return Err(invalid_pax(
            "a pax global header is the last record, with no entry after it".to_owned(),
        ));
    }
    Ok(members)
}

/// The members of a `.zip`, in archive order, and whether its central directory
/// holds two records with one name.
struct ZipMembers {
    members: Vec<Member>,
    /// The crate keeps one record per byte-identical name, so a repeat is not in
    /// `members`; this is the crate's own report of it.
    repeats_a_name: bool,
}

/// The bit of a zip entry's flags that says its name is UTF-8.
const ZIP_UTF8_NAME_FLAG: u16 = 1 << 11;

/// The name a zip entry is judged under, taken only when it is the same string to
/// the script's `zipfile`.
///
/// `zipfile` ends a name at its first NUL, reads it as UTF-8 only when the entry's
/// UTF-8 flag is set and as cp437 otherwise (a failure when the flag is set and the
/// name is not UTF-8), turns a backslash into a separator only on a Windows host,
/// and, in the versions that read the Info-ZIP Unicode Path extra field (this
/// host's does), replaces the name with it when its CRC matches. The `zip` crate
/// decodes a name as UTF-8 when it can and as cp437 when it cannot, whatever the
/// flag, keeps a NUL, and applies the extra field too. A name that is ASCII, or
/// flagged and valid UTF-8, without a NUL, is one string to both. Anything else is
/// refused, rather than judged under one of two names.
fn zip_member_name(entry: &ZipFile<'_, File>) -> anyhow::Result<String> {
    let raw = entry.name_raw();
    let shown = String::from_utf8_lossy(raw);
    if entry
        .extra_data_fields()
        .any(|field| matches!(field, ExtraField::UnicodePath(_)))
    {
        bail!(
            "the zip entry {shown:?} carries a Unicode Path extra field, which `zipfile` may read as its name"
        );
    }
    if raw.contains(&0) {
        bail!("the zip entry {shown:?} has a NUL in its name, where `zipfile` ends the name");
    }
    // A name ending in a backslash is a file to `zipfile` on a Linux host and a
    // directory on a Windows one, so it has no single reading.
    if raw.ends_with(b"\\") {
        bail!("the zip entry {shown:?} has a name that ends in a backslash");
    }
    let flagged = entry.flags().as_u16() & ZIP_UTF8_NAME_FLAG != 0;
    if !flagged && !raw.is_ascii() {
        bail!(
            "the zip entry {shown:?} has a name that is not ASCII and is not flagged as UTF-8, which `zipfile` reads as cp437"
        );
    }
    String::from_utf8(raw.to_vec())
        .map_err(|_| anyhow!("the zip entry {shown:?} has a name that is not valid UTF-8"))
}

fn read_zip_members(archive: &Path) -> anyhow::Result<ZipMembers> {
    let mut package = ZipArchive::new(File::open(archive)?)?;
    let repeats_a_name = package.has_duplicate_names();
    let mut members = Vec::new();
    for index in 0..package.len() {
        let entry = package.by_index_raw(index)?;
        let name = zip_member_name(&entry)?;
        // The Unix file type sits in the high half of the external attributes.
        let is_symlink = (entry.external_attributes() >> 16) & 0o170_000 == 0o120_000;
        let kind = if is_symlink {
            Kind::Special
        } else if name.ends_with('/') {
            Kind::Directory
        } else {
            Kind::File
        };
        members.push(Member {
            name,
            kind,
            size: entry.size(),
            mode: 0,
        });
    }
    Ok(ZipMembers {
        members,
        repeats_a_name,
    })
}

/// The path checks every member goes through, in order, then the single
/// top-level directory, collecting the regular files below it by bundle path.
fn bundle_files(
    members: &[Member],
    archive_name: &str,
    special_label: &str,
) -> Result<BTreeMap<String, FileFacts>> {
    let mut all_paths = BTreeSet::new();
    let mut files: BTreeMap<String, FileFacts> = BTreeMap::new();
    for member in members {
        let normalized = normalized_archive_name(&member.name)?;
        if !all_paths.insert(normalized.clone()) {
            bail!("{archive_name} contains duplicate path: {normalized}");
        }
        if member.kind == Kind::Special {
            bail!("{archive_name} contains unsupported {special_label} entry: {normalized}");
        }
        if member.kind == Kind::File {
            files.insert(
                normalized,
                FileFacts {
                    size: member.size,
                    mode: member.mode,
                },
            );
        }
    }
    let top_level = validate_top_level(&all_paths, archive_name)?;
    let mut bundle = BTreeMap::new();
    for (path, facts) in files {
        if let Some(relative) = relative_bundle_path(&path, &top_level)? {
            bundle.insert(relative.to_owned(), facts);
        }
    }
    Ok(bundle)
}

/// Check the required files are present and non-empty, and, where `executables`
/// is given, that each one present has an execute bit.
fn check_required(
    bundle: &BTreeMap<String, FileFacts>,
    archive_name: &str,
    required: &[&str],
    executables: &[&str],
) -> Result<()> {
    for required_file in required {
        let Some(facts) = bundle.get(*required_file) else {
            bail!("{archive_name} is missing {required_file}");
        };
        if facts.size == 0 {
            bail!("{archive_name} contains empty required file {required_file}");
        }
    }
    for executable in executables {
        let Some(facts) = bundle.get(*executable) else {
            continue;
        };
        if facts.mode & 0o111 == 0 {
            bail!("{archive_name} required executable is not executable: {executable}");
        }
    }
    Ok(())
}

fn validate_tar(archive: &Path) -> Result<Vec<String>> {
    let name = archive_file_name(archive);
    let (required, executables) = required_for_archive(&name)?;
    let members = read_tar_members(archive)
        .map_err(|error| anyhow!("failed to read tar archive {name}: {error}"))?;
    let bundle = bundle_files(&members, &name, "special")?;
    check_required(&bundle, &name, required, executables)?;
    Ok(vec![format!("bundle contents ok: {name}")])
}

fn validate_zip(archive: &Path) -> Result<Vec<String>> {
    let name = archive_file_name(archive);
    let (required, _) = required_for_archive(&name)?;
    let read = read_zip_members(archive)
        .map_err(|error| anyhow!("failed to read zip archive {name}: {error}"))?;
    if read.repeats_a_name {
        bail!(
            "{name} contains duplicate path: its central directory lists one name more than once"
        );
    }
    let bundle = bundle_files(&read.members, &name, "symlink")?;
    check_required(&bundle, &name, required, &[])?;
    Ok(vec![format!("bundle contents ok: {name}")])
}

/// Check what is inside `archive`, by its extension.
pub(crate) fn validate_archive_contents(archive: &Path) -> Result<Vec<String>> {
    let name = archive_file_name(archive);
    if name.to_lowercase().ends_with(".tar.gz") {
        validate_tar(archive)
    } else if is_zip_name(&name) {
        validate_zip(archive)
    } else {
        bail!(
            "unsupported archive extension: {}",
            archive_file_name(archive)
        )
    }
}

/// Archives for the tests of this module and of [`crate::verify_dist`], built with
/// the same crates that read them, with the odd entries a real one never holds.
#[cfg(test)]
pub(crate) mod fixtures {
    use std::fs::File;
    use std::io::Write;
    use std::path::Path;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use tar::{Builder, EntryType, Header};
    use zip::ZipWriter;
    use zip::write::SimpleFileOptions;

    use super::{LINUX_EXECUTABLES, LINUX_REQUIRED, WINDOWS_REQUIRED};

    pub(crate) type TarBuilder = Builder<GzEncoder<File>>;

    pub(crate) fn new_tar(path: &Path) -> TarBuilder {
        Builder::new(GzEncoder::new(
            File::create(path).expect("create tar"),
            Compression::default(),
        ))
    }

    pub(crate) fn finish_tar(builder: TarBuilder) {
        builder
            .into_inner()
            .expect("finish tar")
            .finish()
            .expect("finish gzip");
    }

    /// A regular file holding a line naming it, executable or not.
    pub(crate) fn add_tar_file(
        builder: &mut TarBuilder,
        root: &str,
        relative: &str,
        executable: bool,
    ) {
        let data = format!("test content for {relative}\n");
        add_tar_data(
            builder,
            &format!("{root}/{relative}"),
            data.as_bytes(),
            executable,
        );
    }

    pub(crate) fn add_tar_data(
        builder: &mut TarBuilder,
        path: &str,
        data: &[u8],
        executable: bool,
    ) {
        let mut header = Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(if executable { 0o755 } else { 0o644 });
        header.set_entry_type(EntryType::Regular);
        builder
            .append_data(&mut header, path, data)
            .expect("append file");
    }

    pub(crate) fn add_tar_directory(builder: &mut TarBuilder, path: &str) {
        let mut header = Header::new_gnu();
        header.set_size(0);
        header.set_mode(0o755);
        header.set_entry_type(EntryType::Directory);
        builder
            .append_data(&mut header, path, std::io::empty())
            .expect("append directory");
    }

    /// An entry whose name the `tar` crate would refuse to write (`..`, absolute),
    /// put in the header bytes directly the way a hostile archive would hold it.
    pub(crate) fn add_tar_raw_name(builder: &mut TarBuilder, raw_name: &str) {
        let mut header = Header::new_gnu();
        header.set_size(1);
        header.set_mode(0o644);
        header.set_entry_type(EntryType::Regular);
        let bytes = raw_name.as_bytes();
        let slot = &mut header.as_old_mut().name;
        slot[..bytes.len()].copy_from_slice(bytes);
        header.set_cksum();
        builder.append(&header, &b"x"[..]).expect("append raw name");
    }

    /// One pax record, `<length> <key>=<value>\n`, where the length counts its own
    /// digits.
    fn pax_record(key: &str, value: &str) -> String {
        let body = format!(" {key}={value}\n");
        let mut total = body.len() + 1;
        while body.len() + total.to_string().len() != total {
            total = body.len() + total.to_string().len();
        }
        format!("{total}{body}")
    }

    /// One pax record whose value is bytes, which a hostile archive may fill with
    /// what is not text.
    pub(crate) fn pax_record_bytes(key: &str, value: &[u8]) -> Vec<u8> {
        let mut body = format!(" {key}=").into_bytes();
        body.extend_from_slice(value);
        body.push(b'\n');
        let mut total = body.len() + 1;
        while body.len() + total.to_string().len() != total {
            total = body.len() + total.to_string().len();
        }
        let mut record = total.to_string().into_bytes();
        record.extend_from_slice(&body);
        record
    }

    pub(crate) fn pax_data(records: &[(&str, &str)]) -> String {
        records
            .iter()
            .map(|(key, value)| pax_record(key, value))
            .collect()
    }

    /// A pax global header (type `g`) holding `records`, as the bytes a hostile
    /// archive would carry: metadata that `tarfile` does not list as a member.
    pub(crate) fn add_tar_pax_global_header(builder: &mut TarBuilder, records: &[(&str, &str)]) {
        add_tar_global_header_data(builder, pax_data(records).as_bytes());
    }

    /// A pax global header whose data is exactly `data`, whatever it holds.
    pub(crate) fn add_tar_global_header_data(builder: &mut TarBuilder, data: &[u8]) {
        let mut header = Header::new_ustar();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_entry_type(EntryType::XGlobalHeader);
        builder
            .append_data(&mut header, "pax_global_header", data)
            .expect("append global header");
    }

    /// A pax local header (type `x`) holding `records`, written as the bytes a
    /// hostile archive would carry: it applies to the entry added next.
    pub(crate) fn add_tar_pax_local_header(builder: &mut TarBuilder, records: &[(&str, &str)]) {
        let data = pax_data(records);
        let mut header = Header::new_ustar();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_entry_type(EntryType::XHeader);
        builder
            .append_data(&mut header, "pax_local_header", data.as_bytes())
            .expect("append local header");
    }

    pub(crate) const USTAR_MAGIC: &[u8; 8] = b"ustar\x0000";
    pub(crate) const GNU_MAGIC: &[u8; 8] = b"ustar  \0";
    pub(crate) const NO_MAGIC: &[u8; 8] = &[0; 8];

    /// The fields of a tar header that `add_tar_raw_record` writes, every one of them
    /// chosen by the caller: the `tar` crate's `Header` cannot hold a NUL type byte or
    /// a prefix under GNU magic.
    pub(crate) struct RawRecord<'a> {
        pub(crate) name: &'a [u8],
        pub(crate) prefix: &'a [u8],
        pub(crate) typeflag: u8,
        pub(crate) mode: u32,
        pub(crate) magic: &'a [u8; 8],
        /// The size the header states, which need not be the length of `data`.
        pub(crate) size: u64,
    }

    impl<'a> RawRecord<'a> {
        /// A regular file named `name`, in ustar form, with no prefix.
        pub(crate) fn file(name: &'a str, size: u64) -> Self {
            Self::file_named(name.as_bytes(), size)
        }

        /// The same for a name that is not a `str`, which a hostile archive may hold.
        pub(crate) fn file_named(name: &'a [u8], size: u64) -> Self {
            Self {
                name,
                prefix: b"",
                typeflag: b'0',
                mode: 0o644,
                magic: USTAR_MAGIC,
                size,
            }
        }
    }

    /// One record written byte by byte: the 512-byte header, with its checksum, and
    /// `data` padded to a whole block.
    pub(crate) fn add_tar_raw_record(
        builder: &mut TarBuilder,
        record: &RawRecord<'_>,
        data: &[u8],
    ) {
        builder
            .get_mut()
            .write_all(&raw_record_bytes(record, data))
            .expect("write record");
    }

    /// The bytes of [`add_tar_raw_record`], for a record that is itself the data of
    /// another one.
    pub(crate) fn raw_record_bytes(record: &RawRecord<'_>, data: &[u8]) -> Vec<u8> {
        let mut block = [0_u8; 512];
        let mut put = |at: usize, bytes: &[u8]| block[at..at + bytes.len()].copy_from_slice(bytes);
        put(0, record.name);
        put(100, format!("{:07o}\0", record.mode).as_bytes());
        put(108, b"0000000\0");
        put(116, b"0000000\0");
        put(124, format!("{:011o}\0", record.size).as_bytes());
        put(136, b"00000000000\0");
        put(148, b"        ");
        put(156, &[record.typeflag]);
        put(257, record.magic);
        put(345, record.prefix);
        let sum: u32 = block.iter().map(|byte| u32::from(*byte)).sum();
        block[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        let mut bytes = block.to_vec();
        bytes.extend_from_slice(data);
        bytes.resize(512 + data.len().div_ceil(512) * 512, 0);
        bytes
    }

    /// A record of `entry_type` holding `data`, written as the header bytes a hostile
    /// archive would carry: `header_name` is the header's own name, and an
    /// `old_format` header has no GNU or ustar magic, which makes the `tar` crate hand
    /// an extension type over as an entry instead of applying it.
    pub(crate) fn add_tar_extension_record(
        builder: &mut TarBuilder,
        entry_type: EntryType,
        old_format: bool,
        header_name: &str,
        data: &[u8],
    ) {
        let mut header = if old_format {
            Header::new_old()
        } else {
            Header::new_ustar()
        };
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_entry_type(entry_type);
        let bytes = header_name.as_bytes();
        header.as_old_mut().name[..bytes.len()].copy_from_slice(bytes);
        header.set_cksum();
        builder
            .append(&header, data)
            .expect("append extension record");
    }

    /// An extension record whose padding, the bytes between its data and the next
    /// block boundary, is `padding` instead of zeros: what a hostile archive may put
    /// there, and `tarfile` reads as part of the record.
    pub(crate) fn add_tar_extension_record_padded(
        builder: &mut TarBuilder,
        entry_type: EntryType,
        data: &[u8],
        padding: &[u8],
    ) {
        let record = RawRecord {
            typeflag: entry_type.as_byte(),
            ..RawRecord::file("ext", data.len() as u64)
        };
        let mut bytes = raw_record_bytes(&record, data);
        let at = 512 + data.len();
        bytes[at..at + padding.len()].copy_from_slice(padding);
        builder.get_mut().write_all(&bytes).expect("write record");
    }

    /// A GNU long name entry (type `L`): the entry added next is named `name`.
    pub(crate) fn add_tar_gnu_long_name(builder: &mut TarBuilder, name: &str) {
        add_tar_gnu_long_entry(builder, EntryType::GNULongName, name.as_bytes());
    }

    /// The same for a name that is bytes.
    pub(crate) fn add_tar_gnu_long_name_bytes(builder: &mut TarBuilder, name: &[u8]) {
        add_tar_gnu_long_entry(builder, EntryType::GNULongName, name);
    }

    /// A GNU long link entry (type `K`): the entry added next links to `target`.
    pub(crate) fn add_tar_gnu_long_link(builder: &mut TarBuilder, target: &str) {
        add_tar_gnu_long_entry(builder, EntryType::GNULongLink, target.as_bytes());
    }

    fn add_tar_gnu_long_entry(builder: &mut TarBuilder, kind: EntryType, text: &[u8]) {
        let mut data = text.to_vec();
        data.push(0);
        let mut header = Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_entry_type(kind);
        builder
            .append_data(&mut header, "long_entry", &data[..])
            .expect("append long entry");
    }

    /// A 512-byte block of text where the next member's header would be, written
    /// straight into the stream: not a header, and not the zero blocks that end an
    /// archive.
    pub(crate) fn add_tar_garbage_block(builder: &mut TarBuilder) {
        builder
            .get_mut()
            .write_all(&[b'A'; 512])
            .expect("write garbage block");
    }

    pub(crate) fn add_tar_special(builder: &mut TarBuilder, path: &str, kind: EntryType) {
        let mut header = Header::new_gnu();
        header.set_size(0);
        header.set_mode(0o777);
        header.set_entry_type(kind);
        if matches!(kind, EntryType::Symlink | EntryType::Link) {
            header.set_link_name("target").expect("link name");
        }
        builder
            .append_data(&mut header, path, std::io::empty())
            .expect("append special");
    }

    /// A Linux bundle: the directory entry and every required file.
    pub(crate) fn create_test_tar(path: &Path, root: &str) {
        let mut builder = new_tar(path);
        add_tar_directory(&mut builder, root);
        for required in LINUX_REQUIRED {
            add_tar_file(
                &mut builder,
                root,
                required,
                LINUX_EXECUTABLES.contains(required),
            );
        }
        finish_tar(builder);
    }

    pub(crate) fn new_zip(path: &Path) -> ZipWriter<File> {
        ZipWriter::new(File::create(path).expect("create zip"))
    }

    pub(crate) fn add_zip_file(writer: &mut ZipWriter<File>, name: &str, data: &[u8]) {
        writer
            .start_file(name, SimpleFileOptions::default())
            .expect("start file");
        writer.write_all(data).expect("write file");
    }

    /// A Windows bundle: the directory entry and every required file.
    pub(crate) fn create_test_zip(path: &Path, root: &str) {
        let mut writer = new_zip(path);
        writer
            .add_directory(format!("{root}/"), SimpleFileOptions::default())
            .expect("add directory");
        for required in WINDOWS_REQUIRED {
            add_zip_file(
                &mut writer,
                &format!("{root}/{required}"),
                format!("test content for {required}\n").as_bytes(),
            );
        }
        writer.finish().expect("finish zip");
    }

    /// A record of a zip written byte by byte: the name as the bytes the file holds,
    /// the general purpose flags, and an extra field for the central directory.
    pub(crate) struct RawZipRecord<'a> {
        pub(crate) name: &'a [u8],
        pub(crate) data: &'a [u8],
        pub(crate) flags: u16,
        pub(crate) extra: &'a [u8],
    }

    impl<'a> RawZipRecord<'a> {
        /// A record with no flags and no extra field.
        pub(crate) const fn new(name: &'a [u8], data: &'a [u8]) -> Self {
            Self {
                name,
                data,
                flags: 0,
                extra: b"",
            }
        }
    }

    /// A zip file written byte by byte, for what `ZipWriter` will not write: two
    /// records with one name. Entries are stored, not compressed, and the CRC is
    /// left at zero because only entry metadata is ever read.
    pub(crate) fn raw_zip(records: &[(&str, &[u8])]) -> Vec<u8> {
        let records: Vec<RawZipRecord<'_>> = records
            .iter()
            .map(|(name, data)| RawZipRecord::new(name.as_bytes(), data))
            .collect();
        raw_zip_records(&records)
    }

    /// The same for records that choose their own flags and extra fields.
    pub(crate) fn raw_zip_records(records: &[RawZipRecord<'_>]) -> Vec<u8> {
        fn short(value: usize) -> [u8; 2] {
            u16::try_from(value).expect("fits in 16 bits").to_le_bytes()
        }
        fn long(value: usize) -> [u8; 4] {
            u32::try_from(value).expect("fits in 32 bits").to_le_bytes()
        }
        const DOS_DATE_1980_01_01: [u8; 2] = [0x21, 0x00];

        let mut out = Vec::new();
        let mut offsets = Vec::new();
        for record in records {
            offsets.push(out.len());
            out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
            out.extend_from_slice(&short(20)); // version needed
            out.extend_from_slice(&record.flags.to_le_bytes());
            out.extend_from_slice(&short(0)); // stored
            out.extend_from_slice(&short(0)); // time
            out.extend_from_slice(&DOS_DATE_1980_01_01);
            out.extend_from_slice(&long(0)); // crc
            out.extend_from_slice(&long(record.data.len())); // compressed size
            out.extend_from_slice(&long(record.data.len())); // uncompressed size
            out.extend_from_slice(&short(record.name.len()));
            out.extend_from_slice(&short(0)); // extra field length
            out.extend_from_slice(record.name);
            out.extend_from_slice(record.data);
        }
        let central_start = out.len();
        for (record, offset) in records.iter().zip(&offsets) {
            out.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
            out.extend_from_slice(&short(20)); // version made by (DOS)
            out.extend_from_slice(&short(20)); // version needed
            out.extend_from_slice(&record.flags.to_le_bytes());
            out.extend_from_slice(&short(0)); // stored
            out.extend_from_slice(&short(0)); // time
            out.extend_from_slice(&DOS_DATE_1980_01_01);
            out.extend_from_slice(&long(0)); // crc
            out.extend_from_slice(&long(record.data.len()));
            out.extend_from_slice(&long(record.data.len()));
            out.extend_from_slice(&short(record.name.len()));
            out.extend_from_slice(&short(record.extra.len()));
            out.extend_from_slice(&short(0)); // comment length
            out.extend_from_slice(&short(0)); // disk number
            out.extend_from_slice(&short(0)); // internal attributes
            out.extend_from_slice(&long(0)); // external attributes
            out.extend_from_slice(&long(*offset));
            out.extend_from_slice(record.name);
            out.extend_from_slice(record.extra);
        }
        let central_len = out.len() - central_start;
        out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
        out.extend_from_slice(&short(0)); // this disk
        out.extend_from_slice(&short(0)); // disk with the central directory
        out.extend_from_slice(&short(records.len()));
        out.extend_from_slice(&short(records.len()));
        out.extend_from_slice(&long(central_len));
        out.extend_from_slice(&long(central_start));
        out.extend_from_slice(&short(0)); // comment length
        out
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Read, Write};

    use flate2::Compression;
    use flate2::read::GzDecoder;
    use flate2::write::GzEncoder;
    use tar::EntryType;
    use zip::write::SimpleFileOptions;

    use super::fixtures::{
        GNU_MAGIC, NO_MAGIC, RawRecord, RawZipRecord, USTAR_MAGIC, add_tar_data, add_tar_directory,
        add_tar_extension_record, add_tar_extension_record_padded, add_tar_file,
        add_tar_garbage_block, add_tar_global_header_data, add_tar_gnu_long_link,
        add_tar_gnu_long_name, add_tar_gnu_long_name_bytes, add_tar_pax_global_header,
        add_tar_pax_local_header, add_tar_raw_name, add_tar_raw_record, add_tar_special,
        add_zip_file, create_test_tar, create_test_zip, finish_tar, new_tar, new_zip, pax_data,
        pax_record_bytes, raw_record_bytes, raw_zip, raw_zip_records,
    };
    use super::*;

    /// The names exactly as the archive's headers hold them, before any
    /// normalisation.
    fn tar_member_names(archive: &Path) -> Vec<String> {
        read_tar_members(archive)
            .expect("the archive is readable")
            .into_iter()
            .map(|member| member.name)
            .collect()
    }

    fn tar_in(dir: &Path, build: impl FnOnce(&mut fixtures::TarBuilder)) -> std::path::PathBuf {
        let path = dir.join("rocm-cli-test-linux-amd64.tar.gz");
        let mut builder = new_tar(&path);
        build(&mut builder);
        finish_tar(builder);
        path
    }

    fn message(archive: &Path) -> String {
        format!(
            "{:#}",
            validate_archive_contents(archive).expect_err("the archive is rejected")
        )
    }

    #[test]
    fn normpath_follows_the_posix_rules() {
        for (input, expected) in [
            ("", "."),
            (".", "."),
            ("a", "a"),
            ("a//b/./c/../d", "a/b/d"),
            ("a/b/", "a/b"),
            ("/a/..", "/"),
            ("/..", "/"),
            ("//a", "//a"),
            ("///a", "/a"),
            ("../a", "../a"),
            ("a/../..", ".."),
            ("a/..", "."),
            ("./a", "a"),
        ] {
            assert_eq!(posix_normpath(input), expected, "normpath({input:?})");
        }
    }

    #[test]
    fn names_that_are_empty_absolute_unsafe_or_drive_qualified_are_rejected() {
        assert_eq!(normalized_archive_name("a/./b//c").unwrap(), "a/b/c");
        assert_eq!(normalized_archive_name("a\\b").unwrap(), "a/b");
        assert_eq!(normalized_archive_name("dir/").unwrap(), "dir");
        // A `..` that the normalisation cancels is not an escape.
        assert_eq!(normalized_archive_name("a/../b").unwrap(), "b");
        for (name, needle) in [
            ("", "empty path entry"),
            (".", "empty path entry"),
            ("a/..", "empty path entry"),
            ("/abs", "absolute path entry"),
            ("//abs", "absolute path entry"),
            ("\\abs", "absolute path entry"),
            ("../escape", "unsafe path entry"),
            ("a/../../escape", "unsafe path entry"),
            ("C:/x", "drive-qualified path entry"),
            ("c:\\x", "drive-qualified path entry"),
        ] {
            let error = normalized_archive_name(name).expect_err(name);
            assert!(
                format!("{error:#}").contains(needle),
                "{name:?}: {error:#} lacks {needle:?}"
            );
        }
    }

    #[test]
    fn a_complete_linux_bundle_and_a_complete_windows_bundle_pass() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = dir.path().join("rocm-cli-test-linux-amd64.tar.gz");
        let windows = dir.path().join("rocm-cli-test-windows-amd64.zip");
        create_test_tar(&linux, "rocm-cli-test-linux-amd64");
        create_test_zip(&windows, "rocm-cli-test-windows-amd64");
        assert_eq!(
            validate_archive_contents(&linux).unwrap(),
            ["bundle contents ok: rocm-cli-test-linux-amd64.tar.gz"]
        );
        assert_eq!(
            validate_archive_contents(&windows).unwrap(),
            ["bundle contents ok: rocm-cli-test-windows-amd64.zip"]
        );
    }

    #[test]
    fn two_top_level_directories_are_rejected_in_both_formats() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = tar_in(dir.path(), |builder| {
            add_tar_file(builder, "bad-a", "bin/rocm", true);
            add_tar_file(builder, "bad-b", "bin/rocmd", true);
        });
        let text = message(&linux);
        assert!(
            text.contains("must contain exactly one top-level directory; found bad-a, bad-b"),
            "{text}"
        );

        let windows = dir.path().join("rocm-cli-test-windows-amd64.zip");
        let mut writer = new_zip(&windows);
        add_zip_file(&mut writer, "bad-a/bin/rocm.exe", b"x");
        add_zip_file(&mut writer, "bad-b/bin/rocmd.exe", b"x");
        writer.finish().expect("finish");
        assert!(message(&windows).contains("exactly one top-level directory"));
    }

    #[test]
    fn an_archive_with_no_entries_has_no_top_level_directory() {
        let dir = tempfile::tempdir().expect("scratch");
        let linux = tar_in(dir.path(), |_| {});
        assert!(message(&linux).contains("exactly one top-level directory"));
    }

    #[test]
    fn a_missing_or_empty_required_file_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let missing = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in LINUX_REQUIRED.iter().filter(|name| **name != "LICENSE.TXT") {
                add_tar_file(builder, "root", required, true);
            }
        });
        assert!(message(&missing).contains("is missing LICENSE.TXT"));

        let empty = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in LINUX_REQUIRED {
                if *required == "README.md" {
                    add_tar_data(builder, "root/README.md", b"", false);
                } else {
                    add_tar_file(builder, "root", required, true);
                }
            }
        });
        assert!(message(&empty).contains("contains empty required file README.md"));

        let windows = dir.path().join("rocm-cli-test-windows-amd64.zip");
        let mut writer = new_zip(&windows);
        for required in WINDOWS_REQUIRED
            .iter()
            .filter(|name| **name != "install.ps1")
        {
            add_zip_file(&mut writer, &format!("root/{required}"), b"x");
        }
        add_zip_file(&mut writer, "root/install.ps1", b"");
        writer.finish().expect("finish");
        assert!(message(&windows).contains("contains empty required file install.ps1"));
    }

    #[test]
    fn a_linux_executable_without_an_execute_bit_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        for victim in LINUX_EXECUTABLES {
            let archive = tar_in(dir.path(), |builder| {
                add_tar_directory(builder, "root");
                for required in LINUX_REQUIRED {
                    add_tar_file(builder, "root", required, required != victim);
                }
            });
            let text = message(&archive);
            assert!(
                text.contains(&format!("required executable is not executable: {victim}")),
                "{victim}: {text}"
            );
        }
    }

    #[test]
    fn duplicate_special_and_unsafe_members_are_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let duplicate = tar_in(dir.path(), |builder| {
            add_tar_file(builder, "root", "README.md", false);
            add_tar_file(builder, "root", "README.md", false);
        });
        assert!(message(&duplicate).contains("contains duplicate path: root/README.md"));

        // The same path spelled two ways is still a duplicate once normalised. The
        // second spelling goes in as raw header bytes: the `tar` writer collapses
        // `//` and `.` itself, so `add_tar_data` would write the first spelling twice.
        let respelled = tar_in(dir.path(), |builder| {
            add_tar_file(builder, "root", "README.md", false);
            add_tar_raw_name(builder, "root//./README.md");
        });
        assert_eq!(
            tar_member_names(&respelled),
            ["root/README.md", "root//./README.md"],
            "the archive must hold the respelled name for this case to mean anything"
        );
        let text = message(&respelled);
        assert!(
            text.contains("contains duplicate path: root/README.md"),
            "{text}"
        );

        for (kind, label) in [
            (EntryType::Symlink, "link"),
            (EntryType::Link, "hard link"),
            (EntryType::Char, "char device"),
            (EntryType::Block, "block device"),
            (EntryType::Fifo, "fifo"),
        ] {
            let special = tar_in(dir.path(), |builder| {
                add_tar_special(builder, "root/bin/odd", kind);
            });
            assert!(
                message(&special).contains("contains unsupported special entry: root/bin/odd"),
                "{label}"
            );
        }

        for (raw, needle) in [
            ("../escape", "unsafe path entry"),
            ("/etc/passwd", "absolute path entry"),
            ("root/../../escape", "unsafe path entry"),
        ] {
            let hostile = tar_in(dir.path(), |builder| add_tar_raw_name(builder, raw));
            let text = message(&hostile);
            assert!(text.contains(needle), "{raw}: {text}");
        }
    }

    #[test]
    fn a_zip_symlink_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let linked = dir.path().join("rocm-cli-test-windows-amd64.zip");
        let mut writer = new_zip(&linked);
        writer
            .add_symlink(
                "root/bin/rocm.exe",
                "elsewhere",
                SimpleFileOptions::default(),
            )
            .expect("symlink");
        writer.finish().expect("finish");
        assert!(message(&linked).contains("contains unsupported symlink entry: root/bin/rocm.exe"));
    }

    /// A complete Windows bundle's records, plus `extra` after them.
    fn windows_records<'a>(names: &'a [String], extra: &[&'a str]) -> Vec<(&'a str, &'a [u8])> {
        let mut records: Vec<(&str, &[u8])> = names
            .iter()
            .map(|name| (name.as_str(), &b"x"[..]))
            .collect();
        records.extend(extra.iter().map(|name| (*name, &b"x"[..])));
        records
    }

    fn windows_names() -> Vec<String> {
        WINDOWS_REQUIRED
            .iter()
            .map(|required| format!("root/{required}"))
            .collect()
    }

    #[test]
    fn a_zip_with_two_records_of_one_name_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-windows-amd64.zip");
        let names = windows_names();

        // The control: the same records without the repeat are a valid bundle, so
        // what fails below is the repeated name and nothing else.
        fs::write(&path, raw_zip(&windows_records(&names, &[]))).expect("write");
        validate_archive_contents(&path).expect("the control bundle passes");

        // `ZipWriter` refuses to write this, so the bytes are written by hand:
        // two central-directory records whose names are byte-identical.
        fs::write(
            &path,
            raw_zip(&windows_records(&names, &["root/README.md"])),
        )
        .expect("write");
        let text = message(&path);
        assert!(
            text.contains("rocm-cli-test-windows-amd64.zip contains duplicate path: "),
            "{text}"
        );
    }

    #[test]
    fn a_zip_repeating_a_name_spelled_another_way_is_rejected() {
        // The names differ byte for byte and are one path once normalised.
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-windows-amd64.zip");
        let names = windows_names();
        fs::write(
            &path,
            raw_zip(&windows_records(&names, &["root//./README.md"])),
        )
        .expect("write");
        let text = message(&path);
        assert!(
            text.contains("contains duplicate path: root/README.md"),
            "{text}"
        );
    }

    #[test]
    fn a_pax_global_header_is_metadata_not_a_member() {
        let dir = tempfile::tempdir().expect("scratch");
        let path = tar_in(dir.path(), |builder| {
            add_tar_pax_global_header(builder, &[("comment", "global")]);
            add_tar_directory(builder, "root");
            for required in LINUX_REQUIRED {
                add_tar_file(
                    builder,
                    "root",
                    required,
                    LINUX_EXECUTABLES.contains(required),
                );
            }
        });
        // The header is really in the archive, as an entry the reader yields.
        let mut package = tar::Archive::new(GzDecoder::new(File::open(&path).expect("open")));
        let first = package
            .entries()
            .expect("entries")
            .next()
            .expect("an entry")
            .expect("readable");
        assert_eq!(first.header().entry_type(), EntryType::XGlobalHeader);
        // Counted as a member it would be a second top-level directory.
        validate_archive_contents(&path).expect("the bundle is valid with the header in front");
    }

    /// A complete bundle plus one more entry, `root/extra`, with whatever
    /// `add_header` writes put in front of the bundle or between the bundle and the
    /// extra entry.
    fn bundle_with_extra_entry(
        dir: &Path,
        add_header: impl Fn(&mut fixtures::TarBuilder),
        after_bundle: bool,
    ) -> std::path::PathBuf {
        tar_in(dir, |builder| {
            if !after_bundle {
                add_header(builder);
            }
            add_tar_directory(builder, "root");
            for required in LINUX_REQUIRED {
                add_tar_file(
                    builder,
                    "root",
                    required,
                    LINUX_EXECUTABLES.contains(required),
                );
            }
            if after_bundle {
                add_header(builder);
            }
            add_tar_file(builder, "root", "extra", false);
        })
    }

    #[test]
    fn a_pax_global_header_that_sets_path_or_size_is_rejected() {
        // The script judged every entry after such a header under its `path` or
        // `size`: an absolute or `..` path, a second top-level directory, a repeated
        // name and an empty required file were each rejected that way.
        let dir = tempfile::tempdir().expect("scratch");
        let with_comment = |builder: &mut fixtures::TarBuilder| {
            add_tar_pax_global_header(builder, &[("comment", "global")]);
        };
        for after_bundle in [false, true] {
            let control = bundle_with_extra_entry(dir.path(), with_comment, after_bundle);
            validate_archive_contents(&control)
                .expect("a global header that sets nothing judged is metadata");
        }

        let cases: [(&[(&str, &str)], &str); 9] = [
            (&[("path", "/etc/evil")], "path"),
            (&[("path", "../escape/x")], "path"),
            (&[("path", "other-root/x")], "path"),
            (&[("path", "root/README.md")], "path"),
            (&[("size", "0")], "size"),
            // Not the first record of the header.
            (&[("comment", "global"), ("path", "/etc/evil")], "path"),
            // `tarfile` read these as the entry's name and size.
            (&[("GNU.sparse.name", "/etc/evil")], "GNU.sparse.name"),
            (&[("GNU.sparse.size", "0")], "GNU.sparse.size"),
            (&[("GNU.sparse.realsize", "0")], "GNU.sparse.realsize"),
        ];
        for (records, key) in cases {
            for after_bundle in [false, true] {
                let path = bundle_with_extra_entry(
                    dir.path(),
                    |builder| add_tar_pax_global_header(builder, records),
                    after_bundle,
                );
                let text = message(&path);
                assert!(
                    text.contains(&format!(
                        "failed to read tar archive rocm-cli-test-linux-amd64.tar.gz: a pax \
                         global header sets `{key}`"
                    )),
                    "{records:?}, after the bundle: {after_bundle}: {text}"
                );
            }
        }
    }

    #[test]
    fn a_pax_global_header_with_no_entry_after_it_is_rejected() {
        // `tarfile` failed with "end of file header" on an archive that ends in one,
        // and accepted the same bundle without it. A header in front of the bundle,
        // with entries after it, is the case `a_pax_global_header_is_metadata_not_a_member`
        // accepts.
        let dir = tempfile::tempdir().expect("scratch");
        let build = |trailing_header: bool| {
            tar_in(dir.path(), |builder| {
                add_tar_directory(builder, "root");
                for required in LINUX_REQUIRED {
                    add_tar_file(
                        builder,
                        "root",
                        required,
                        LINUX_EXECUTABLES.contains(required),
                    );
                }
                if trailing_header {
                    add_tar_pax_global_header(builder, &[("comment", "global")]);
                }
            })
        };
        validate_archive_contents(&build(false)).expect("the bundle alone is valid");
        let text = message(&build(true));
        assert!(
            text.contains(
                "failed to read tar archive rocm-cli-test-linux-amd64.tar.gz: a pax global \
                 header is the last record, with no entry after it"
            ),
            "{text}"
        );
    }

    #[test]
    fn a_pax_global_header_is_read_up_to_a_bound() {
        let dir = tempfile::tempdir().expect("scratch");
        // Records of exactly the bound: `<len> comment=<value>\n` with a five-digit
        // length, so the value is the bound less the fifteen other bytes.
        let value = "x".repeat(MAX_EXTENSION_BYTES as usize - 15);
        let at_the_bound = bundle_with_extra_entry(
            dir.path(),
            |builder| add_tar_pax_global_header(builder, &[("comment", &value)]),
            false,
        );
        validate_archive_contents(&at_the_bound).expect("a header at the bound is read");

        // One byte more is refused without being read: the data is not even records.
        let over = vec![b'x'; MAX_EXTENSION_BYTES as usize + 1];
        let path = bundle_with_extra_entry(
            dir.path(),
            |builder| add_tar_global_header_data(builder, &over),
            false,
        );
        let text = message(&path);
        assert!(
            text.contains("a pax global header holds 65537 bytes, more than the 65536 read"),
            "{text}"
        );
    }

    /// Rewrite the `.tar.gz` at `archive` as the same tar stream in two gzip
    /// members, the second starting at the header of entry `index`. Python's gzip
    /// reader, which the script used, reads through both.
    fn split_into_two_gzip_members(archive: &Path, index: usize) {
        let mut stream = Vec::new();
        GzDecoder::new(File::open(archive).expect("open"))
            .read_to_end(&mut stream)
            .expect("decompress");
        let boundary = {
            let mut package = tar::Archive::new(&stream[..]);
            let entry = package
                .entries()
                .expect("entries")
                .nth(index)
                .expect("the entry exists")
                .expect("readable");
            usize::try_from(entry.raw_header_position()).expect("a position that fits")
        };
        let mut rewritten = File::create(archive).expect("rewrite");
        for part in [&stream[..boundary], &stream[boundary..]] {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(part).expect("compress");
            rewritten
                .write_all(&encoder.finish().expect("finish member"))
                .expect("write member");
        }
        // One member alone is short of the stream, so a reader that stops after the
        // first one sees a different archive.
        let mut first_only = Vec::new();
        GzDecoder::new(File::open(archive).expect("open"))
            .read_to_end(&mut first_only)
            .expect("first member");
        assert_eq!(first_only.len(), boundary, "the split is at the entry");
    }

    #[test]
    fn a_tar_stream_split_across_gzip_members_is_read_whole() {
        let dir = tempfile::tempdir().expect("scratch");
        // The required files fall on both sides of the split. Reading only the first
        // member left README.md, LICENSE.TXT and install.sh out of the archive.
        let split_bundle = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in LINUX_REQUIRED {
                add_tar_file(
                    builder,
                    "root",
                    required,
                    LINUX_EXECUTABLES.contains(required),
                );
            }
        });
        split_into_two_gzip_members(&split_bundle, 3);
        validate_archive_contents(&split_bundle).expect("both members are read");

        // A complete bundle in the first member and an unsafe entry in the second.
        // Reading only the first member passed it.
        let hidden_entry = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in LINUX_REQUIRED {
                add_tar_file(
                    builder,
                    "root",
                    required,
                    LINUX_EXECUTABLES.contains(required),
                );
            }
            add_tar_raw_name(builder, "/etc/evil");
        });
        split_into_two_gzip_members(&hidden_entry, 1 + LINUX_REQUIRED.len());
        let text = message(&hidden_entry);
        assert!(
            text.contains("archive contains an absolute path entry: \"/etc/evil\""),
            "{text}"
        );
    }

    /// What a case writes into the archive in front of the extra entry.
    type AddHeader<'a> = &'a dyn Fn(&mut fixtures::TarBuilder);

    #[test]
    fn a_pax_local_header_the_reader_and_tarfile_would_read_differently_is_rejected() {
        // The names and sizes the script judged were `tarfile`'s: the last of
        // repeated `path` or `size` records, a `GNU.sparse.*` record as the name or
        // size, and a pax `path` over a GNU long name. Each case below was judged by
        // the script under a name it rejected (`/etc/evil`) or a size of 0.
        let dir = tempfile::tempdir().expect("scratch");
        let extra_size = "test content for extra\n".len().to_string();
        let accepted: [(&str, AddHeader<'_>); 5] = [
            ("one path, as the entry is named", &|builder| {
                add_tar_pax_local_header(builder, &[("path", "root/extra")]);
            }),
            ("one path, naming it differently", &|builder| {
                add_tar_pax_local_header(builder, &[("path", "root/renamed")]);
            }),
            ("one size, as long as the entry", &|builder| {
                add_tar_pax_local_header(builder, &[("size", &extra_size)]);
            }),
            ("a long name alone", &|builder| {
                add_tar_gnu_long_name(builder, "root/extra");
            }),
            ("a long name and the same pax path", &|builder| {
                add_tar_gnu_long_name(builder, "root/extra");
                add_tar_pax_local_header(builder, &[("path", "root/extra")]);
            }),
        ];
        for (label, add_header) in accepted {
            let path = bundle_with_extra_entry(dir.path(), add_header, true);
            validate_archive_contents(&path).unwrap_or_else(|error| panic!("{label}: {error:#}"));
        }

        let rejected: [(&str, AddHeader<'_>, &str); 11] = [
            (
                "path twice, the harmless one first",
                &|builder| {
                    add_tar_pax_local_header(
                        builder,
                        &[("path", "root/extra"), ("path", "/etc/evil")],
                    );
                },
                "a pax header sets `path` more than once",
            ),
            (
                "path twice, the harmless one last",
                &|builder| {
                    add_tar_pax_local_header(
                        builder,
                        &[("path", "/etc/evil"), ("path", "root/extra")],
                    );
                },
                "a pax header sets `path` more than once",
            ),
            (
                "size twice",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("size", &extra_size), ("size", "0")]);
                },
                "a pax header sets `size` more than once",
            ),
            (
                "a sparse name",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("GNU.sparse.name", "/etc/evil")]);
                },
                "a pax header sets `GNU.sparse.name`",
            ),
            (
                "a sparse size",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("GNU.sparse.size", "0")]);
                },
                "a pax header sets `GNU.sparse.size`",
            ),
            (
                "a sparse record after a harmless one",
                &|builder| {
                    add_tar_pax_local_header(
                        builder,
                        &[("comment", "x"), ("GNU.sparse.realsize", "0")],
                    );
                },
                "a pax header sets `GNU.sparse.realsize`",
            ),
            (
                "a pax path, then a long name",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("path", "/etc/evil")]);
                    add_tar_gnu_long_name(builder, "root/extra");
                },
                "a GNU long name and a pax `path` name different paths",
            ),
            (
                "a long name, then a pax path",
                &|builder| {
                    add_tar_gnu_long_name(builder, "root/extra");
                    add_tar_pax_local_header(builder, &[("path", "/etc/evil")]);
                },
                "a GNU long name and a pax `path` name different paths",
            ),
            // `tarfile` finds the next header after the pax size and the header's
            // reader after the header's, so a pax size that differs hides entries
            // from one of them.
            (
                "a pax size other than the header's",
                &|builder| add_tar_pax_local_header(builder, &[("size", "0")]),
                "a pax `size` of 0 where the header says 23",
            ),
            (
                "a pax size with a sign",
                &|builder| add_tar_pax_local_header(builder, &[("size", "+23")]),
                "a pax `size` that is not a plain number",
            ),
            (
                "a pax size with an underscore",
                &|builder| add_tar_pax_local_header(builder, &[("size", "2_3")]),
                "a pax `size` that is not a plain number",
            ),
        ];
        for (label, add_header, needle) in rejected {
            let path = bundle_with_extra_entry(dir.path(), add_header, true);
            let text = message(&path);
            assert!(
                text.contains(&format!(
                    "failed to read tar archive rocm-cli-test-linux-amd64.tar.gz: {needle}"
                )),
                "{label}: {text}"
            );
        }
    }

    #[test]
    fn an_extension_followed_by_a_global_header_is_rejected() {
        // The records written before a global header describe `root/extra`, past it:
        // the script's `tarfile` carried them there and judged the entry under them.
        // This reader hands them only to the record that follows them directly.
        let dir = tempfile::tempdir().expect("scratch");
        let comment_global = |builder: &mut fixtures::TarBuilder| {
            add_tar_pax_global_header(builder, &[("comment", "global")]);
        };
        let comment = pax_data(&[("comment", "global")]);
        let named_global = |builder: &mut fixtures::TarBuilder, name: &str| {
            add_tar_extension_record(
                builder,
                EntryType::XGlobalHeader,
                false,
                name,
                comment.as_bytes(),
            );
        };
        let rejected: [(&str, AddHeader<'_>, &str); 8] = [
            (
                "a pax path, then a global header",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("path", "/etc/evil")]);
                    comment_global(builder);
                },
                "a pax header sets `path` and is followed by a pax global header",
            ),
            (
                "a pax size after a harmless record",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("comment", "x"), ("size", "0")]);
                    comment_global(builder);
                },
                "a pax header sets `size` and is followed by a pax global header",
            ),
            (
                "a pax sparse name",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("GNU.sparse.name", "/etc/evil")]);
                    comment_global(builder);
                },
                "a pax header sets `GNU.sparse.name`",
            ),
            (
                "a GNU long name",
                &|builder| {
                    add_tar_gnu_long_name(builder, "/etc/evil");
                    comment_global(builder);
                },
                "a GNU long name is followed by a pax global header",
            ),
            (
                "a pax path and a long name, then a global header",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("path", "/etc/evil")]);
                    add_tar_gnu_long_name(builder, "root/extra");
                    comment_global(builder);
                },
                "a pax header sets `path` and is followed by a pax global header",
            ),
            // The global header's own name is the extension's name: a test that
            // compares the two names cannot tell the extension was there.
            (
                "a GNU long name, then a global header of the same name",
                &|builder| {
                    add_tar_gnu_long_name(builder, "/etc/evil");
                    named_global(builder, "/etc/evil");
                },
                "a GNU long name is followed by a pax global header",
            ),
            (
                "a pax path, then a global header of the same name",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("path", "/etc/evil")]);
                    named_global(builder, "/etc/evil");
                },
                "a pax header sets `path` and is followed by a pax global header",
            ),
            // An equal-name override can hide a repeat of a bundle path.
            (
                "a long name repeating a bundle path, then a global header of that name",
                &|builder| {
                    add_tar_gnu_long_name(builder, "root/README.md");
                    named_global(builder, "root/README.md");
                },
                "a GNU long name is followed by a pax global header",
            ),
        ];
        for (label, add_header, needle) in rejected {
            let path = bundle_with_extra_entry(dir.path(), add_header, true);
            let text = message(&path);
            assert!(
                text.contains(&format!(
                    "failed to read tar archive rocm-cli-test-linux-amd64.tar.gz: {needle}"
                )),
                "{label}: {text}"
            );
        }

        // What sets neither a name nor a size changes nothing the gate judges.
        let accepted: [(&str, AddHeader<'_>); 3] = [
            ("a pax comment", &|builder| {
                add_tar_pax_local_header(builder, &[("comment", "x")]);
                comment_global(builder);
            }),
            ("a long link name", &|builder| {
                add_tar_gnu_long_link(builder, "target");
                comment_global(builder);
            }),
            ("no extension at all", &comment_global),
        ];
        for (label, add_header) in accepted {
            let path = bundle_with_extra_entry(dir.path(), add_header, true);
            validate_archive_contents(&path).unwrap_or_else(|error| panic!("{label}: {error:#}"));
        }

        // An extension with no entry after it is refused by the reader itself, which
        // the script's `tarfile` also failed on.
        let dangling: [AddHeader<'_>; 2] = [
            &|builder| add_tar_pax_local_header(builder, &[("path", "/etc/evil")]),
            &|builder| add_tar_gnu_long_name(builder, "/etc/evil"),
        ];
        for add_header in dangling {
            let path = tar_in(dir.path(), |builder| {
                add_tar_directory(builder, "root");
                for required in LINUX_REQUIRED {
                    add_tar_file(
                        builder,
                        "root",
                        required,
                        LINUX_EXECUTABLES.contains(required),
                    );
                }
                add_header(builder);
            });
            let text = message(&path);
            assert!(
                text.contains(
                    "members found describing a future member but no future member found"
                ),
                "{text}"
            );
        }
    }

    /// The bundle's directory and every required file, with nothing after them.
    fn add_bundle(builder: &mut fixtures::TarBuilder) {
        add_bundle_except(builder, "");
    }

    /// The same without the required file `skipped`, which a test writes itself.
    fn add_bundle_except(builder: &mut fixtures::TarBuilder, skipped: &str) {
        add_tar_directory(builder, "root");
        for required in LINUX_REQUIRED
            .iter()
            .filter(|required| **required != skipped)
        {
            add_tar_file(
                builder,
                "root",
                required,
                LINUX_EXECUTABLES.contains(required),
            );
        }
    }

    /// A case of `a_type_is_read_as_tarfile_reads_it`: the label, the required file the
    /// record replaces, a long name written before it, the record and its data, and the
    /// text the rejection holds (`None` where the archive is valid).
    type TypeRow<'a> = (
        &'a str,
        &'a str,
        Option<&'a str>,
        RawRecord<'a>,
        &'a [u8],
        Option<&'a str>,
    );

    #[test]
    fn a_type_is_read_as_tarfile_reads_it() {
        let dir = tempfile::tempdir().expect("scratch");
        let content: &[u8] = b"test content for the file\n";
        let size = content.len() as u64;
        // A whole record, as the data of a directory header: `tarfile` reads it as the
        // next header, and this reader skipped it.
        let hidden = raw_record_bytes(&RawRecord::file("/etc/evil", 7), b"hidden\n");
        let hidden_size = hidden.len() as u64;
        let record = |name, typeflag, size, magic| RawRecord {
            typeflag,
            magic,
            mode: 0o755,
            ..RawRecord::file(name, size)
        };
        // Each row replaces the required file `skipped` (or adds one) with a record.
        let rows: [TypeRow<'_>; 8] = [
            (
                "a legacy directory in the place of a required executable",
                "bin/rocm",
                None,
                record("root/bin/rocm/", 0, 0, USTAR_MAGIC),
                b"",
                Some("is missing bin/rocm"),
            ),
            (
                "the same with data after it",
                "bin/rocm",
                None,
                record("root/bin/rocm/", 0, size, USTAR_MAGIC),
                content,
                Some("a directory header states a size of 26"),
            ),
            (
                "a legacy directory that is not a required file",
                "",
                None,
                record("root/sub/", 0, 0, USTAR_MAGIC),
                b"",
                None,
            ),
            (
                "a file with a NUL type byte",
                "README.md",
                None,
                record("root/README.md", 0, size, USTAR_MAGIC),
                content,
                None,
            ),
            (
                "a regular file whose name ends in a slash",
                "README.md",
                None,
                record("root/README.md/", b'0', size, USTAR_MAGIC),
                content,
                None,
            ),
            (
                "a NUL-type file whose long name, not its own, ends in a slash",
                "README.md",
                Some("root/README.md/"),
                record("root/README.md", 0, size, USTAR_MAGIC),
                content,
                None,
            ),
            (
                "a directory header with data that holds an entry",
                "",
                None,
                record("root/sub", b'5', hidden_size, USTAR_MAGIC),
                &hidden,
                Some("a directory header states a size of 1024"),
            ),
            (
                "a GNU sparse entry",
                "README.md",
                None,
                record("root/README.md", b'S', size, GNU_MAGIC),
                content,
                Some("a GNU sparse entry"),
            ),
        ];
        for (label, skipped, long_name, record, data, expected) in rows {
            let path = tar_in(dir.path(), |builder| {
                add_bundle_except(builder, skipped);
                if let Some(long_name) = long_name {
                    add_tar_gnu_long_name(builder, long_name);
                }
                add_tar_raw_record(builder, &record, data);
            });
            match expected {
                None => {
                    validate_archive_contents(&path)
                        .unwrap_or_else(|error| panic!("{label}: {error:#}"));
                }
                Some(needle) => {
                    let text = message(&path);
                    assert!(text.contains(needle), "{label}: {text}");
                }
            }
        }
    }

    #[test]
    fn extension_headers_are_applied_whatever_their_magic_or_type() {
        // `tarfile` applies a pax `x` header, a GNU long name or link and a Solaris
        // `X` header to the next entry whatever the magic of their own header. The
        // `tar` crate applies them only with GNU or ustar magic, and handed the
        // others over as entries that the gate dropped or counted as members, so
        // `root/extra` was judged under its own name where `tarfile` judged it
        // under `/etc/evil`.
        let dir = tempfile::tempdir().expect("scratch");
        let evil_path = pax_data(&[("path", "/etc/evil")]);
        let comment = pax_data(&[("comment", "x")]);
        let record = |builder: &mut fixtures::TarBuilder, kind: u8, magic, data: &[u8]| {
            let record = RawRecord {
                typeflag: kind,
                magic,
                ..RawRecord::file("ext", data.len() as u64)
            };
            add_tar_raw_record(builder, &record, data);
        };
        let rows: [(&str, AddHeader<'_>, Option<&str>); 12] = [
            (
                "an old-format pax header setting a path",
                &|builder| record(builder, b'x', NO_MAGIC, evil_path.as_bytes()),
                Some("archive contains an absolute path entry"),
            ),
            (
                "an old-format pax header setting nothing judged",
                &|builder| record(builder, b'x', NO_MAGIC, comment.as_bytes()),
                None,
            ),
            (
                "an old-format GNU long name",
                &|builder| record(builder, b'L', NO_MAGIC, b"/etc/evil\0"),
                Some("archive contains an absolute path entry"),
            ),
            (
                "an old-format GNU long link",
                &|builder| record(builder, b'K', NO_MAGIC, b"target\0"),
                None,
            ),
            (
                "a Solaris pax header setting a path",
                &|builder| record(builder, b'X', USTAR_MAGIC, evil_path.as_bytes()),
                Some("archive contains an absolute path entry"),
            ),
            (
                "a Solaris pax header setting nothing judged",
                &|builder| record(builder, b'X', USTAR_MAGIC, comment.as_bytes()),
                None,
            ),
            (
                "a GNU long name with GNU magic",
                &|builder| add_tar_gnu_long_name(builder, "/etc/evil"),
                Some("archive contains an absolute path entry"),
            ),
            (
                "a pax header, then an old-format one",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("path", "/etc/evil")]);
                    record(builder, b'x', NO_MAGIC, comment.as_bytes());
                },
                Some("two pax headers describe one entry"),
            ),
            (
                "a long name, then an old-format one",
                &|builder| {
                    add_tar_gnu_long_name(builder, "/etc/evil");
                    record(builder, b'L', NO_MAGIC, b"root/extra\0");
                },
                Some("two GNU long names describe one entry"),
            ),
            (
                "a long link, then another",
                &|builder| {
                    add_tar_gnu_long_link(builder, "target");
                    add_tar_gnu_long_link(builder, "target");
                },
                Some("two GNU long links describe one entry"),
            ),
            (
                "a long name, then an old-format pax header",
                &|builder| {
                    add_tar_gnu_long_name(builder, "/etc/evil");
                    record(builder, b'X', USTAR_MAGIC, comment.as_bytes());
                },
                Some("archive contains an absolute path entry"),
            ),
            (
                "a long link and a pax header",
                &|builder| {
                    add_tar_gnu_long_link(builder, "target");
                    add_tar_pax_local_header(builder, &[("comment", "x")]);
                },
                None,
            ),
        ];
        for (label, add_header, expected) in rows {
            let path = bundle_with_extra_entry(dir.path(), add_header, true);
            match expected {
                None => {
                    validate_archive_contents(&path)
                        .unwrap_or_else(|error| panic!("{label}: {error:#}"));
                }
                Some(needle) => {
                    let text = message(&path);
                    assert!(text.contains(needle), "{label}: {text}");
                }
            }
        }
    }

    #[test]
    fn a_name_is_read_as_tarfile_reads_it() {
        // `tarfile` joins a header's ustar `prefix` to its name whatever the magic
        // says; the `tar` crate joins it only for ustar magic, so `/etc` as the
        // prefix of a GNU-magic header went unseen.
        let dir = tempfile::tempdir().expect("scratch");
        let rows: [(&str, &str, &[u8; 8], Option<&str>); 7] = [
            ("root", "extra", USTAR_MAGIC, None),
            ("root", "extra", GNU_MAGIC, None),
            ("root", "extra", NO_MAGIC, None),
            ("", "root/extra", GNU_MAGIC, None),
            ("/etc", "x", GNU_MAGIC, Some("absolute path entry")),
            ("/etc", "x", NO_MAGIC, Some("absolute path entry")),
            (
                "other",
                "x",
                USTAR_MAGIC,
                Some("exactly one top-level directory"),
            ),
        ];
        for (prefix, name, magic, expected) in rows {
            let path = tar_in(dir.path(), |builder| {
                add_bundle(builder);
                let record = RawRecord {
                    prefix: prefix.as_bytes(),
                    magic,
                    ..RawRecord::file(name, 2)
                };
                add_tar_raw_record(builder, &record, b"x\n");
            });
            let label = format!("prefix {prefix:?}, name {name:?}, magic {magic:?}");
            match expected {
                None => {
                    validate_archive_contents(&path).unwrap_or_else(|e| panic!("{label}: {e:#}"));
                }
                Some(needle) => {
                    let text = message(&path);
                    assert!(text.contains(needle), "{label}: {text}");
                }
            }
        }

        // `tarfile` reads a long name up to its first NUL, so two entries whose long
        // names differ only after one are a repeated path. The crate keeps what is
        // after the NUL, and the two names went unmatched.
        let build = |names: &[&str]| {
            tar_in(dir.path(), |builder| {
                add_bundle(builder);
                for name in names {
                    add_tar_gnu_long_name(builder, name);
                    add_tar_data(builder, "ignored", b"x\n", false);
                }
            })
        };
        validate_archive_contents(&build(&["root/dup\0a"]))
            .expect("one name cut at its NUL is the path before it");
        let text = message(&build(&["root/dup\0a", "root/dup\0b"]));
        assert!(text.contains("contains duplicate path: root/dup"), "{text}");
    }

    /// One entry of a zip a test writes: the name's bytes, the general purpose flags
    /// and the central directory's extra field.
    type ZipEntry = (Vec<u8>, u16, Vec<u8>);

    /// The Windows bundle's required files that `keep` accepts, under `root`.
    fn windows_entries(root: &[u8], keep: impl Fn(&str) -> bool) -> Vec<ZipEntry> {
        WINDOWS_REQUIRED
            .iter()
            .filter(|relative| keep(relative))
            .map(|relative| ([root, b"/", relative.as_bytes()].concat(), 0, Vec::new()))
            .collect()
    }

    /// The same entries with the UTF-8 name flag set.
    fn flagged(entries: Vec<ZipEntry>) -> Vec<ZipEntry> {
        entries
            .into_iter()
            .map(|(name, _, extra)| (name, 0x0800, extra))
            .collect()
    }

    fn zip_of(dir: &Path, entries: &[ZipEntry]) -> std::path::PathBuf {
        let records: Vec<RawZipRecord<'_>> = entries
            .iter()
            .map(|(name, flags, extra)| RawZipRecord {
                flags: *flags,
                extra,
                ..RawZipRecord::new(name, b"x\n")
            })
            .collect();
        let path = dir.join("rocm-cli-test-windows-amd64.zip");
        fs::write(&path, raw_zip_records(&records)).expect("write");
        path
    }

    /// The CRC-32 a Unicode Path extra field carries for the header's name.
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = !0_u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    /// An Info-ZIP Unicode Path extra field (id `0x7075`) naming `unicode_name`.
    fn unicode_path_extra(crc: u32, unicode_name: &[u8]) -> Vec<u8> {
        let mut data = vec![1];
        data.extend_from_slice(&crc.to_le_bytes());
        data.extend_from_slice(unicode_name);
        let mut field = 0x7075_u16.to_le_bytes().to_vec();
        field.extend_from_slice(&u16::try_from(data.len()).expect("short").to_le_bytes());
        field.extend_from_slice(&data);
        field
    }

    #[test]
    fn a_zip_name_is_one_string_to_zipfile_and_the_gate_or_it_is_refused() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926, "the CRC-32 check value");
        let dir = tempfile::tempdir().expect("scratch");
        let plain = || windows_entries(b"root", |_| true);
        let with = |extra: ZipEntry| {
            let mut entries = plain();
            entries.push(extra);
            entries
        };
        let mut split = windows_entries(b"r\xc3\xa9", |relative| relative == "bin/rocm.exe");
        split.extend(windows_entries(b"r\x82", |relative| {
            relative != "bin/rocm.exe"
        }));
        let mut split_flagged = flagged(windows_entries(b"r\xc3\xa9", |r| r == "bin/rocm.exe"));
        split_flagged.extend(flagged(windows_entries(b"r\xc3\xa8", |r| {
            r != "bin/rocm.exe"
        })));
        let mut backslash = windows_entries(b"root", |relative| relative != "bin/rocm.exe");
        backslash.push((b"root/bin/rocm.exe\\".to_vec(), 0, Vec::new()));
        let header_name = b"root/extra".to_vec();
        let rows: [(&str, Vec<ZipEntry>, Option<&str>); 11] = [
            ("a plain bundle", plain(), None),
            (
                "a NUL in a name, which zipfile ends the name at",
                with((b"root/README.md\0alias".to_vec(), 0, Vec::new())),
                Some("has a NUL in its name"),
            ),
            (
                "two roots that differ in a byte neither decoding agrees on",
                split,
                Some("not ASCII and is not flagged as UTF-8"),
            ),
            (
                "a non-ASCII name with no flag",
                windows_entries(b"r\xc3\xa9", |_| true),
                Some("not ASCII and is not flagged as UTF-8"),
            ),
            (
                "a non-ASCII name that is flagged and valid UTF-8",
                flagged(windows_entries(b"r\xc3\xa9", |_| true)),
                None,
            ),
            (
                "two flagged UTF-8 roots, which are two roots",
                split_flagged,
                Some("exactly one top-level directory"),
            ),
            (
                "a flagged name that is not UTF-8, which zipfile fails on",
                flagged(with((b"root/caf\xff".to_vec(), 0, Vec::new()))),
                Some("not valid UTF-8"),
            ),
            (
                "a name ending in a backslash",
                backslash,
                Some("ends in a backslash"),
            ),
            (
                "a Unicode Path extra field whose CRC matches",
                with((
                    header_name.clone(),
                    0,
                    unicode_path_extra(crc32(&header_name), b"root/extra2"),
                )),
                Some("Unicode Path extra field"),
            ),
            (
                "a Unicode Path extra field whose CRC does not",
                with((
                    header_name.clone(),
                    0,
                    unicode_path_extra(0, b"root/extra2"),
                )),
                Some("Unicode Path extra field"),
            ),
            (
                "a Unicode Path extra field naming an unsafe path",
                with((
                    header_name.clone(),
                    0,
                    unicode_path_extra(crc32(&header_name), b"/etc/evil"),
                )),
                Some("Unicode Path extra field"),
            ),
        ];
        for (label, entries, expected) in rows {
            let path = zip_of(dir.path(), &entries);
            match expected {
                None => {
                    validate_archive_contents(&path)
                        .unwrap_or_else(|error| panic!("{label}: {error:#}"));
                }
                Some(needle) => {
                    let text = message(&path);
                    assert!(text.contains(needle), "{label}: {text}");
                }
            }
        }
    }

    #[test]
    fn a_tar_name_is_valid_utf_8_without_a_nul_or_it_is_refused() {
        // `tarfile` reads a name with `surrogateescape`, which keeps two names that
        // differ only in a byte that is not UTF-8 apart. A lossy copy turned both
        // into one `U+FFFD`, and two such roots into one directory.
        let dir = tempfile::tempdir().expect("scratch");
        let required_under = |first: &[u8], second: &[u8]| {
            tar_in(dir.path(), |builder| {
                for (index, relative) in LINUX_REQUIRED.iter().enumerate() {
                    let root = if index == 0 { first } else { second };
                    let name = [root, b"/", relative.as_bytes()].concat();
                    let mode = if LINUX_EXECUTABLES.contains(relative) {
                        0o755
                    } else {
                        0o644
                    };
                    let record = RawRecord {
                        mode,
                        ..RawRecord::file_named(&name, 2)
                    };
                    add_tar_raw_record(builder, &record, b"x\n");
                }
            })
        };
        let text = message(&required_under(b"r\xff", b"r\xfe"));
        assert!(text.contains("is not valid UTF-8"), "{text}");
        let text = message(&required_under(b"r\xff", b"r\xff"));
        assert!(text.contains("is not valid UTF-8"), "{text}");
        validate_archive_contents(&required_under(b"r\xc3\xa9", b"r\xc3\xa9"))
            .expect("a non-ASCII name that is valid UTF-8 is one string to both");

        let evil_path = pax_record_bytes("path", b"root/\xff");
        let nul_path = pax_record_bytes("path", b"root/ok\0tail");
        let utf8_path = pax_record_bytes("path", "root/caf\u{e9}".as_bytes());
        let pax = |builder: &mut fixtures::TarBuilder, data: &[u8]| {
            add_tar_extension_record(builder, EntryType::XHeader, false, "pax", data);
        };
        let rows: [(&str, AddHeader<'_>, Option<&str>); 7] = [
            (
                "a header name that is not UTF-8",
                &|builder| {
                    let record = RawRecord::file_named(b"root/\xff", 2);
                    add_tar_raw_record(builder, &record, b"x\n");
                },
                Some("is not valid UTF-8"),
            ),
            (
                "a ustar prefix that is not UTF-8",
                &|builder| {
                    let record = RawRecord {
                        prefix: b"\xff",
                        ..RawRecord::file("x", 2)
                    };
                    add_tar_raw_record(builder, &record, b"x\n");
                },
                Some("is not valid UTF-8"),
            ),
            (
                "a GNU long name that is not UTF-8",
                &|builder| add_tar_gnu_long_name_bytes(builder, b"root/\xff"),
                Some("is not valid UTF-8"),
            ),
            (
                "a pax path that is not UTF-8",
                &|builder| pax(builder, &evil_path),
                Some("is not valid UTF-8"),
            ),
            (
                "a pax path with a NUL, which tarfile keeps",
                &|builder| pax(builder, &nul_path),
                Some("holds a NUL byte"),
            ),
            (
                "a pax path that is valid UTF-8",
                &|builder| pax(builder, &utf8_path),
                None,
            ),
            (
                "a GNU long name cut at its NUL",
                &|builder| add_tar_gnu_long_name_bytes(builder, b"root/ok\0\xff"),
                None,
            ),
        ];
        for (label, add_header, expected) in rows {
            let path = tar_in(dir.path(), |builder| {
                add_bundle(builder);
                add_header(builder);
                // The record the header describes, named so that only it can fail.
                add_tar_data(builder, "root/extra", b"x\n", false);
            });
            match expected {
                None => {
                    validate_archive_contents(&path)
                        .unwrap_or_else(|error| panic!("{label}: {error:#}"));
                }
                Some(needle) => {
                    let text = message(&path);
                    assert!(text.contains(needle), "{label}: {text}");
                }
            }
        }
    }

    #[test]
    fn a_pax_payload_that_tarfile_cannot_read_and_the_crate_can_is_refused() {
        // The `tar` crate takes the first, third and fourth of these, and stops silently at
        // the blank line of the second, so the records after it were never seen. Python 3.13
        // ends the archive at an invalid header, and an older Python can read the records
        // before it, so each is refused whatever the Python.
        let dir = tempfile::tempdir().expect("scratch");
        let payloads: [(&str, &[u8]); 4] = [
            ("a signed length", b"+20 path=root/extra\n"),
            (
                "a blank line before a record",
                b"5 x=\n\n18 path=/etc/evil\n",
            ),
            ("a record without its newline", b"19 path=root/extra"),
            ("data after the records", b"5 x=\n\0junk"),
        ];
        for (label, payload) in payloads {
            // A local header, in front of an entry whose own name is not safe: the
            // record that would rename it is the only thing between it and the gate.
            let local = tar_in(dir.path(), |builder| {
                add_bundle(builder);
                add_tar_extension_record(builder, EntryType::XHeader, false, "pax", payload);
                add_tar_raw_record(builder, &RawRecord::file("/etc/evil", 2), b"x\n");
            });
            let text = message(&local);
            assert!(
                text.contains("an invalid pax record"),
                "{label}, local: {text}"
            );
            // A global header, in front of an entry that is fine.
            let global = tar_in(dir.path(), |builder| {
                add_bundle(builder);
                add_tar_extension_record(builder, EntryType::XGlobalHeader, false, "pax", payload);
                add_tar_file(builder, "root", "extra", false);
            });
            let text = message(&global);
            assert!(
                text.contains("an invalid pax record"),
                "{label}, global: {text}"
            );
        }
        // The same records, written as `tarfile` reads them, are read.
        let good = tar_in(dir.path(), |builder| {
            add_bundle(builder);
            add_tar_extension_record(
                builder,
                EntryType::XHeader,
                false,
                "pax",
                b"0021 path=root/extra\n",
            );
            add_tar_raw_record(builder, &RawRecord::file("/etc/evil", 2), b"x\n");
        });
        validate_archive_contents(&good).expect("a padded length and a renamed entry");
    }

    /// A case of the padding test: what it is, its type, the data, the padding, the
    /// entry's own name and the result.
    type Row<'a> = (
        &'a str,
        EntryType,
        &'a [u8],
        &'a [u8],
        &'a str,
        Option<&'a str>,
    );

    #[test]
    fn the_padding_after_an_extension_records_data_is_read_as_tarfile_reads_it() {
        // `tarfile` reads an extension record's whole block, so a pax record can sit in
        // the padding after the data, a record can run on into it, and a long name that
        // has no NUL in its data ends at the first one in the padding. The `tar` crate
        // hands over the data alone, so the gate read each of these as it was not read.
        // Each row was run through `tarfile`, which names the entry as `expected` says.
        let dir = tempfile::tempdir().expect("scratch");
        // (what it is, its type, the data, the padding, the entry's own name, the result)
        let rows: [Row<'_>; 7] = [
            (
                "a pax record in the padding of a local header",
                EntryType::XHeader,
                b"5 x=\n",
                b"18 path=/etc/evil\n",
                "root/extra",
                Some("archive contains an absolute path entry"),
            ),
            (
                "a pax record in the padding of a global header",
                EntryType::XGlobalHeader,
                b"5 x=\n",
                b"18 path=/etc/evil\n",
                "root/extra",
                Some("a pax global header sets `path`"),
            ),
            (
                "a long name whose NUL is in the padding",
                EntryType::GNULongName,
                b"root/ok",
                b"/../../../etc\0",
                "root/extra",
                Some("archive contains an unsafe path entry"),
            ),
            (
                "a pax record that runs on into the padding",
                EntryType::XHeader,
                b"19 path=root/extra",
                b"\n",
                "/etc/evil",
                None,
            ),
            (
                "a long name that runs on into the padding",
                EntryType::GNULongName,
                b"root/extr",
                b"a\0",
                "/etc/evil",
                None,
            ),
            (
                "padding that holds something after a NUL",
                EntryType::XHeader,
                b"5 x=\n",
                b"\0junk",
                "root/extra",
                Some("data that is not padding follows the records"),
            ),
            (
                "padding of zeros",
                EntryType::XHeader,
                b"5 x=\n",
                b"",
                "root/extra",
                None,
            ),
        ];
        for (label, kind, data, padding, entry_name, expected) in rows {
            let path = tar_in(dir.path(), |builder| {
                add_bundle(builder);
                add_tar_extension_record_padded(builder, kind, data, padding);
                add_tar_raw_record(builder, &RawRecord::file(entry_name, 2), b"x\n");
            });
            match expected {
                None => {
                    validate_archive_contents(&path)
                        .unwrap_or_else(|error| panic!("{label}: {error:#}"));
                }
                Some(needle) => {
                    let text = message(&path);
                    assert!(text.contains(needle), "{label}: {text}");
                }
            }
        }
    }

    #[test]
    fn a_corrupt_header_block_after_the_last_member_is_rejected() {
        // The script stopped reading at an unreadable header after the first member
        // and accepted everything before it; this reader fails on it. The same
        // archive without the garbage block is a valid bundle.
        let dir = tempfile::tempdir().expect("scratch");
        let build = |garbage: bool| {
            tar_in(dir.path(), |builder| {
                add_tar_directory(builder, "root");
                for required in LINUX_REQUIRED {
                    add_tar_file(
                        builder,
                        "root",
                        required,
                        LINUX_EXECUTABLES.contains(required),
                    );
                }
                if garbage {
                    add_tar_garbage_block(builder);
                }
            })
        };
        validate_archive_contents(&build(false)).expect("the control bundle passes");
        let text = message(&build(true));
        assert!(
            text.contains("failed to read tar archive rocm-cli-test-linux-amd64.tar.gz"),
            "{text}"
        );
    }

    #[test]
    fn a_file_that_is_not_an_archive_names_the_reader_that_failed() {
        let dir = tempfile::tempdir().expect("scratch");
        let tarball = dir.path().join("rocm-cli-test-linux-amd64.tar.gz");
        fs::write(&tarball, b"not a gzip stream").expect("write");
        assert!(
            message(&tarball)
                .contains("failed to read tar archive rocm-cli-test-linux-amd64.tar.gz")
        );
        let zipped = dir.path().join("rocm-cli-test-windows-amd64.zip");
        fs::write(&zipped, b"not a zip").expect("write");
        assert!(
            message(&zipped).contains("failed to read zip archive rocm-cli-test-windows-amd64.zip")
        );
    }

    #[test]
    fn an_unsupported_extension_is_rejected() {
        assert!(
            message(Path::new("rocm-cli-linux-amd64.tar.xz"))
                .contains("unsupported archive extension")
        );
    }
}
