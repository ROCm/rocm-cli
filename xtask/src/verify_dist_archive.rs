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
//! Its pax headers are read where the `tar` crate and the script's `tarfile` would
//! choose different names or sizes, and those are refused rather than judged
//! (`reject_overriding_global_header`, `reject_ambiguous_local_pax`). So are the
//! records written for an entry that the reader does not carry to it, because a pax
//! global header comes between them and the entry
//! (`reject_extension_lost_to_global_header`), and an extension header the crate
//! does not apply at all, one without GNU or ustar magic or a Solaris `X` one
//! (`unapplied_extension`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use flate2::read::MultiGzDecoder;
use tar::EntryType;
use zip::ZipArchive;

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

/// The most a pax global header may hold. A real one is a few records; the bound
/// keeps a header that claims gigabytes from being read into memory.
const MAX_GLOBAL_HEADER_BYTES: u64 = 64 * 1024;

fn invalid_pax(message: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

/// Whether a pax key is one of the sparse-file records, `GNU.sparse.name`,
/// `GNU.sparse.size`, `GNU.sparse.realsize` and the rest. The script's `tarfile`
/// applied the first as the entry's name and the other two as its size; this
/// reader ignores every one of them and judges the header's own name and size.
fn is_sparse_key(key: &[u8]) -> bool {
    key.starts_with(b"GNU.sparse.")
}

/// Whether a pax record sets what the gate judges an entry by, its name or size,
/// as `tarfile` reads it.
fn sets_name_or_size(key: &[u8]) -> bool {
    matches!(key, b"path" | b"size") || is_sparse_key(key)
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
fn reject_overriding_global_header(
    entry: &mut tar::Entry<'_, impl std::io::Read>,
) -> std::io::Result<()> {
    use std::io::Read;

    if entry.size() > MAX_GLOBAL_HEADER_BYTES {
        return Err(invalid_pax(format!(
            "a pax global header holds {} bytes, more than the {MAX_GLOBAL_HEADER_BYTES} read",
            entry.size()
        )));
    }
    let mut records = Vec::new();
    entry.read_to_end(&mut records)?;
    for record in tar::PaxExtensions::new(&records) {
        let key = record?.key_bytes();
        if sets_name_or_size(key) {
            return Err(invalid_pax(format!(
                "a pax global header sets `{}`, which changes every later entry",
                String::from_utf8_lossy(key)
            )));
        }
    }
    Ok(())
}

/// Refuse a global header that the extension records written just before it
/// would govern.
///
/// A pax `x` header or GNU long name describes the entry that follows it. The `tar`
/// crate attaches the ones it has read to the next record it returns, and when that
/// record is a global header they are cleared with it, so they never reach the
/// entry after the global header. The script's `tarfile` carries them past the
/// global header to that entry, so it judged an entry under a `path` or `size` this
/// reader never applied. Records that set neither, a comment or a long link name,
/// change nothing the gate judges and pass. A global header's own payload is read
/// first (see [`reject_overriding_global_header`]), which leaves only the records
/// carried over from before it for `pax_extensions`.
fn reject_extension_lost_to_global_header(
    entry: &mut tar::Entry<'_, impl std::io::Read>,
) -> std::io::Result<()> {
    if let Some(records) = entry.pax_extensions()? {
        for record in records {
            let key = record?.key_bytes();
            if sets_name_or_size(key) {
                return Err(invalid_pax(format!(
                    "a pax header sets `{}` and is followed by a pax global header, not by the \
                     entry it governs",
                    String::from_utf8_lossy(key)
                )));
            }
        }
    }
    if entry.path_bytes() != entry.header().path_bytes() {
        return Err(invalid_pax(
            "a GNU long name is followed by a pax global header, not by the entry it governs"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Refuse an entry whose own pax header (the records written just before it) the
/// `tar` crate and the script's `tarfile` would read differently.
///
/// Both apply a local header's `path` and `size` to the entry, so one of each is
/// fine. They part ways in three cases, each of which would leave this reader
/// judging a different name or size from the one `tarfile` judged:
///
/// - `path` or `size` more than once: `tarfile` keeps the last, the crate the first.
/// - a `GNU.sparse.*` record: `tarfile` applies it as the name or size, the crate
///   ignores it.
/// - a `path` record together with a GNU long name that names another path:
///   `tarfile` lets the pax record win, the crate the long name.
///
/// `cargo xtask package` writes no pax header, so it cannot refuse a bundle that
/// command builds. An entry with no pax header has nothing to read.
fn reject_ambiguous_local_pax(
    entry: &mut tar::Entry<'_, impl std::io::Read>,
) -> std::io::Result<()> {
    // The crate's own choice: the GNU long name when there is one, else the first
    // pax `path`, else the header's name.
    let effective_path = entry.path_bytes().into_owned();
    let Some(records) = entry.pax_extensions()? else {
        return Ok(());
    };
    let mut pax_path: Option<Vec<u8>> = None;
    let mut sizes = 0_usize;
    for record in records {
        let record = record?;
        let key = record.key_bytes();
        let shown = String::from_utf8_lossy(key);
        if is_sparse_key(key) {
            return Err(invalid_pax(format!(
                "a pax header sets `{shown}`, which `tarfile` reads as the entry's name or size \
                 and this reader does not"
            )));
        }
        if key == b"path" && pax_path.replace(record.value_bytes().to_vec()).is_some() {
            return Err(invalid_pax(
                "a pax header sets `path` more than once, and `tarfile` keeps the last where \
                 this reader keeps the first"
                    .to_owned(),
            ));
        }
        if key == b"size" {
            sizes += 1;
            if sizes > 1 {
                return Err(invalid_pax(
                    "a pax header sets `size` more than once, and `tarfile` keeps the last \
                     where this reader keeps the first"
                        .to_owned(),
                ));
            }
        }
    }
    if pax_path.is_some_and(|path| path != effective_path) {
        return Err(invalid_pax(
            "a GNU long name and a pax `path` name different paths for one entry, and \
             `tarfile` and this reader pick different ones"
                .to_owned(),
        ));
    }
    Ok(())
}

/// The type byte of a Solaris pax header, which `tarfile` reads as a pax `x`
/// header and the `tar` crate does not know.
const SOLARIS_PAX_HEADER: u8 = b'X';

/// The error for an extension header the `tar` crate handed over as an entry of its
/// own instead of applying it to the entry after it.
///
/// The crate applies a pax `x` header, a GNU long name or a GNU long link only when
/// its own header has GNU or ustar magic (`next_entry` in the crate's `archive.rs`),
/// and has no notion of a Solaris `X` header at all. `tarfile` applies all of them
/// whatever the magic, so the entry after one was judged under its `path` or
/// `size`, and here it would be judged under its own header, with the extension
/// counted as a member or dropped.
fn unapplied_extension(entry: &tar::Entry<'_, impl std::io::Read>) -> std::io::Error {
    invalid_pax(format!(
        "an extension header of type `{}` was not applied to the entry after it: the `tar` \
         crate applies one only with GNU or ustar magic, and never a Solaris `X` one, where \
         `tarfile` applies each",
        char::from(entry.header().entry_type().as_byte())
    ))
}

/// Every member of a `.tar.gz`, in archive order.
///
/// The stream is read through every gzip member, as Python's gzip reader reads it:
/// a tar stream split across members at an entry boundary is one archive.
fn read_tar_members(archive: &Path) -> std::io::Result<Vec<Member>> {
    let mut package = tar::Archive::new(MultiGzDecoder::new(File::open(archive)?));
    let mut members = Vec::new();
    // Whether the last record read was a global header, with no entry after it yet.
    let mut ends_in_global_header = false;
    for entry in package.entries()? {
        let mut entry = entry?;
        let kind = match entry.header().entry_type() {
            EntryType::Regular | EntryType::Continuous | EntryType::GNUSparse => Kind::File,
            EntryType::Directory => Kind::Directory,
            EntryType::Char
            | EntryType::Block
            | EntryType::Fifo
            | EntryType::Symlink
            | EntryType::Link => Kind::Special,
            // Pax extended headers are metadata, not members, and `tarfile` does not
            // list them either. The reader applies GNU long names and pax local
            // headers to the entry they precede and never yields them, so the first
            // arm sees a pax global header. A global header that overrides what is
            // judged, or that cuts off the records before it, is refused first.
            EntryType::XGlobalHeader => {
                reject_overriding_global_header(&mut entry)?;
                reject_extension_lost_to_global_header(&mut entry)?;
                ends_in_global_header = true;
                continue;
            }
            // An extension header that does reach here was not applied to the entry
            // after it, which `tarfile` applies it to.
            EntryType::XHeader | EntryType::GNULongName | EntryType::GNULongLink => {
                return Err(unapplied_extension(&entry));
            }
            other if other.as_byte() == SOLARIS_PAX_HEADER => {
                return Err(unapplied_extension(&entry));
            }
            _ => Kind::Other,
        };
        ends_in_global_header = false;
        reject_ambiguous_local_pax(&mut entry)?;
        members.push(Member {
            name: String::from_utf8_lossy(&entry.path_bytes()).into_owned(),
            kind,
            size: entry.size(),
            mode: entry.header().mode()?,
        });
    }
    // `tarfile` fetches the entry a pax header precedes and fails when the archive
    // ends first ("end of file header"), so an archive cut off there was rejected.
    if ends_in_global_header {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "a pax global header is the last record, with no entry after it",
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

fn read_zip_members(archive: &Path) -> anyhow::Result<ZipMembers> {
    let mut package = ZipArchive::new(File::open(archive)?)?;
    let repeats_a_name = package.has_duplicate_names();
    let mut members = Vec::new();
    for index in 0..package.len() {
        let entry = package.by_index_raw(index)?;
        let name = entry.name()?.into_owned();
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

    /// A GNU long name entry (type `L`): the entry added next is named `name`.
    pub(crate) fn add_tar_gnu_long_name(builder: &mut TarBuilder, name: &str) {
        add_tar_gnu_long_entry(builder, EntryType::GNULongName, name);
    }

    /// A GNU long link entry (type `K`): the entry added next links to `target`.
    pub(crate) fn add_tar_gnu_long_link(builder: &mut TarBuilder, target: &str) {
        add_tar_gnu_long_entry(builder, EntryType::GNULongLink, target);
    }

    fn add_tar_gnu_long_entry(builder: &mut TarBuilder, kind: EntryType, text: &str) {
        let mut data = text.as_bytes().to_vec();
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

    /// A zip file written byte by byte, for what `ZipWriter` will not write: two
    /// records with one name. Entries are stored, not compressed, and the CRC is
    /// left at zero because only entry metadata is ever read.
    pub(crate) fn raw_zip(records: &[(&str, &[u8])]) -> Vec<u8> {
        fn short(value: usize) -> [u8; 2] {
            u16::try_from(value).expect("fits in 16 bits").to_le_bytes()
        }
        fn long(value: usize) -> [u8; 4] {
            u32::try_from(value).expect("fits in 32 bits").to_le_bytes()
        }
        const DOS_DATE_1980_01_01: [u8; 2] = [0x21, 0x00];

        let mut out = Vec::new();
        let mut offsets = Vec::new();
        for (name, data) in records {
            offsets.push(out.len());
            out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
            out.extend_from_slice(&short(20)); // version needed
            out.extend_from_slice(&short(0)); // flags
            out.extend_from_slice(&short(0)); // stored
            out.extend_from_slice(&short(0)); // time
            out.extend_from_slice(&DOS_DATE_1980_01_01);
            out.extend_from_slice(&long(0)); // crc
            out.extend_from_slice(&long(data.len())); // compressed size
            out.extend_from_slice(&long(data.len())); // uncompressed size
            out.extend_from_slice(&short(name.len()));
            out.extend_from_slice(&short(0)); // extra field length
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);
        }
        let central_start = out.len();
        for ((name, data), offset) in records.iter().zip(&offsets) {
            out.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
            out.extend_from_slice(&short(20)); // version made by (DOS)
            out.extend_from_slice(&short(20)); // version needed
            out.extend_from_slice(&short(0)); // flags
            out.extend_from_slice(&short(0)); // stored
            out.extend_from_slice(&short(0)); // time
            out.extend_from_slice(&DOS_DATE_1980_01_01);
            out.extend_from_slice(&long(0)); // crc
            out.extend_from_slice(&long(data.len()));
            out.extend_from_slice(&long(data.len()));
            out.extend_from_slice(&short(name.len()));
            out.extend_from_slice(&short(0)); // extra field length
            out.extend_from_slice(&short(0)); // comment length
            out.extend_from_slice(&short(0)); // disk number
            out.extend_from_slice(&short(0)); // internal attributes
            out.extend_from_slice(&long(0)); // external attributes
            out.extend_from_slice(&long(*offset));
            out.extend_from_slice(name.as_bytes());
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
        add_tar_data, add_tar_directory, add_tar_extension_record, add_tar_file,
        add_tar_garbage_block, add_tar_global_header_data, add_tar_gnu_long_link,
        add_tar_gnu_long_name, add_tar_pax_global_header, add_tar_pax_local_header,
        add_tar_raw_name, add_tar_special, add_zip_file, create_test_tar, create_test_zip,
        finish_tar, new_tar, new_zip, pax_data, raw_zip,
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
        let value = "x".repeat(MAX_GLOBAL_HEADER_BYTES as usize - 15);
        let at_the_bound = bundle_with_extra_entry(
            dir.path(),
            |builder| add_tar_pax_global_header(builder, &[("comment", &value)]),
            false,
        );
        validate_archive_contents(&at_the_bound).expect("a header at the bound is read");

        // One byte more is refused without being read: the data is not even records.
        let over = vec![b'x'; MAX_GLOBAL_HEADER_BYTES as usize + 1];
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

        let rejected: [(&str, AddHeader<'_>, &str); 8] = [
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
        // The reader hands the records written before a global header to that
        // header and clears them there, so they never reach `root/extra`, which the
        // script's `tarfile` judged under them.
        let dir = tempfile::tempdir().expect("scratch");
        let comment_global = |builder: &mut fixtures::TarBuilder| {
            add_tar_pax_global_header(builder, &[("comment", "global")]);
        };
        let rejected: [(&str, AddHeader<'_>, &str); 5] = [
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
                "a pax header sets `GNU.sparse.name` and is followed by a pax global header",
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

    #[test]
    fn an_extension_header_the_reader_did_not_apply_is_rejected() {
        // The header's own name sits inside `root`, so that a rejection cannot come
        // from the extension being counted as a second top-level directory.
        let dir = tempfile::tempdir().expect("scratch");
        let evil_path = pax_data(&[("path", "/etc/evil")]);
        let comment = pax_data(&[("comment", "x")]);
        let old = |builder: &mut fixtures::TarBuilder, kind, data: &[u8]| {
            add_tar_extension_record(builder, kind, true, "root/ghost", data);
        };
        let solaris = |builder: &mut fixtures::TarBuilder, data: &[u8]| {
            let kind = EntryType::new(SOLARIS_PAX_HEADER);
            add_tar_extension_record(builder, kind, false, "root/ghost", data);
        };
        let rejected: [(&str, AddHeader<'_>, char); 7] = [
            (
                "an old-format pax header",
                &|builder| old(builder, EntryType::XHeader, evil_path.as_bytes()),
                'x',
            ),
            (
                "an old-format pax header that sets nothing judged",
                &|builder| old(builder, EntryType::XHeader, comment.as_bytes()),
                'x',
            ),
            (
                "an old-format GNU long name",
                &|builder| old(builder, EntryType::GNULongName, b"/etc/evil\0"),
                'L',
            ),
            (
                "an old-format GNU long link",
                &|builder| old(builder, EntryType::GNULongLink, b"target\0"),
                'K',
            ),
            (
                "a Solaris pax header",
                &|builder| solaris(builder, evil_path.as_bytes()),
                'X',
            ),
            (
                "a pax header, then an old-format one",
                &|builder| {
                    add_tar_pax_local_header(builder, &[("path", "/etc/evil")]);
                    old(builder, EntryType::XHeader, comment.as_bytes());
                },
                'x',
            ),
            (
                "a GNU long name, then a Solaris pax header",
                &|builder| {
                    add_tar_gnu_long_name(builder, "/etc/evil");
                    solaris(builder, comment.as_bytes());
                },
                'X',
            ),
        ];
        for (label, add_header, kind) in rejected {
            let path = bundle_with_extra_entry(dir.path(), add_header, true);
            let text = message(&path);
            assert!(
                text.contains(&format!(
                    "failed to read tar archive rocm-cli-test-linux-amd64.tar.gz: an extension \
                     header of type `{kind}` was not applied to the entry after it"
                )),
                "{label}: {text}"
            );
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
