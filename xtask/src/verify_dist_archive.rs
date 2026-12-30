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
//! # What the tar side accepts
//!
//! The gate accepts exactly what `cargo xtask package` writes and nothing else on
//! the tar side. Every header is read in-house ([`plain_header`]) and is refused
//! unless it is a GNU header (`ustar  \0`) for a regular file or a directory, with
//! the name in the name field alone, every number as octal digits and a NUL, a
//! checksum that is the unsigned sum, a directory of size 0, the device numbers
//! empty or zero (all NUL, or zero digits and a NUL), and everything else (link
//! name, user and group names, prefix) empty. There is no
//! allowance for a pax header, a GNU long name or link, a sparse entry, a link, a
//! device, the ustar or the old format, or a number in the binary form, because
//! each of those is read one way by the script's `tarfile` and another by the `tar`
//! crate, and a bundle that `package` builds uses none of them. What the script
//! accepted and the gate now refuses is therefore: a name longer than 100 bytes
//! (written as a long name or a pax `path`), any extension header, any entry that
//! is not a file or a directory, a number that is not plain octal (a sign, spaces,
//! a `0o` or `_`, a binary size or mode), a header that is not a GNU one, and a
//! bad checksum. A `.tar.gz` is read through every gzip member, as Python's gzip
//! reader reads it, so a stream split across members at an entry boundary is one
//! archive; its end is the first block of zeros.
//!
//! # The invariant the reader is built on
//!
//! A name the gate compares, counts or joins is the same string to the script's
//! Python reader, or the archive is refused. The gate never takes a name from the
//! `tar` or `zip` crate's own decoding where that can differ from Python's:
//!
//! - **Every member name is valid UTF-8 and holds no NUL**, in a tar and in a zip
//!   (`utf8_member_name`, `zip_member_name`). `tarfile` reads a name with
//!   `surrogateescape` and keeps two names that differ only in a byte that is not
//!   UTF-8 apart, where a lossy copy gives both one `U+FFFD` (and two such roots
//!   one directory); `zipfile` ends a name at its first NUL, where the crate keeps
//!   it (and two names that differ after it are a repeated path).
//! - **A zip name is ASCII, or flagged as UTF-8 and valid UTF-8.** `zipfile` reads
//!   an unflagged name as cp437 and the crate reads it as UTF-8 when it can, so a
//!   non-ASCII unflagged name is two different strings. A name does not end in a
//!   backslash, which is a directory to `zipfile` on a Windows host and a file on a
//!   Linux one, and its entry has no Unicode Path extra field, which the Python
//!   versions that read it (3.13 does) apply to the name and the crate applies too.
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
use zip::read::ZipFile;
use zip::{ExtraField, ZipArchive};

/// Files every Linux bundle must carry besides its binaries. First-party engines
/// are built into `rocm`, so no `rocm-engine-*` binary is part of the shipped
/// bundle.
const LINUX_SHARED: &[&str] = &["README.md", "LICENSE.TXT", "install.sh"];
/// Files every Windows bundle must carry besides its binaries.
const WINDOWS_SHARED: &[&str] = &["README.md", "LICENSE.TXT", "install.ps1"];

/// The files a bundle must carry: `bin/<binary>` (with `.exe` for Windows) for each
/// of `binaries`, then the shared files of the platform.
pub(crate) fn required_files(windows: bool, binaries: &[String]) -> Vec<String> {
    let (extension, shared) = if windows {
        (".exe", WINDOWS_SHARED)
    } else {
        ("", LINUX_SHARED)
    };
    binaries
        .iter()
        .map(|binary| format!("bin/{binary}{extension}"))
        .chain(shared.iter().map(|file| (*file).to_owned()))
        .collect()
}

/// The Linux files that must have an execute bit: the binaries and the installer. A
/// zip entry's mode is not checked.
pub(crate) fn linux_executables(binaries: &[String]) -> Vec<String> {
    binaries
        .iter()
        .map(|binary| format!("bin/{binary}"))
        .chain(["install.sh".to_owned()])
        .collect()
}

/// What kind of entry an archive member is, reduced to what the checks need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Directory,
    /// A symbolic link, which a zip can hold and never belongs in a release bundle. A
    /// tar can hold no entry of this kind: only a regular file or a directory is read.
    Special,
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

/// Whether the file name ends in `.zip`, in any letter case. A plain suffix test,
/// as `verify_dist.rs`'s `is_archive` and the script's `endswith` use, so a file
/// named exactly `.zip` is judged the same way by every check.
fn is_zip_name(name: &str) -> bool {
    name.to_lowercase().ends_with(".zip")
}

/// The required and executable files for an archive, by its extension.
fn required_for_archive(name: &str, binaries: &[String]) -> Result<(Vec<String>, Vec<String>)> {
    if is_zip_name(name) {
        Ok((required_files(true, binaries), Vec::new()))
    } else if name.to_lowercase().ends_with(".tar.gz") {
        Ok((required_files(false, binaries), linux_executables(binaries)))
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

/// The size of a tar block.
const BLOCK: usize = 512;
const BLOCK_U64: u64 = 512;

/// The magic and version of a GNU header, `ustar` and two spaces: what the `tar`
/// crate's `Builder` writes, and so `cargo xtask package`.
const GNU_MAGIC: &[u8; 8] = b"ustar  \0";

fn bad_header(why: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!("a tar header that `cargo xtask package` does not write: {why}"),
    )
}

/// The bytes of a C-string field up to its first NUL.
fn until_nul(bytes: &[u8]) -> &[u8] {
    bytes
        .iter()
        .position(|byte| *byte == 0)
        .map_or(bytes, |end| &bytes[..end])
}

fn is_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|byte| *byte == 0)
}

/// A number field as the `tar` crate's `Builder` writes every one of them: all
/// octal digits and a final NUL. Python's `nti` reads the same field as the same
/// number. Nothing else is taken: not the binary form that starts with a byte of
/// `0x80` or `0xFF` (the `tar` crate keeps the last eight bytes of one and drops the
/// rest, `nti` keeps all of them), and not a sign, a space, an underscore or a `0o`,
/// which `nti` reads and the crate does not.
fn octal_field(
    block: &[u8; BLOCK],
    at: std::ops::Range<usize>,
    what: &str,
) -> std::io::Result<u64> {
    let field = &block[at];
    let (digits, end) = field.split_at(field.len() - 1);
    let octal = digits.iter().all(|byte| (b'0'..=b'7').contains(byte));
    if end != [0] || !octal {
        return Err(bad_header(format!(
            "the {what} field is not octal digits and a NUL"
        )));
    }
    std::str::from_utf8(digits)
        .ok()
        .and_then(|text| u64::from_str_radix(text, 8).ok())
        .ok_or_else(|| bad_header(format!("the {what} field is out of range")))
}

/// A number field that is all zeros, or a NUL-terminated field of zero digits.
fn is_zero_number(field: &[u8]) -> bool {
    is_zero(field) || (field.ends_with(&[0]) && field[..field.len() - 1].iter().all(|b| *b == b'0'))
}

/// A tar name as the string the gate compares, counts and joins, which must be the
/// same string to `tarfile`: valid UTF-8, because `tarfile` reads a name with
/// `surrogateescape`, which keeps two names that differ only in a byte that is not
/// UTF-8 apart, where a lossy copy gives both one `U+FFFD` (and two such roots one
/// directory). A NUL cannot remain: the name ends at the first one.
fn utf8_member_name(bytes: &[u8]) -> std::io::Result<String> {
    String::from_utf8(bytes.to_vec()).map_err(|error| {
        bad_header(format!(
            "the name {:?} is not valid UTF-8",
            String::from_utf8_lossy(error.as_bytes())
        ))
    })
}

/// The member a header describes, which is accepted only if every field is the
/// one `cargo xtask package` writes: a GNU header (`ustar  \0`) for a regular file
/// (`0`) or a directory (`5`), a name in the name field alone, numbers as octal
/// digits and a NUL, a checksum that is the unsigned sum, a directory of size 0,
/// the device numbers empty or zero (all NUL, or zero digits and a NUL), and
/// everything else, the link name, the user and group names and the prefix and
/// what follows it, empty.
///
/// Everything this refuses is something `tarfile` reads and the `tar` crate reads
/// differently, or reads and `package` never writes: a long name, a pax header
/// (local or global), a sparse entry, another type, the ustar or the old format, a
/// name or number in another form. So what is accepted is read the same by both.
fn plain_header(block: &[u8; BLOCK]) -> std::io::Result<Member> {
    if block[257..265] != *GNU_MAGIC {
        return Err(bad_header("the magic is not `ustar  \\0`"));
    }
    let kind = match block[156] {
        b'0' => Kind::File,
        b'5' => Kind::Directory,
        other => {
            return Err(bad_header(format!(
                "the type is {:?}, not a regular file or a directory",
                char::from(other)
            )));
        }
    };
    let name = until_nul(&block[0..100]);
    if name.is_empty() || !is_zero(&block[name.len()..100]) {
        return Err(bad_header("the name is empty or is followed by data"));
    }
    let mode = octal_field(block, 100..108, "mode")?;
    octal_field(block, 108..116, "uid")?;
    octal_field(block, 116..124, "gid")?;
    let size = octal_field(block, 124..136, "size")?;
    octal_field(block, 136..148, "mtime")?;
    let stored = octal_field(block, 148..156, "checksum")?;
    let sum: u64 = block
        .iter()
        .enumerate()
        .map(|(at, byte)| {
            if (148..156).contains(&at) {
                32
            } else {
                u64::from(*byte)
            }
        })
        .sum();
    if stored != sum {
        return Err(bad_header("the checksum is not the sum of the header"));
    }
    if !is_zero(&block[157..257]) || !is_zero(&block[265..329]) || !is_zero(&block[345..]) {
        return Err(bad_header(
            "the link name, a user or group name, the prefix or what follows it is not empty",
        ));
    }
    if !is_zero_number(&block[329..337]) || !is_zero_number(&block[337..345]) {
        return Err(bad_header("a device number is not zero"));
    }
    if kind == Kind::Directory && size != 0 {
        return Err(bad_header(format!("a directory states a size of {size}")));
    }
    Ok(Member {
        name: utf8_member_name(name)?,
        kind,
        size,
        mode: u32::try_from(mode).map_err(|_| bad_header("the mode is out of range"))?,
    })
}

/// Read one block, and say whether there was one: `false` at the end of the
/// stream, and an error if it ends inside a block.
fn read_block(stream: &mut impl std::io::Read, block: &mut [u8; BLOCK]) -> std::io::Result<bool> {
    let mut filled = 0;
    while filled < BLOCK {
        let read = stream.read(&mut block[filled..])?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    match filled {
        0 => Ok(false),
        BLOCK => Ok(true),
        _ => Err(bad_header("the archive ends inside a header")),
    }
}

/// Every member of a `.tar.gz`, in archive order.
///
/// The stream is read through every gzip member, as Python's gzip reader reads it:
/// a tar stream split across members at an entry boundary is one archive. The
/// blocks are read here and not by the `tar` crate: a header is checked whole by
/// [`plain_header`], and an entry's data is skipped by the size that check read.
/// The first block of zeros ends the archive, as it does for `tarfile`.
fn read_tar_members(archive: &Path) -> std::io::Result<Vec<Member>> {
    use std::io::Read;

    let mut stream = MultiGzDecoder::new(File::open(archive)?);
    let mut members = Vec::new();
    let mut block = [0_u8; BLOCK];
    while read_block(&mut stream, &mut block)? && !is_zero(&block) {
        let member = plain_header(&block)?;
        // The size is at most eleven octal digits, so it cannot overflow.
        let padded = member.size.div_ceil(BLOCK_U64) * BLOCK_U64;
        let skipped = std::io::copy(&mut (&mut stream).take(padded), &mut std::io::sink())?;
        if skipped != padded {
            return Err(bad_header("the archive ends inside an entry's data"));
        }
        members.push(member);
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
fn bundle_files(members: &[Member], archive_name: &str) -> Result<BTreeMap<String, FileFacts>> {
    let mut all_paths = BTreeSet::new();
    let mut files: BTreeMap<String, FileFacts> = BTreeMap::new();
    for member in members {
        let normalized = normalized_archive_name(&member.name)?;
        if !all_paths.insert(normalized.clone()) {
            bail!("{archive_name} contains duplicate path: {normalized}");
        }
        if member.kind == Kind::Special {
            bail!("{archive_name} contains unsupported symlink entry: {normalized}");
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
    required: &[String],
    executables: &[String],
) -> Result<()> {
    for required_file in required {
        let Some(facts) = bundle.get(required_file) else {
            bail!("{archive_name} is missing {required_file}");
        };
        if facts.size == 0 {
            bail!("{archive_name} contains empty required file {required_file}");
        }
    }
    for executable in executables {
        let Some(facts) = bundle.get(executable) else {
            continue;
        };
        if facts.mode & 0o111 == 0 {
            bail!("{archive_name} required executable is not executable: {executable}");
        }
    }
    Ok(())
}

fn validate_tar(archive: &Path, binaries: &[String]) -> Result<Vec<String>> {
    let name = archive_file_name(archive);
    let (required, executables) = required_for_archive(&name, binaries)?;
    let members = read_tar_members(archive)
        .map_err(|error| anyhow!("failed to read tar archive {name}: {error}"))?;
    let bundle = bundle_files(&members, &name)?;
    check_required(&bundle, &name, &required, &executables)?;
    Ok(vec![format!("bundle contents ok: {name}")])
}

fn validate_zip(archive: &Path, binaries: &[String]) -> Result<Vec<String>> {
    let name = archive_file_name(archive);
    let (required, _) = required_for_archive(&name, binaries)?;
    let read = read_zip_members(archive)
        .map_err(|error| anyhow!("failed to read zip archive {name}: {error}"))?;
    if read.repeats_a_name {
        bail!(
            "{name} contains duplicate path: its central directory lists one name more than once"
        );
    }
    let bundle = bundle_files(&read.members, &name)?;
    check_required(&bundle, &name, &required, &[])?;
    Ok(vec![format!("bundle contents ok: {name}")])
}

/// Check what is inside `archive`, by its extension: a bundle holding `binaries`.
pub(crate) fn validate_archive_contents(
    archive: &Path,
    binaries: &[String],
) -> Result<Vec<String>> {
    let name = archive_file_name(archive);
    if name.to_lowercase().ends_with(".tar.gz") {
        validate_tar(archive, binaries)
    } else if is_zip_name(&name) {
        validate_zip(archive, binaries)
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

    use super::{linux_executables, required_files};
    use crate::package::default_binaries;

    /// The files a Linux bundle of the default binaries must carry.
    pub(crate) fn linux_required() -> Vec<String> {
        required_files(false, &default_binaries())
    }

    /// The files a Windows bundle of the default binaries must carry.
    pub(crate) fn windows_required() -> Vec<String> {
        required_files(true, &default_binaries())
    }

    /// The Linux files of a default bundle that must have an execute bit.
    pub(crate) fn default_linux_executables() -> Vec<String> {
        linux_executables(&default_binaries())
    }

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

    /// A GNU header with the owner and time written as octal digits, as the `tar`
    /// crate writes them for a real file; `Header::new_gnu` leaves those fields empty.
    fn package_header() -> Header {
        let mut header = Header::new_gnu();
        header.set_uid(1000);
        header.set_gid(1000);
        header.set_mtime(1_531_005_533);
        header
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
        let mut header = package_header();
        header.set_size(data.len() as u64);
        header.set_mode(if executable { 0o755 } else { 0o644 });
        header.set_entry_type(EntryType::Regular);
        builder
            .append_data(&mut header, path, data)
            .expect("append file");
    }

    pub(crate) fn add_tar_directory(builder: &mut TarBuilder, path: &str) {
        let mut header = package_header();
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
        let mut header = package_header();
        header.set_size(1);
        header.set_mode(0o644);
        header.set_entry_type(EntryType::Regular);
        let bytes = raw_name.as_bytes();
        let slot = &mut header.as_old_mut().name;
        slot[..bytes.len()].copy_from_slice(bytes);
        header.set_cksum();
        builder.append(&header, &b"x"[..]).expect("append raw name");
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
        let mut header = package_header();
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
        create_test_tar_for(path, root, &default_binaries());
    }

    /// A Linux bundle of `binaries`: the directory entry and every required file.
    pub(crate) fn create_test_tar_for(path: &Path, root: &str, binaries: &[String]) {
        let executables = linux_executables(binaries);
        let mut builder = new_tar(path);
        add_tar_directory(&mut builder, root);
        for required in &required_files(false, binaries) {
            add_tar_file(&mut builder, root, required, executables.contains(required));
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
        create_test_zip_for(path, root, &default_binaries());
    }

    /// A Windows bundle of `binaries`: the directory entry and every required file.
    pub(crate) fn create_test_zip_for(path: &Path, root: &str, binaries: &[String]) {
        let mut writer = new_zip(path);
        writer
            .add_directory(format!("{root}/"), SimpleFileOptions::default())
            .expect("add directory");
        for required in &required_files(true, binaries) {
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

    /// A header as `cargo xtask package` writes one: a GNU header, every number as
    /// octal digits and a NUL, the rest empty, and a checksum that is the unsigned sum.
    pub(crate) fn plain_block(name: &[u8], typeflag: u8, size: u64, mode: u32) -> [u8; 512] {
        let mut block = [0_u8; 512];
        block[..name.len()].copy_from_slice(name);
        block[100..108].copy_from_slice(format!("{mode:07o}\0").as_bytes());
        block[108..116].copy_from_slice(b"0001750\0");
        block[116..124].copy_from_slice(b"0001750\0");
        block[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
        block[136..148].copy_from_slice(b"15310055333\0");
        block[156] = typeflag;
        block[257..265].copy_from_slice(b"ustar  \0");
        block[329..337].copy_from_slice(b"0000000\0");
        block[337..345].copy_from_slice(b"0000000\0");
        with_checksum(&mut block);
        block
    }

    /// Write the checksum field: the unsigned sum of the header with that field read as
    /// spaces, as seven octal digits and a NUL.
    pub(crate) fn with_checksum(block: &mut [u8; 512]) {
        block[148..156].copy_from_slice(b"        ");
        let sum: u32 = block.iter().map(|byte| u32::from(*byte)).sum();
        block[148..156].copy_from_slice(format!("{sum:07o}\0").as_bytes());
    }

    /// A header followed by `data` padded to a whole block, as bytes.
    pub(crate) fn entry_bytes(block: &[u8; 512], data: &[u8]) -> Vec<u8> {
        let mut bytes = block.to_vec();
        bytes.extend_from_slice(data);
        bytes.resize(512 + data.len().div_ceil(512) * 512, 0);
        bytes
    }

    /// A `.tar.gz` at `path` holding `parts` one after the other, then the two blocks of
    /// zeros that end an archive.
    pub(crate) fn write_tar_gz(path: &Path, parts: &[Vec<u8>]) {
        let mut encoder =
            GzEncoder::new(File::create(path).expect("create"), Compression::default());
        for part in parts {
            encoder.write_all(part).expect("write part");
        }
        encoder.write_all(&[0_u8; 1024]).expect("write the end");
        encoder.finish().expect("finish gzip");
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
        RawZipRecord, add_tar_data, add_tar_directory, add_tar_file, add_tar_garbage_block,
        add_tar_raw_name, add_tar_special, add_zip_file, create_test_tar, create_test_tar_for,
        create_test_zip, create_test_zip_for, default_linux_executables, entry_bytes, finish_tar,
        linux_required, new_tar, new_zip, plain_block, raw_zip, raw_zip_records, windows_required,
        with_checksum, write_tar_gz,
    };
    use super::*;
    use crate::package::default_binaries;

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
            validate_archive_contents(archive, &default_binaries())
                .expect_err("the archive is rejected")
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
            validate_archive_contents(&linux, &default_binaries()).unwrap(),
            ["bundle contents ok: rocm-cli-test-linux-amd64.tar.gz"]
        );
        assert_eq!(
            validate_archive_contents(&windows, &default_binaries()).unwrap(),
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

    /// The binaries a bundle must hold are an input, not a fixed pair: a bundle of
    /// one other binary passes for that list on both platforms, and is refused for
    /// the default list for want of `bin/rocm`.
    #[test]
    fn the_binaries_a_bundle_must_hold_are_an_input() {
        let dir = tempfile::tempdir().expect("scratch");
        let dash = vec!["rocm-dash".to_owned()];
        let both = vec!["rocm-dash".to_owned(), "rocm".to_owned()];

        let linux = dir.path().join("rocm-dash-test-linux-amd64.tar.gz");
        create_test_tar_for(&linux, "rocm-dash-test-linux-amd64", &dash);
        assert_eq!(
            validate_archive_contents(&linux, &dash).unwrap(),
            ["bundle contents ok: rocm-dash-test-linux-amd64.tar.gz"]
        );
        let windows = dir.path().join("rocm-dash-test-windows-amd64.zip");
        create_test_zip_for(&windows, "rocm-dash-test-windows-amd64", &dash);
        assert_eq!(
            validate_archive_contents(&windows, &dash).unwrap(),
            ["bundle contents ok: rocm-dash-test-windows-amd64.zip"]
        );

        // Asked for the default pair, the same bundles lack `bin/rocm`.
        assert!(message(&linux).contains("is missing bin/rocm"));
        assert!(message(&windows).contains("is missing bin/rocm.exe"));
        // And asked for a binary they do not hold, they are refused.
        for archive in [&linux, &windows] {
            let text = format!(
                "{:#}",
                validate_archive_contents(archive, &both).expect_err("rocm is missing")
            );
            assert!(text.contains("is missing bin/rocm"), "{text}");
        }
    }

    /// A binary of the list that has no execute bit in a Linux bundle is refused, as
    /// `rocm` and `rocmd` are.
    #[test]
    fn a_listed_binary_without_an_execute_bit_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let dash = vec!["rocm-dash".to_owned()];
        let archive = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in &required_files(false, &dash) {
                add_tar_file(builder, "root", required, required != "bin/rocm-dash");
            }
        });
        let text = format!(
            "{:#}",
            validate_archive_contents(&archive, &dash).expect_err("not executable")
        );
        assert!(
            text.contains("required executable is not executable: bin/rocm-dash"),
            "{text}"
        );
    }

    #[test]
    fn a_missing_or_empty_required_file_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let missing = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in linux_required()
                .iter()
                .filter(|name| **name != "LICENSE.TXT")
            {
                add_tar_file(builder, "root", required, true);
            }
        });
        assert!(message(&missing).contains("is missing LICENSE.TXT"));

        let empty = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in &linux_required() {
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
        for required in windows_required()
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
        for victim in &default_linux_executables() {
            let archive = tar_in(dir.path(), |builder| {
                add_tar_directory(builder, "root");
                for required in &linux_required() {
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
            let text = message(&special);
            assert!(text.contains("the type is"), "{label}: {text}");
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
        windows_required()
            .iter()
            .map(|required| format!("root/{required}"))
            .collect()
    }

    #[test]
    fn a_file_named_exactly_dot_zip_is_read_as_a_zip() {
        assert!(is_zip_name(".zip"));
        assert!(is_zip_name("A.ZIP"));
        assert!(!is_zip_name("zip"));
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join(".zip");
        fs::write(&path, b"not a zip").expect("write");
        let text = message(&path);
        assert!(!text.contains("unsupported archive extension"), "{text}");
    }

    #[test]
    fn a_zip_entry_that_escapes_the_archive_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-windows-amd64.zip");
        let names = windows_names();
        fs::write(&path, raw_zip(&windows_records(&names, &[]))).expect("write");
        validate_archive_contents(&path, &default_binaries()).expect("the control bundle passes");
        for (name, needle) in [
            ("root/../../escape", "unsafe path entry"),
            ("../escape", "unsafe path entry"),
            ("/abs", "absolute path entry"),
        ] {
            fs::write(&path, raw_zip(&windows_records(&names, &[name]))).expect("write");
            let text = message(&path);
            assert!(text.contains(needle), "{name:?}: {text}");
        }
    }

    #[test]
    fn a_zip_with_two_records_of_one_name_is_rejected() {
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-windows-amd64.zip");
        let names = windows_names();

        // The control: the same records without the repeat are a valid bundle, so
        // what fails below is the repeated name and nothing else.
        fs::write(&path, raw_zip(&windows_records(&names, &[]))).expect("write");
        validate_archive_contents(&path, &default_binaries()).expect("the control bundle passes");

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
            for required in &linux_required() {
                add_tar_file(
                    builder,
                    "root",
                    required,
                    default_linux_executables().contains(required),
                );
            }
        });
        split_into_two_gzip_members(&split_bundle, 3);
        validate_archive_contents(&split_bundle, &default_binaries())
            .expect("both members are read");

        // A complete bundle in the first member and an unsafe entry in the second.
        // Reading only the first member passed it.
        let hidden_entry = tar_in(dir.path(), |builder| {
            add_tar_directory(builder, "root");
            for required in &linux_required() {
                add_tar_file(
                    builder,
                    "root",
                    required,
                    default_linux_executables().contains(required),
                );
            }
            add_tar_raw_name(builder, "/etc/evil");
        });
        split_into_two_gzip_members(&hidden_entry, 1 + linux_required().len());
        let text = message(&hidden_entry);
        assert!(
            text.contains("archive contains an absolute path entry: \"/etc/evil\""),
            "{text}"
        );
    }

    /// One entry of a zip a test writes: the name's bytes, the general purpose flags
    /// and the central directory's extra field.
    type ZipEntry = (Vec<u8>, u16, Vec<u8>);

    /// The Windows bundle's required files that `keep` accepts, under `root`.
    fn windows_entries(root: &[u8], keep: impl Fn(&str) -> bool) -> Vec<ZipEntry> {
        windows_required()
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
                    validate_archive_contents(&path, &default_binaries())
                        .unwrap_or_else(|error| panic!("{label}: {error:#}"));
                }
                Some(needle) => {
                    let text = message(&path);
                    assert!(text.contains(needle), "{label}: {text}");
                }
            }
        }
    }

    /// What a test changes in a header: bytes written at an offset.
    type Edits = Vec<(usize, &'static [u8])>;

    fn edit(at: usize, bytes: &'static [u8]) -> (usize, &'static [u8]) {
        (at, bytes)
    }

    /// The name field emptied, then `name` written into it.
    fn rename(name: &'static [u8]) -> Edits {
        vec![edit(0, &[0; 100]), edit(0, name)]
    }

    /// The bundle as raw blocks: the directory, and every required file holding `x\n`,
    /// with the header of `replace` (a bundle path, or `""` for the directory) changed
    /// by `edits`, and the checksum written again if `refix`.
    fn bundle_parts(
        root: &[u8],
        replace: &str,
        edits: &[(usize, &[u8])],
        refix: bool,
    ) -> Vec<Vec<u8>> {
        let change = |block: &mut [u8; 512]| {
            for (at, bytes) in edits {
                block[*at..*at + bytes.len()].copy_from_slice(bytes);
            }
            if refix {
                with_checksum(block);
            }
        };
        let mut dir_block = plain_block(root, b'5', 0, 0o40755);
        if replace.is_empty() {
            change(&mut dir_block);
        }
        let mut parts = vec![entry_bytes(&dir_block, b"")];
        for relative in &linux_required() {
            let mode = if default_linux_executables().contains(relative) {
                0o100_755
            } else {
                0o100_644
            };
            let name = [root, b"/", relative.as_bytes()].concat();
            let mut block = plain_block(&name, b'0', 2, mode);
            if *relative == replace {
                change(&mut block);
            }
            parts.push(entry_bytes(&block, b"x\n"));
        }
        parts
    }

    /// One way a header can differ from what `cargo xtask package` writes: the header
    /// that is changed (`""` is the directory's), what the change is, the edits, whether
    /// the checksum is written again, and the text the refusal holds.
    type Mutation = (&'static str, &'static str, Edits, bool, &'static str);

    #[test]
    fn a_header_that_package_does_not_write_is_refused() {
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-linux-amd64.tar.gz");
        let size = |what: &'static str, field: &'static [u8]| -> Mutation {
            (
                "bin/rocm",
                what,
                vec![edit(124, field)],
                true,
                "size field is not octal",
            )
        };
        let kind = |what: &'static str, typeflag: &'static [u8]| -> Mutation {
            (
                "bin/rocm",
                what,
                vec![edit(156, typeflag)],
                true,
                "the type is",
            )
        };
        let field =
            |what: &'static str,
             at: usize,
             bytes: &'static [u8],
             needle: &'static str|
             -> Mutation { ("bin/rocm", what, vec![edit(at, bytes)], true, needle) };
        let rows: Vec<Mutation> = vec![
            // The finding: a binary size of 2^64 + 1, which the `tar` crate reads as 1.
            size(
                "a binary size of 2^64 + 1 holding one byte",
                b"\x80\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x01",
            ),
            size("a small binary size", b"\x80\0\0\0\0\0\0\0\0\0\0\x02"),
            size("a negative binary size", &[0xff; 12]),
            size("a size with a sign", b"+0000000002\0"),
            size("a size padded with spaces", b"         2 \0"),
            size("a size with a 0o prefix", b"0o000000002\0"),
            size("a size with an underscore", b"0000000_002\0"),
            size("a size with no NUL", b"000000000002"),
            size("a size of nothing", &[0; 12]),
            field(
                "a mode with a sign",
                100,
                b"+000755\0",
                "mode field is not octal",
            ),
            field(
                "a uid that is not octal",
                108,
                b"000175a\0",
                "uid field is not octal",
            ),
            field(
                "a gid with no NUL",
                116,
                b"00017500",
                "gid field is not octal",
            ),
            field(
                "an mtime with a space",
                136,
                b"1531005533 \0",
                "mtime field is not octal",
            ),
            (
                "bin/rocm",
                "a checksum of six digits, a NUL and a space",
                vec![edit(148, b"001364\0 ")],
                false,
                "checksum field is not octal",
            ),
            kind("a regular file of NUL type", &[0]),
            kind("a hard link", b"1"),
            kind("a symbolic link", b"2"),
            kind("a character device", b"3"),
            kind("a block device", b"4"),
            kind("a fifo", b"6"),
            kind("a contiguous file", b"7"),
            kind("a GNU long name", b"L"),
            kind("a GNU long link", b"K"),
            kind("a pax local header", b"x"),
            kind("a pax global header", b"g"),
            kind("a Solaris pax header", b"X"),
            kind("a sparse entry", b"S"),
            kind("a type of another letter", b"D"),
            field(
                "ustar magic and version",
                257,
                b"ustar\x0000",
                "the magic is not",
            ),
            field(
                "no magic, as in the old format",
                257,
                &[0; 8],
                "the magic is not",
            ),
            field(
                "GNU magic that does not end in a NUL",
                257,
                b"ustar   ",
                "the magic is not",
            ),
            (
                "bin/rocm",
                "a name that is not UTF-8",
                rename(b"root/bin/ro\xffcm"),
                true,
                "is not valid UTF-8",
            ),
            field(
                "data after the name's NUL",
                40,
                b"junk",
                "the name is empty or is followed by data",
            ),
            (
                "bin/rocm",
                "an empty name",
                rename(b""),
                true,
                "the name is empty or is followed by data",
            ),
            field("a link name", 157, b"target", "not empty"),
            field("a user name", 265, b"root", "not empty"),
            field("a group name", 297, b"root", "not empty"),
            field("a ustar prefix", 345, b"/etc", "not empty"),
            field("something at the end of the header", 511, b"x", "not empty"),
            field(
                "a device number",
                329,
                b"0000001\0",
                "a device number is not zero",
            ),
            // The checksum is the sum of the header, so a field changed without it is refused.
            (
                "bin/rocm",
                "a stale checksum",
                vec![edit(108, b"0001751\0")],
                false,
                "the checksum is not the sum",
            ),
            (
                "",
                "a directory that states a size",
                vec![edit(124, b"00000000002\0")],
                true,
                "a directory states a size",
            ),
        ];
        for (replace, label, edits, refix, needle) in rows {
            write_tar_gz(&path, &bundle_parts(b"root", replace, &edits, refix));
            let text = format!(
                "{:#}",
                validate_archive_contents(&path, &default_binaries())
                    .expect_err(&format!("{label}: the archive is rejected"))
            );
            assert!(text.contains(needle), "{label}: {text}");
            assert!(
                text.contains("a tar header that `cargo xtask package` does not write"),
                "{label}: {text}"
            );
        }
        // Unchanged, the same blocks are a valid bundle.
        write_tar_gz(&path, &bundle_parts(b"root", "bin/rocm", &[], false));
        validate_archive_contents(&path, &default_binaries())
            .expect("the unchanged blocks are a bundle");
    }

    #[test]
    fn an_archive_that_ends_inside_a_header_or_an_entry_is_refused() {
        // `tarfile` reads a short entry as a truncated archive, so a gate that skipped
        // the missing data would pass a bundle whose last file is not there.
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-linux-amd64.tar.gz");
        let mut parts = bundle_parts(b"root", "", &[], false);
        let mut cut = plain_block(b"root/long", b'0', 5000, 0o100_644).to_vec();
        cut.extend_from_slice(&[b'x'; 512]);
        parts.push(cut);
        write_tar_gz(&path, &parts);
        let text = message(&path);
        assert!(
            text.contains("the archive ends inside an entry's data"),
            "{text}"
        );
        // The end of the stream inside a header block.
        let mut parts = bundle_parts(b"root", "", &[], false);
        parts.push(plain_block(b"root/short", b'0', 0, 0o100_644)[..300].to_vec());
        let mut encoder =
            GzEncoder::new(File::create(&path).expect("create"), Compression::default());
        for part in &parts {
            encoder.write_all(part).expect("write part");
        }
        encoder.finish().expect("finish gzip");
        let text = message(&path);
        assert!(text.contains("the archive ends inside a header"), "{text}");
    }

    #[test]
    fn the_shapes_that_package_writes_are_accepted() {
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-linux-amd64.tar.gz");
        // The device numbers are zero digits where `set_metadata` writes them and empty
        // where `Header::new_gnu` leaves them; a name may fill the whole field.
        for device in [&[0_u8; 16][..], b"0000000\x000000000\0"] {
            let parts = bundle_parts(b"root", "README.md", &[(329, device)], true);
            write_tar_gz(&path, &parts);
            validate_archive_contents(&path, &default_binaries()).expect("zero device numbers");
        }
        let long = [b"root/".as_slice(), &[b'a'; 95]].concat();
        let mut parts = bundle_parts(b"root", "", &[], false);
        parts.push(entry_bytes(&plain_block(&long, b'0', 2, 0o100_644), b"x\n"));
        write_tar_gz(&path, &parts);
        validate_archive_contents(&path, &default_binaries()).expect("a name that fills the field");
    }

    #[test]
    fn two_roots_that_differ_in_a_byte_that_is_not_utf_8_are_refused() {
        // `tarfile` keeps `r\xff` and `r\xfe` apart, and a lossy copy of both is one
        // directory: a bundle that exists in neither passed.
        let dir = tempfile::tempdir().expect("scratch");
        let path = dir.path().join("rocm-cli-test-linux-amd64.tar.gz");
        let mut parts = Vec::new();
        for (index, relative) in linux_required().iter().enumerate() {
            let root: &[u8] = if index == 0 { b"r\xff" } else { b"r\xfe" };
            let name = [root, b"/", relative.as_bytes()].concat();
            parts.push(entry_bytes(&plain_block(&name, b'0', 2, 0o100_755), b"x\n"));
        }
        write_tar_gz(&path, &parts);
        let text = message(&path);
        assert!(text.contains("is not valid UTF-8"), "{text}");
    }

    #[test]
    fn an_archive_built_by_the_package_code_passes_header_by_header() {
        // The `tar` crate's `Builder`, driven by `targz_bundle`, which `cargo xtask
        // package` runs for a Linux release, writes the headers this reader accepts and
        // nothing else: every one of them is read here, files and directories, with the
        // modes and times of real files. It runs on every host, the tar being built
        // through a seam that does not pick the format by host (`package.rs`).
        let dir = tempfile::tempdir().expect("scratch");
        let archive = crate::package::tar_bundle_from_package_code(
            dir.path(),
            "rocm-cli-v1.2.3-linux-amd64",
            &default_binaries(),
        );
        let members = read_tar_members(&archive).expect("every header is one package writes");
        let names: Vec<&str> = members.iter().map(|member| member.name.as_str()).collect();
        for expected in [
            "rocm-cli-v1.2.3-linux-amd64/",
            "rocm-cli-v1.2.3-linux-amd64/bin/rocm",
            "rocm-cli-v1.2.3-linux-amd64/install.sh",
        ] {
            assert!(names.contains(&expected), "{expected} in {names:?}");
        }
        assert!(members.iter().all(|member| member.kind != Kind::Special));
        if cfg!(unix) {
            validate_archive_contents(&archive, &default_binaries()).expect("the bundle passes");
        } else {
            // A Windows file has no execute bit, so the tar the seam writes there is
            // refused for that alone: every file is present and every header is read.
            let text = message(&archive);
            assert!(
                text.contains("required executable is not executable"),
                "{text}"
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
                for required in &linux_required() {
                    add_tar_file(
                        builder,
                        "root",
                        required,
                        default_linux_executables().contains(required),
                    );
                }
                if garbage {
                    add_tar_garbage_block(builder);
                }
            })
        };
        validate_archive_contents(&build(false), &default_binaries())
            .expect("the control bundle passes");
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
