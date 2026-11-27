// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The archive step of `cargo xtask package`, written so its output depends
//! only on the staged files' names and contents, one timestamp, and the locked
//! versions of the compression crates.
//!
//! Nothing about the machine or the moment of packaging reaches the archive:
//!
//! * entries are listed in byte order of their path (`bundle_entries`), not in
//!   the order the filesystem returns them;
//! * every entry carries the same modification time, the `epoch` the caller
//!   passes in (see `resolve_epoch` in the parent module for where it comes
//!   from), not the staged file's mtime, which is the time it was copied;
//! * file modes come from `entry_mode`, which looks only at the entry's path,
//!   so a checkout's umask or a missing `chmod +x` does not change them;
//! * tar entries record uid and gid 0 with empty owner and group names;
//! * the gzip header records no modification time and the "unknown" OS byte.
//!
//! Both writers are compiled on every platform, not only on the one that ships
//! each format, so the tar and zip paths are type-checked, linted and
//! unit-tested on Linux and on Windows alike.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// Mode of a directory entry and of an executable file.
pub(super) const EXECUTABLE_MODE: u32 = 0o755;
/// Mode of every other file.
pub(super) const DATA_MODE: u32 = 0o644;

/// Top-level bundle files that are executed directly, besides everything under
/// `bin/`. Lists both installers so the policy is the same on every host.
pub(super) const EXECUTABLE_TOP_LEVEL_FILES: &[&str] = &["install.sh", "install.ps1"];

/// One archive entry: its `/`-separated name inside the archive, what it is,
/// and the mode to record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ArchiveEntry {
    pub(super) name: String,
    pub(super) kind: EntryKind,
    pub(super) mode: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum EntryKind {
    Directory,
    /// A regular file, read from this path when the archive is written.
    File(PathBuf),
}

/// The mode recorded for the entry at `relative` (the path inside the bundle
/// directory, `/`-separated, without the `<dist>/` prefix).
pub(super) fn entry_mode(relative: &str, is_dir: bool) -> u32 {
    if is_dir || relative.starts_with("bin/") || EXECUTABLE_TOP_LEVEL_FILES.contains(&relative) {
        EXECUTABLE_MODE
    } else {
        DATA_MODE
    }
}

/// List the staged `bundle_dir` as archive entries named `<dist_name>/...`, in
/// byte order of the name, so a parent directory always precedes its contents.
///
/// With `include_directories`, the bundle directory itself and every
/// subdirectory get an entry of their own (the tar layout); without it, only
/// regular files are listed (the zip layout). Anything that is neither a
/// regular file nor a directory, a symlink included, is refused: staging only
/// ever copies regular files.
pub(super) fn bundle_entries(
    bundle_dir: &Path,
    dist_name: &str,
    include_directories: bool,
) -> Result<Vec<ArchiveEntry>> {
    let mut entries = Vec::new();
    if include_directories {
        entries.push(ArchiveEntry {
            name: dist_name.to_owned(),
            kind: EntryKind::Directory,
            mode: EXECUTABLE_MODE,
        });
    }
    collect(bundle_dir, "", dist_name, include_directories, &mut entries)?;
    entries.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    Ok(entries)
}

fn collect(
    dir: &Path,
    relative_dir: &str,
    dist_name: &str,
    include_directories: bool,
    out: &mut Vec<ArchiveEntry>,
) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("failed to read {}", dir.display()))? {
        let entry =
            entry.with_context(|| format!("failed to read an entry in {}", dir.display()))?;
        let path = entry.path();
        let file_name = entry.file_name();
        let Some(file_name) = file_name.to_str() else {
            bail!(
                "refusing a bundle path that is not UTF-8: {}",
                path.display()
            );
        };
        let relative = if relative_dir.is_empty() {
            file_name.to_owned()
        } else {
            format!("{relative_dir}/{file_name}")
        };
        let file_type = entry
            .file_type()
            .with_context(|| format!("failed to stat {}", path.display()))?;
        if file_type.is_dir() {
            if include_directories {
                out.push(ArchiveEntry {
                    name: format!("{dist_name}/{relative}"),
                    kind: EntryKind::Directory,
                    mode: entry_mode(&relative, true),
                });
            }
            collect(&path, &relative, dist_name, include_directories, out)?;
        } else if file_type.is_file() {
            out.push(ArchiveEntry {
                name: format!("{dist_name}/{relative}"),
                mode: entry_mode(&relative, false),
                kind: EntryKind::File(path),
            });
        } else {
            bail!(
                "refusing to archive {}: not a regular file or directory",
                path.display()
            );
        }
    }
    Ok(())
}

/// Write `entries` as a gzip-compressed tar stream to `out`, every entry
/// stamped with `epoch` (seconds since the Unix epoch).
pub(super) fn write_targz<W: std::io::Write>(
    entries: &[ArchiveEntry],
    epoch: u64,
    out: W,
) -> Result<()> {
    use flate2::{Compression, GzBuilder};
    use tar::{EntryType, Header};

    // mtime 0 means "no timestamp" in gzip; 255 is the "unknown" OS byte.
    let encoder = GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(out, Compression::default());
    let mut builder = tar::Builder::new(encoder);
    for entry in entries {
        let mut header = Header::new_gnu();
        header.set_mode(entry.mode);
        header.set_mtime(epoch);
        header.set_uid(0);
        header.set_gid(0);
        header
            .set_username("")
            .context("failed to clear the tar owner name")?;
        header
            .set_groupname("")
            .context("failed to clear the tar group name")?;
        match &entry.kind {
            EntryKind::Directory => {
                header.set_entry_type(EntryType::Directory);
                header.set_size(0);
                // A trailing `/` marks a directory name, as GNU tar writes it.
                builder
                    .append_data(&mut header, format!("{}/", entry.name), std::io::empty())
                    .with_context(|| format!("failed to add {} to the tar archive", entry.name))?;
            }
            EntryKind::File(source) => {
                let file = fs::File::open(source)
                    .with_context(|| format!("failed to open {}", source.display()))?;
                let size = file
                    .metadata()
                    .with_context(|| format!("failed to stat {}", source.display()))?
                    .len();
                header.set_entry_type(EntryType::Regular);
                header.set_size(size);
                builder
                    .append_data(&mut header, &entry.name, file)
                    .with_context(|| format!("failed to add {} to the tar archive", entry.name))?;
            }
        }
    }
    let encoder = builder
        .into_inner()
        .context("failed to finalize the tar archive")?;
    let mut out = encoder.finish().context("failed to finish gzip stream")?;
    out.flush().context("failed to flush the tar.gz archive")?;
    Ok(())
}

/// The zip (MS-DOS) date and time for `epoch`, read as UTC: `(year, month,
/// day, hour, minute, second)`. The format cannot hold a date before
/// 1980-01-01, so an earlier `epoch` gives that date; a date after 2107 is an
/// error.
pub(super) fn zip_date_time(epoch: u64) -> Result<(u16, u8, u8, u8, u8, u8)> {
    use chrono::{Datelike, Timelike};

    const ZIP_MIN: (u16, u8, u8, u8, u8, u8) = (1980, 1, 1, 0, 0, 0);
    let seconds = i64::try_from(epoch).context("archive timestamp is out of range")?;
    let time = chrono::DateTime::from_timestamp(seconds, 0)
        .context("archive timestamp is out of range")?;
    if time.year() < 1980 {
        return Ok(ZIP_MIN);
    }
    let year = u16::try_from(time.year()).context("archive timestamp is out of range")?;
    if year > 2107 {
        bail!("archive timestamp {epoch} is after 2107, which a zip archive cannot record");
    }
    // chrono keeps each component in its calendar range, so this never fails.
    let narrow = |value: u32| u8::try_from(value).context("calendar component out of range");
    Ok((
        year,
        narrow(time.month())?,
        narrow(time.day())?,
        narrow(time.hour())?,
        narrow(time.minute())?,
        narrow(time.second())?,
    ))
}

/// Write `entries` as a deflate-compressed zip archive to `out`, every entry
/// stamped with `epoch` (seconds since the Unix epoch, recorded as UTC).
/// Directory entries are skipped: the zip layout lists files only.
pub(super) fn write_zip<W: std::io::Write + std::io::Seek>(
    entries: &[ArchiveEntry],
    epoch: u64,
    out: W,
) -> Result<()> {
    use std::io::Write;
    use zip::DateTime;
    use zip::write::SimpleFileOptions;

    let (year, month, day, hour, minute, second) = zip_date_time(epoch)?;
    let modified = DateTime::from_date_and_time(year, month, day, hour, minute, second)
        .with_context(|| format!("archive timestamp {epoch} is not a valid zip date"))?;
    let mut writer = zip::ZipWriter::new(out);
    for entry in entries {
        let EntryKind::File(source) = &entry.kind else {
            continue;
        };
        let options = SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .last_modified_time(modified)
            .unix_permissions(entry.mode)
            // Without this the zip crate marks every entry as made on the
            // host it runs on, and on Windows that is MS-DOS: readers then
            // ignore the Unix mode stored above (the zip crate's own
            // `unix_mode()` reports 0o664 for any such file), and the same
            // inputs give different bytes on Windows and Linux.
            .system(zip::System::Unix);
        writer
            .start_file(entry.name.as_str(), options)
            .with_context(|| format!("failed to add {} to the zip archive", entry.name))?;
        let bytes =
            fs::read(source).with_context(|| format!("failed to read {}", source.display()))?;
        writer
            .write_all(&bytes)
            .with_context(|| format!("failed to write {} into the zip archive", entry.name))?;
    }
    let mut out = writer
        .finish()
        .context("failed to finalize the zip archive")?;
    out.flush().context("failed to flush the zip archive")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read};
    use std::time::{Duration, SystemTime};

    use super::*;

    const DIST: &str = "rocm-cli-test-amd64";
    /// 2023-11-14 22:13:20 UTC.
    const EPOCH: u64 = 1_700_000_000;

    /// The files of a staged bundle and their contents.
    const FILES: &[(&str, &str)] = &[
        ("bin/rocm", "rocm-bytes"),
        ("bin/rocmd", "rocmd-bytes"),
        ("README.md", "readme"),
        ("LICENSE.TXT", "license"),
        ("install.sh", "#!/bin/sh"),
    ];

    /// Stage [`FILES`] under `<root>/<DIST>`, every file with mtime `mtime`,
    /// created in reverse order when `reverse`; with `odd_modes` (Unix only),
    /// with on-disk modes unlike the ones the archive must record.
    fn stage(root: &Path, mtime: SystemTime, reverse: bool, odd_modes: bool) -> PathBuf {
        let bundle = root.join(DIST);
        fs::create_dir_all(bundle.join("bin")).expect("bundle bin");
        let mut files: Vec<_> = FILES.to_vec();
        if reverse {
            files.reverse();
        }
        for (name, contents) in files {
            let path = bundle.join(name);
            fs::write(&path, contents).expect("write staged file");
            fs::File::options()
                .write(true)
                .open(&path)
                .expect("open staged file")
                .set_modified(mtime)
                .expect("set mtime");
            #[cfg(unix)]
            if odd_modes {
                use std::os::unix::fs::PermissionsExt;
                let mode = if name.starts_with("bin/") || name == "install.sh" {
                    0o700
                } else {
                    0o600
                };
                fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("chmod");
            }
            #[cfg(not(unix))]
            let _ = odd_modes;
        }
        bundle
    }

    /// The two stagings every determinism test packages: same names and
    /// contents, different mtimes, creation order and (on Unix) modes.
    fn two_stagings(dir: &Path) -> (PathBuf, PathBuf) {
        let early = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
        let late = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_001);
        (
            stage(&dir.join("one"), early, false, false),
            stage(&dir.join("two"), late, true, true),
        )
    }

    fn targz_bytes(bundle: &Path) -> Vec<u8> {
        let entries = bundle_entries(bundle, DIST, true).expect("entries");
        let mut out = Vec::new();
        write_targz(&entries, EPOCH, &mut out).expect("write tar.gz");
        out
    }

    fn zip_bytes(bundle: &Path) -> Vec<u8> {
        let entries = bundle_entries(bundle, DIST, false).expect("entries");
        let mut out = Cursor::new(Vec::new());
        write_zip(&entries, EPOCH, &mut out).expect("write zip");
        out.into_inner()
    }

    /// The staged contents of the bundle file at `relative`.
    fn expected_contents(relative: &str) -> &'static str {
        FILES
            .iter()
            .find_map(|(file, contents)| (*file == relative).then_some(*contents))
            .unwrap_or_else(|| panic!("unexpected archive entry {relative}"))
    }

    /// Every file name in the archive, `<DIST>/`-prefixed, in byte order.
    fn sorted_file_names() -> Vec<String> {
        let mut names: Vec<String> = FILES
            .iter()
            .map(|(name, _)| format!("{DIST}/{name}"))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn entry_mode_marks_binaries_installers_and_directories_executable() {
        assert_eq!(entry_mode("bin/rocm", false), 0o755);
        assert_eq!(entry_mode("bin/rocmd.exe", false), 0o755);
        assert_eq!(entry_mode("install.sh", false), 0o755);
        assert_eq!(entry_mode("install.ps1", false), 0o755);
        assert_eq!(entry_mode("bin", true), 0o755);
        assert_eq!(entry_mode("README.md", false), 0o644);
        assert_eq!(entry_mode("LICENSE.TXT", false), 0o644);
        assert_eq!(entry_mode("THIRD_PARTY_NOTICES.txt", false), 0o644);
        // Only a top-level installer counts, not a file of that name elsewhere.
        assert_eq!(entry_mode("docs/install.sh", false), 0o644);
    }

    #[test]
    fn bundle_entries_lists_parents_first_in_byte_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (bundle, _) = two_stagings(dir.path());
        let names: Vec<String> = bundle_entries(&bundle, DIST, true)
            .expect("entries")
            .into_iter()
            .map(|entry| entry.name)
            .collect();
        let expected: Vec<String> = [
            "",
            "/LICENSE.TXT",
            "/README.md",
            "/bin",
            "/bin/rocm",
            "/bin/rocmd",
            "/install.sh",
        ]
        .iter()
        .map(|suffix| format!("{DIST}{suffix}"))
        .collect();
        assert_eq!(names, expected);
    }

    #[cfg(unix)]
    #[test]
    fn bundle_entries_refuses_a_symlink() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (bundle, _) = two_stagings(dir.path());
        std::os::unix::fs::symlink("README.md", bundle.join("link.md")).expect("symlink");
        let error = bundle_entries(&bundle, DIST, true).unwrap_err();
        assert!(error.to_string().contains("not a regular file"), "{error}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bundle_entries_refuses_a_name_that_is_not_utf8() {
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let (bundle, _) = two_stagings(dir.path());
        let name = std::ffi::OsStr::from_bytes(b"bad-\xff");
        fs::write(bundle.join(name), b"x").expect("write non-UTF-8 name");
        let error = bundle_entries(&bundle, DIST, true).unwrap_err();
        assert!(error.to_string().contains("not UTF-8"), "{error}");
    }

    #[test]
    fn targz_is_byte_identical_for_identical_names_and_contents() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (one, two) = two_stagings(dir.path());
        assert_eq!(targz_bytes(&one), targz_bytes(&two));
    }

    #[test]
    fn targz_records_only_fixed_metadata() {
        use flate2::read::GzDecoder;

        let dir = tempfile::tempdir().expect("tempdir");
        let (_, bundle) = two_stagings(dir.path());
        let bytes = targz_bytes(&bundle);

        let decoder = GzDecoder::new(bytes.as_slice());
        let header = decoder.header().expect("gzip header").clone();
        assert_eq!(header.mtime(), 0, "gzip header must carry no timestamp");
        assert_eq!(
            header.operating_system(),
            255,
            "gzip OS byte must be 'unknown'"
        );
        assert!(
            header.filename().is_none(),
            "gzip header must carry no file name"
        );

        let mut archive = tar::Archive::new(decoder);
        let mut file_names = Vec::new();
        let mut all_names = Vec::new();
        for entry in archive.entries().expect("entries") {
            let mut entry = entry.expect("entry");
            let name = entry.path().expect("path").to_string_lossy().into_owned();
            let name = name.trim_end_matches('/').to_owned();
            let header = entry.header();
            let relative = name.strip_prefix(&format!("{DIST}/")).unwrap_or("");
            let is_dir = header.entry_type().is_dir();
            assert_eq!(header.mtime().expect("mtime"), EPOCH, "{name} mtime");
            assert_eq!(header.uid().expect("uid"), 0, "{name} uid");
            assert_eq!(header.gid().expect("gid"), 0, "{name} gid");
            assert_eq!(
                header.username_bytes().unwrap_or_default(),
                b"",
                "{name} owner"
            );
            assert_eq!(
                header.groupname_bytes().unwrap_or_default(),
                b"",
                "{name} group"
            );
            assert_eq!(
                header.mode().expect("mode"),
                entry_mode(relative, is_dir),
                "{name} mode"
            );
            if !is_dir {
                let expected = expected_contents(relative);
                let mut contents = String::new();
                entry.read_to_string(&mut contents).expect("read entry");
                assert_eq!(contents, expected, "{name} contents");
                file_names.push(name.clone());
            }
            all_names.push(name);
        }
        let mut sorted = all_names.clone();
        sorted.sort();
        assert_eq!(all_names, sorted, "entries must be in byte order");
        assert_eq!(file_names, sorted_file_names());
    }

    #[test]
    fn zip_is_byte_identical_for_identical_names_and_contents() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (one, two) = two_stagings(dir.path());
        assert_eq!(zip_bytes(&one), zip_bytes(&two));
    }

    #[test]
    fn zip_records_only_fixed_metadata() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (_, bundle) = two_stagings(dir.path());
        let bytes = zip_bytes(&bundle);
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).expect("open zip");
        let expected_time =
            zip::DateTime::from_date_and_time(2023, 11, 14, 22, 13, 20).expect("date");

        let mut names = Vec::new();
        for index in 0..archive.len() {
            let mut file = archive.by_index(index).expect("zip entry");
            let name = file.name().expect("UTF-8 entry name").into_owned();
            let relative = name.strip_prefix(&format!("{DIST}/")).expect("under DIST");
            assert_eq!(file.last_modified(), Some(expected_time), "{name} time");
            // The mode must be recorded as a Unix mode, whatever host packaged
            // it: an MS-DOS host byte makes readers ignore the stored bits.
            assert_eq!(file.system(), zip::System::Unix, "{name} host system");
            // The bits written (regular file plus the policy mode), not only
            // what a reader makes of them.
            assert_eq!(
                file.external_attributes() >> 16,
                0o100_000 | entry_mode(relative, false),
                "{name} stored mode"
            );
            assert_eq!(
                file.unix_mode().map(|mode| mode & 0o777),
                Some(entry_mode(relative, false)),
                "{name} mode"
            );
            let expected = expected_contents(relative);
            let mut contents = String::new();
            file.read_to_string(&mut contents).expect("read entry");
            assert_eq!(contents, expected, "{name} contents");
            names.push(name);
        }
        // Files only, in byte order.
        assert_eq!(names, sorted_file_names());
    }

    #[test]
    fn zip_date_time_reads_the_epoch_as_utc() {
        assert_eq!(
            zip_date_time(EPOCH).expect("date"),
            (2023, 11, 14, 22, 13, 20)
        );
        assert_eq!(
            zip_date_time(315_532_800).expect("date"),
            (1980, 1, 1, 0, 0, 0)
        );
    }

    #[test]
    fn zip_date_time_clamps_before_1980_and_refuses_after_2107() {
        assert_eq!(zip_date_time(0).expect("date"), (1980, 1, 1, 0, 0, 0));
        assert_eq!(
            zip_date_time(315_532_799).expect("date"),
            (1980, 1, 1, 0, 0, 0)
        );
        // 2107-12-31 23:59:59 UTC is the last representable second.
        assert_eq!(
            zip_date_time(4_354_819_199).expect("date"),
            (2107, 12, 31, 23, 59, 59)
        );
        assert!(zip_date_time(4_354_819_200).is_err());
    }
}
