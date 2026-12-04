// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Free-space preflight checks and out-of-space error reporting.
//!
//! ROCm SDK installs download multi-gigabyte tarballs and extract them, so a
//! nearly-full disk otherwise surfaces as a raw low-level write failure partway
//! through the install. This module provides:
//!
//! * [`available_space_for_path`] — free space on the filesystem that will
//!   actually hold a path (not the current directory).
//! * [`ensure_space_for`] / [`warn_if_low_space`] — preflight checks that fail
//!   early, or merely warn, with required-vs-available amounts.
//! * [`map_write_error`] — maps [`std::io::ErrorKind::StorageFull`] to a clear
//!   user-facing message instead of the raw OS error, and
//!   [`subprocess_full_disk_error`] does the same for a helper process such as
//!   `tar`, whose out-of-space failure arrives as stderr text.
//!
//! Free space is only reported when the filesystem holding the path can be
//! identified with confidence: the platform's mount list is incomplete, so a
//! device-ID cross-check rejects a mount that merely looks like an ancestor.
//! An unidentifiable filesystem reports [`SpaceCheck::Unknown`], which never
//! blocks an operation — reporting another filesystem's free space would
//! refuse a valid install with a confident wrong number.
//!
//! Hard failure is reserved for *exact* requirements (a known download size).
//! Estimated requirements (extraction, which depends on the compression ratio)
//! only warn: a false refusal that blocks a valid install is worse than a late
//! failure.

use anyhow::{Result, anyhow, bail};
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Smallest slack added on top of a requirement, covering filesystem metadata,
/// rounding, and the last few writes of an install.
///
/// The margin is proportional to the payload (see [`with_margin`]) with this as
/// a floor, so a small download — the `uv` binary is tens of megabytes — is not
/// refused on a machine that has ample room for it. A flat multi-hundred-megabyte
/// margin would turn a 20 MiB download into a 276 MiB requirement.
pub const SPACE_MARGIN_MIN_BYTES: u64 = 32 * 1024 * 1024;

/// Proportional part of the margin: one twentieth (5%) of the payload.
///
/// At SDK-tarball scale (~5 GiB) this lands near 256 MiB; at `uv` scale it
/// stays under the floor and [`SPACE_MARGIN_MIN_BYTES`] applies instead.
pub const SPACE_MARGIN_DIVISOR: u64 = 20;

/// Conservative compressed-to-extracted multiplier for SDK tarballs.
///
/// TheRock artifacts have no manifest field for the uncompressed size and the
/// index offers none, so the only cheap upfront signal is the compressed size
/// (`Content-Length`). Observed gzip ratios for ROCm tarballs — mostly already
/// incompressible binaries and libraries with some highly compressible headers
/// and text — land around 2-3x. 4x is picked as a deliberately conservative
/// upper bound: because this requirement is an estimate it only ever produces a
/// warning, so over-estimating costs nothing but a nudge, while
/// under-estimating would let a doomed install start.
pub const EXTRACTED_SIZE_MULTIPLIER: u64 = 4;

/// Lower bound, in bytes, on the space a default `--format wheel` SDK install needs.
///
/// The wheel path has no `Content-Length` to read: `uv` resolves and downloads
/// the ROCm, torch, torchvision and torchaudio wheels itself, so the size is not
/// known before it starts. This floor is a deliberately low figure, **not a
/// measurement**: the real footprint (wheel cache plus the unpacked venv) is
/// expected to be larger, and a host under the floor is very likely to fail.
/// Because it is a floor it is only ever used to warn, never to refuse an
/// install; replace it with a measured figure when one exists.
pub const WHEEL_INSTALL_FLOOR_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Outcome of comparing a space requirement against a filesystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceCheck {
    /// The filesystem has at least `required` bytes free.
    Sufficient { required: u64, available: u64 },
    /// The filesystem has less than `required` bytes free.
    Insufficient { required: u64, available: u64 },
    /// Free space could not be determined for this path.
    Unknown,
}

impl SpaceCheck {
    pub const fn is_insufficient(self) -> bool {
        matches!(self, Self::Insufficient { .. })
    }
}

/// Estimated space needed to extract an archive of `archive_bytes`.
///
/// The archive itself normally stays on disk during extraction, so the estimate
/// covers only the extracted tree; the archive is accounted for separately by
/// the download check.
pub const fn estimated_extracted_size(archive_bytes: u64) -> u64 {
    archive_bytes.saturating_mul(EXTRACTED_SIZE_MULTIPLIER)
}

/// Requirement including a safety margin proportional to the payload.
///
/// The margin is `max(bytes / SPACE_MARGIN_DIVISOR, SPACE_MARGIN_MIN_BYTES)`, so
/// it scales with what is actually being written instead of imposing a large
/// fixed cost on small downloads.
pub const fn with_margin(bytes: u64) -> u64 {
    let proportional = bytes / SPACE_MARGIN_DIVISOR;
    let margin = if proportional > SPACE_MARGIN_MIN_BYTES {
        proportional
    } else {
        SPACE_MARGIN_MIN_BYTES
    };
    bytes.saturating_add(margin)
}

/// Nearest ancestor of `path` that exists, used to resolve the filesystem a
/// not-yet-created file or directory will live on.
fn nearest_existing_ancestor(path: &Path) -> Option<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut candidate = absolute.as_path();
    loop {
        if candidate.exists() {
            return candidate
                .canonicalize()
                .ok()
                .or_else(|| Some(candidate.to_path_buf()));
        }
        candidate = candidate.parent()?;
    }
}

/// Strip a Windows verbatim path prefix, leaving an ordinary path.
///
/// `Path::canonicalize` returns verbatim paths on Windows (`\\?\C:\Users\...`),
/// whose first component parses as `Prefix::VerbatimDisk`. Mount points reported
/// by the platform use `Prefix::Disk` (`C:\`), and `Path::starts_with` compares
/// prefixes by variant, so the two never match and every Windows path would
/// otherwise resolve to no mount at all. UNC verbatim paths (`\\?\UNC\server\share`)
/// map back to `\\server\share`.
///
/// Pure string handling so it is exercised on every platform, not only Windows.
pub(crate) fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

/// `Path::starts_with`, but tolerant of the platform's path-comparison rules.
///
/// Windows filesystems are case-insensitive, so a volume mounted at `C:\Data`
/// must still match a path spelled `C:\data\...`. Lowercasing preserves
/// component boundaries, so this stays component-wise — the `/data` vs
/// `/database` trap does not reappear.
fn path_starts_with(path: &Path, prefix: &Path) -> bool {
    #[cfg(windows)]
    {
        let path = PathBuf::from(path.to_string_lossy().to_lowercase());
        let prefix = PathBuf::from(prefix.to_string_lossy().to_lowercase());
        path.starts_with(prefix)
    }
    #[cfg(not(windows))]
    {
        path.starts_with(prefix)
    }
}

/// Pick the mount that owns `path`: the longest mount point that is a prefix of
/// it. Split out from [`mount_for_path`] so it can be tested against synthetic
/// mount tables; `mounts` is `(mount_point, available_bytes)`.
///
/// Prefix matching alone is not proof of ownership — see
/// [`mount_owns_path`], which [`mount_for_path`] applies on top of this.
fn select_mount(path: &Path, mounts: &[(PathBuf, u64)]) -> Option<(PathBuf, u64)> {
    let path = strip_verbatim_prefix(path);
    mounts
        .iter()
        .filter(|(mount_point, _)| path_starts_with(&path, &strip_verbatim_prefix(mount_point)))
        .max_by_key(|(mount_point, _)| mount_point.components().count())
        .cloned()
}

/// Whether `mount_point` really is the filesystem holding `path`.
///
/// Longest-prefix selection is only correct if every mount is listed. It is not:
/// `sysinfo` omits tmpfs by default (`linux-tmpfs`) and skips NFS/CIFS unless
/// `linux-netdevs` is enabled, because `statvfs` on a hard-mounted network share
/// can hang. When the real mount is missing, the prefix filter does not fail —
/// it falls through to the nearest listed ancestor, in practice `/`, and reports
/// a completely unrelated filesystem's free space. That turns a valid install
/// into a hard refusal quoting a confident wrong number.
///
/// Comparing device IDs catches exactly that case: on a mismatch the caller
/// reports the space as unknown, which the design already treats as "never
/// block". Unix-only; other platforms have no cheap equivalent and keep the
/// prefix result.
#[cfg(unix)]
fn mount_owns_path(path: &Path, mount_point: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(path_meta) = std::fs::metadata(path) else {
        return false;
    };
    let Ok(mount_meta) = std::fs::metadata(mount_point) else {
        return false;
    };
    path_meta.dev() == mount_meta.dev()
}

#[cfg(not(unix))]
// Platform stub. The `cfg` sibling calls non-const code, so making only this
// arm `const` would give the two platforms different signatures and push
// `missing_const_for_fn` onto every caller in turn.
#[allow(clippy::missing_const_for_fn)]
fn mount_owns_path(_path: &Path, _mount_point: &Path) -> bool {
    true
}

/// Mount point and free bytes for the filesystem that will hold `path`.
///
/// `path` need not exist: the lookup walks up to the nearest existing ancestor,
/// so a destination inside a directory that is about to be created still
/// resolves to the right filesystem. Returns `None` when the platform reports
/// no matching mount point (in which case callers must not block the operation).
pub fn mount_for_path(path: &Path) -> Option<(PathBuf, u64)> {
    let resolved = nearest_existing_ancestor(path)?;
    let (mount_point, available) = select_mount(&resolved, &listed_mounts())?;
    // Prefix matching cannot tell "this mount owns the path" from "the real
    // mount is missing from the list"; the device check can.
    mount_owns_path(&resolved, &mount_point).then_some((mount_point, available))
}

/// Mount points and free bytes as the platform reports them.
///
/// Refreshes storage figures only: the default sweep also reads
/// `/proc/diskstats` and `/sys/block/*/queue/rotational`, neither of which this
/// module uses.
fn listed_mounts() -> Vec<(PathBuf, u64)> {
    mounts_of(sysinfo::Disks::new_with_refreshed_list_specifics(
        sysinfo::DiskRefreshKind::nothing().with_storage(),
    ))
}

/// Flatten a disk listing into mount points, or an empty list when the
/// platform could not enumerate disks at all. An empty list leaves
/// `mount_for_path` with nothing to match, so callers get "unknown" and never
/// block the operation. The failure is reported once per process on stderr,
/// since every later check would otherwise report "unknown" with no trace of
/// why.
fn mounts_of<E: Display>(disks: Result<sysinfo::Disks, E>) -> Vec<(PathBuf, u64)> {
    static WARNED: AtomicBool = AtomicBool::new(false);
    mounts_reporting_to(disks, &WARNED, |line| eprintln!("{line}"))
}

/// [`mounts_of`] with the once-per-process flag and the warning sink passed in,
/// so a test can drive both without touching process state.
fn mounts_reporting_to<E: Display>(
    disks: Result<sysinfo::Disks, E>,
    warned: &AtomicBool,
    emit: impl FnOnce(String),
) -> Vec<(PathBuf, u64)> {
    let disks = match disks {
        Ok(disks) => disks,
        Err(error) => {
            if !warned.swap(true, Ordering::Relaxed) {
                emit(format!(
                    "warning: could not list disks ({error}); free-space checks report unknown space and do not block"
                ));
            }
            return Vec::new();
        }
    };
    disks
        .iter()
        .map(|disk| (disk.mount_point().to_path_buf(), disk.available_space()))
        .collect()
}

/// Free space, in bytes, on the filesystem that will hold `path`.
pub fn available_space_for_path(path: &Path) -> Option<u64> {
    mount_for_path(path).map(|(_, available)| available)
}

/// Whether two paths live under the same mount point.
///
/// Named for the mount deliberately: two paths can share a filesystem and still
/// sit on different mounts (a bind mount or a `subPath` volume is enough), and
/// the mount is what the kernel enforces — `link(2)` returns `EXDEV` across two
/// mounts of one filesystem. Callers reasoning about hardlinks want this. A
/// caller reasoning about shared free space does not: those two mounts draw on
/// one pool, and this returns `false` for them.
///
/// `None` when either path's mount cannot be determined.
pub fn on_same_mount(left: &Path, right: &Path) -> Option<bool> {
    let left_mount = mount_for_path(left)?.0;
    let right_mount = mount_for_path(right)?.0;
    Some(left_mount == right_mount)
}

/// Compare `required` bytes against an already-resolved free-space figure.
///
/// `available` is `None` when the filesystem could not be determined. Separated
/// from the lookup so the policy — including the paths that decide to refuse an
/// install — is testable without depending on the host's real filesystems.
const fn classify_space(required: u64, available: Option<u64>) -> SpaceCheck {
    match available {
        Some(available) if available >= required => SpaceCheck::Sufficient {
            required,
            available,
        },
        Some(available) => SpaceCheck::Insufficient {
            required,
            available,
        },
        None => SpaceCheck::Unknown,
    }
}

/// Compare `required` bytes against the free space on `path`'s filesystem.
pub fn check_space_for_path(path: &Path, required: u64) -> SpaceCheck {
    classify_space(required, available_space_for_path(path))
}

/// Human-readable byte size, e.g. `1.5 GiB`.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    // Promote while the value AS PRINTED would reach 1024, not merely while the
    // raw value does. 1_048_525 divides to 1023.95…, which stops a `>= 1024.0`
    // loop one unit early and then renders as "1024.0 KiB" once `:.1` rounds it
    // — a size shown in a unit it has outgrown, in the user-facing out-of-space
    // message. Comparing the rounded tenths closes that gap at every boundary.
    while unit + 1 < UNITS.len() && (value * 10.0).round() >= 10_240.0 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// Message for a failed preflight check.
pub fn insufficient_space_message(
    operation: &str,
    path: &Path,
    required: u64,
    available: u64,
) -> String {
    format!(
        "not enough free disk space to {operation}: need about {} but only {} is available on the filesystem holding {}. Free up {} and retry.",
        format_bytes(required),
        format_bytes(available),
        path.display(),
        format_bytes(required.saturating_sub(available)),
    )
}

/// Preflight check for an *exact* requirement: fails before any bytes are written.
///
/// Never fails when free space cannot be determined.
pub fn ensure_space_for(operation: &str, path: &Path, required: u64) -> Result<()> {
    ensure_space(operation, path, required, available_space_for_path(path))
}

/// [`ensure_space_for`] against a caller-supplied free-space figure.
fn ensure_space(operation: &str, path: &Path, required: u64, available: Option<u64>) -> Result<()> {
    if let SpaceCheck::Insufficient {
        required,
        available,
    } = classify_space(required, available)
    {
        bail!(insufficient_space_message(
            operation, path, required, available
        ));
    }
    Ok(())
}

/// Preflight check for an *estimated* requirement.
///
/// Returns a warning to surface to the user rather than failing, so an
/// imprecise estimate can never block an install that would in fact succeed.
pub fn warn_if_low_space(operation: &str, path: &Path, estimated: u64) -> Option<String> {
    low_space_warning(operation, path, estimated, available_space_for_path(path))
}

/// [`warn_if_low_space`] against a caller-supplied free-space figure.
fn low_space_warning(
    operation: &str,
    path: &Path,
    estimated: u64,
    available: Option<u64>,
) -> Option<String> {
    match classify_space(estimated, available) {
        SpaceCheck::Insufficient {
            required,
            available,
        } => Some(format!(
            "Warning: free disk space may be insufficient to {operation}: about {} estimated, {} available on the filesystem holding {}. The install will continue, but may fail partway through.",
            format_bytes(required),
            format_bytes(available),
            path.display(),
        )),
        SpaceCheck::Sufficient { .. } | SpaceCheck::Unknown => None,
    }
}

/// Map a write failure to a clear message when the cause is a full disk.
///
/// Other errors are passed through with the usual path context.
pub fn map_write_error(error: std::io::Error, path: &Path) -> anyhow::Error {
    if error.kind() == std::io::ErrorKind::StorageFull {
        let available = available_space_for_path(path)
            .map(|bytes| format!(" ({} free)", format_bytes(bytes)))
            .unwrap_or_default();
        return anyhow!(
            "ran out of disk space while writing {}{available}. Free up space on that filesystem and retry.",
            path.display(),
        );
    }
    anyhow::Error::new(error).context(format!("failed to write {}", path.display()))
}

/// Whether a subprocess's diagnostic output reports a full disk.
///
/// Extraction shells out to `tar`, so the failure arrives as a non-zero exit
/// status and a line of stderr rather than an [`std::io::Error`] that
/// [`map_write_error`] could classify. Matching the message is the only signal
/// available. `tar` and the GNU C library it goes through emit the `ENOSPC`
/// text localized, so this also matches the errno name that appears in
/// non-English locales' `tar` diagnostics.
pub fn output_reports_full_disk(text: &str) -> bool {
    let text = text.to_lowercase();
    text.contains("no space left on device")
        || text.contains("enospc")
        || text.contains("disk quota exceeded")
        || text.contains("there is not enough space on the disk")
        || reports_windows_disk_full_code(&text)
}

/// Whether `text` carries Rust's rendering of Windows `ERROR_DISK_FULL`
/// (`os error 112`). `uv` prints the raw `std::io::Error`, so on Windows a full
/// disk reaches us as that code rather than as `ENOSPC` text. Checked on every
/// OS because it is plain text matching. A following digit is rejected so
/// `os error 1120` does not match.
fn reports_windows_disk_full_code(lowercase: &str) -> bool {
    const NEEDLE: &str = "os error 112";
    lowercase.match_indices(NEEDLE).any(|(at, _)| {
        !lowercase[at + NEEDLE.len()..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
    })
}

/// Rewrite a subprocess failure as a full-disk message when that is the cause.
///
/// `text` is the command's diagnostic output; `path` is the location being
/// written. Returns `None` when the failure is something else, leaving the
/// caller's own error reporting in place.
pub fn subprocess_full_disk_error(text: &str, path: &Path) -> Option<anyhow::Error> {
    if !output_reports_full_disk(text) {
        return None;
    }
    let available = available_space_for_path(path)
        .map(|bytes| format!(" ({} free)", format_bytes(bytes)))
        .unwrap_or_default();
    Some(anyhow!(
        "ran out of disk space while writing to {}{available}. Free up space on that filesystem and retry.",
        path.display(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_disk_text_matches_enospc_and_windows_code_112_only() {
        assert!(output_reports_full_disk(
            "error: No space left on device (os error 28)"
        ));
        assert!(output_reports_full_disk("failed to write: (os error 112)"));
        assert!(output_reports_full_disk("os error 112"));
        // Windows' own wording, without the code, as a tool may print it.
        assert!(output_reports_full_disk(
            "error: There is not enough space on the disk."
        ));
        assert!(!output_reports_full_disk("failed: (os error 1120)"));
        assert!(!output_reports_full_disk("failed: (os error 11)"));
    }

    #[test]
    fn format_bytes_scales_units() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
    }

    /// Just below a unit boundary the value rounds up to a full 1024 of the
    /// SMALLER unit, which has to be reported as 1.0 of the larger one. These
    /// are the minimal failing inputs
    /// [`format_bytes_renders_a_size_in_its_own_unit`] shrank to; they are
    /// pinned as examples too so the specific defect stays named even if the
    /// generator is retuned. The last one names the property's lower edge.
    #[test]
    fn format_bytes_promotes_a_value_that_rounds_up_to_a_full_unit() {
        assert_eq!(format_bytes(1_048_525), "1.0 MiB");
        assert_eq!(format_bytes(1_048_575), "1.0 MiB");
        assert_eq!(format_bytes(1_073_741_823), "1.0 GiB");
        assert_eq!(format_bytes(1_099_511_627_775), "1.0 TiB");
        // The value just below the rounding band still belongs to the smaller
        // unit — promotion must not reach down and swallow it.
        assert_eq!(format_bytes(1_048_524), "1023.9 KiB");
    }

    #[test]
    fn extracted_size_uses_conservative_multiplier() {
        assert_eq!(estimated_extracted_size(1_000), 4_000);
        assert_eq!(estimated_extracted_size(u64::MAX), u64::MAX);
    }

    #[test]
    fn with_margin_saturates() {
        assert_eq!(with_margin(0), SPACE_MARGIN_MIN_BYTES);
        assert_eq!(with_margin(u64::MAX), u64::MAX);
    }

    #[test]
    fn margin_stays_proportional_so_small_downloads_are_not_refused() {
        // A ~20 MiB helper download must not inherit an SDK-sized margin: the
        // requirement has to stay well inside a 200 MiB filesystem.
        let uv = 20 * 1024 * 1024;
        assert!(
            with_margin(uv) < 200 * 1024 * 1024,
            "{}",
            format_bytes(with_margin(uv))
        );
        // At SDK scale the proportional part takes over from the floor.
        let sdk = 5 * 1024 * 1024 * 1024;
        assert_eq!(with_margin(sdk), sdk + sdk / SPACE_MARGIN_DIVISOR);
        assert!(with_margin(sdk) - sdk > SPACE_MARGIN_MIN_BYTES);
    }

    #[test]
    fn select_mount_prefers_longest_matching_mount_point() {
        let mounts = vec![
            (PathBuf::from("/"), 10),
            (PathBuf::from("/home"), 20),
            (PathBuf::from("/home/user/data"), 30),
        ];
        assert_eq!(
            select_mount(Path::new("/home/user/data/cache/x.tar"), &mounts),
            Some((PathBuf::from("/home/user/data"), 30))
        );
        assert_eq!(
            select_mount(Path::new("/home/user/other"), &mounts),
            Some((PathBuf::from("/home"), 20))
        );
        assert_eq!(
            select_mount(Path::new("/var/tmp"), &mounts),
            Some((PathBuf::from("/"), 10))
        );
    }

    #[test]
    fn select_mount_returns_none_without_a_matching_mount() {
        let mounts = vec![(PathBuf::from("/mnt/data"), 42)];
        assert_eq!(select_mount(Path::new("/home/user"), &mounts), None);
    }

    #[test]
    fn select_mount_identifies_the_same_filesystem_for_sibling_paths() {
        let mounts = vec![(PathBuf::from("/"), 10), (PathBuf::from("/mnt/data"), 30)];
        let cache = select_mount(Path::new("/home/user/.cache/rocm"), &mounts).map(|(m, _)| m);
        let install =
            select_mount(Path::new("/home/user/.local/share/rocm"), &mounts).map(|(m, _)| m);
        assert_eq!(cache, install);
        let other = select_mount(Path::new("/mnt/data/rocm"), &mounts).map(|(m, _)| m);
        assert_ne!(cache, other);
    }

    // ── Properties ─────────────────────────────────────────────────
    //
    // The examples above pin the values somebody thought to write down. These
    // state the contracts that must hold for EVERY input, and let proptest look
    // for the inputs that break them. All pure and in-process: no subprocess,
    // no filesystem, no GPU — the whole module runs in milliseconds as part of
    // the ordinary unit-test lane.

    /// Split a rendered size into its numeric part and its unit.
    fn split_rendered(rendered: &str) -> (f64, String) {
        let mut parts = rendered.split_whitespace();
        let value = parts
            .next()
            .expect("rendered size has a numeric part")
            .parse()
            .expect("numeric part parses");
        let unit = parts.next().expect("rendered size has a unit").to_owned();
        (value, unit)
    }

    proptest::proptest! {
        /// A size is rendered in the unit it belongs to, which has two edges.
        ///
        /// Upper: never a unit it has outgrown. `1024.0 KiB` means the scaling
        /// loop stopped one unit too early: it exits while the value is below
        /// 1024, but the `:.1` rounding can then push the printed mantissa back
        /// up to 1024.0. Only the largest unit may carry a mantissa that big,
        /// because there is nothing to promote it to.
        ///
        /// Lower: never a unit it has not reached. A loop that promotes too
        /// eagerly renders `0.6 KiB` for 600 bytes; every unit above `B` is
        /// only entered by promotion, so its printed mantissa is at least 1.0.
        /// That alone still lets a loop promote slightly early — `1023.9 KiB`
        /// as `1.0 MiB` — so the lower edge is stated exactly: the next
        /// smaller unit would have printed 1024.0 or more.
        ///
        /// Every edge compares the mantissa as printed, in tenths, which is the
        /// same quantity the scaling loop decides on.
        #[test]
        fn format_bytes_renders_a_size_in_its_own_unit(bytes in byte_count_strategy()) {
            const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
            let rendered = format_bytes(bytes);
            let (value, unit) = split_rendered(&rendered);
            let tenths = (value * 10.0).round();
            let exponent = UNITS
                .iter()
                .position(|name| *name == unit)
                .expect("rendered unit is one of the known units");
            if exponent + 1 < UNITS.len() {
                proptest::prop_assert!(
                    tenths < 10_240.0,
                    "{bytes} rendered as {rendered}, which should have been \
                     promoted to the next unit",
                );
            }
            if exponent > 0 {
                proptest::prop_assert!(
                    tenths >= 10.0,
                    "{bytes} rendered as {rendered}, which was promoted before \
                     it reached a whole unit",
                );
                // Dividing by a power of two is exact, so this is the value the
                // smaller unit would have printed, not an approximation of it.
                let smaller = (1..exponent).fold(bytes as f64, |value, _| value / 1024.0);
                proptest::prop_assert!(
                    (smaller * 10.0).round() >= 10_240.0,
                    "{bytes} rendered as {rendered}, but still fits the smaller \
                     unit as {smaller:.1} {}",
                    UNITS[exponent - 1],
                );
            }
        }

        /// The margin is the larger of the floor and the proportional part —
        /// no less, or a nearly-full disk lets an install start that cannot
        /// finish; and no more, or a small download is refused on a disk with
        /// ample room for it. Inputs stay below the point where the addition
        /// saturates, which `with_margin_saturates` covers.
        #[test]
        fn with_margin_adds_the_floor_or_the_proportional_part(
            bytes in margin_input_strategy(),
        ) {
            let margin = with_margin(bytes) - bytes;
            let proportional = bytes / SPACE_MARGIN_DIVISOR;
            proptest::prop_assert!(
                margin >= SPACE_MARGIN_MIN_BYTES,
                "{bytes} got a margin of {margin}, below the floor",
            );
            proptest::prop_assert!(
                margin >= proportional,
                "{bytes} got a margin of {margin}, below its proportional part \
                 {proportional}",
            );
            proptest::prop_assert!(
                margin <= SPACE_MARGIN_MIN_BYTES.max(proportional),
                "{bytes} got a margin of {margin}, more than the larger of the \
                 floor and {proportional}",
            );
        }

        /// The extracted-size estimate is deliberately conservative: it
        /// inflates every non-empty archive by the full multiplier, so it can
        /// never collapse to the archive size itself. Inputs stay below the
        /// point where the multiplication saturates, which
        /// `extracted_size_uses_conservative_multiplier` covers.
        #[test]
        fn extracted_size_inflates_every_archive(
            archive in 1..=u64::MAX / EXTRACTED_SIZE_MULTIPLIER,
        ) {
            let estimate = estimated_extracted_size(archive);
            proptest::prop_assert!(
                estimate > archive,
                "{archive} was estimated at {estimate}, no larger than itself",
            );
            proptest::prop_assert_eq!(estimate, archive * EXTRACTED_SIZE_MULTIPLIER);
        }

        /// `classify_space` is a total decision with no third reading: with a
        /// known figure it says Sufficient exactly when the space is there.
        #[test]
        fn classify_space_agrees_with_the_comparison(required: u64, available: u64) {
            let check = classify_space(required, Some(available));
            proptest::prop_assert_eq!(
                matches!(check, SpaceCheck::Sufficient { .. }),
                available >= required,
            );
            proptest::prop_assert_eq!(check.is_insufficient(), available < required);
        }

        /// Soundness: a mount is only ever selected for a path it actually
        /// contains. Picking a mount that is not a prefix would report an
        /// unrelated filesystem's free space.
        #[test]
        fn selected_mount_is_always_a_prefix_of_the_path(
            (path, mounts) in path_and_mounts_strategy(),
        ) {
            if let Some((selected, _)) = select_mount(&path, &mounts) {
                proptest::prop_assert!(
                    path_starts_with(
                        &strip_verbatim_prefix(&path),
                        &strip_verbatim_prefix(&selected),
                    ),
                    "selected {} for {}", selected.display(), path.display(),
                );
            }
        }

        /// Maximality: the documented rule is longest-prefix-wins, so the
        /// selected entry is the one for the deepest of the path's own
        /// ancestors that is listed. A shallower pick would quote the
        /// enclosing filesystem instead of the real one.
        ///
        /// Two distinct mount points of equal depth cannot both contain the
        /// same path, so the only tie is one mount point listed twice. Then the
        /// later entry wins: the platform lists mounts in mount order
        /// (`/proc/mounts` on Linux), and a later mount on the same point
        /// shadows the earlier one.
        ///
        /// The reference is built differently from `select_mount` — walking
        /// the path's ancestors and looking each one up — so it does not just
        /// restate the implementation, and it compares the whole selected
        /// entry rather than only its depth.
        #[test]
        fn selected_mount_is_the_deepest_listed_ancestor(
            (path, mounts) in path_and_mounts_strategy(),
        ) {
            let expected = path.ancestors().find_map(|ancestor| {
                mounts
                    .iter()
                    .rev()
                    .find(|(mount, _)| mount.as_path() == ancestor)
                    .cloned()
            });
            proptest::prop_assert_eq!(select_mount(&path, &mounts), expected);
        }

        /// Irrelevance: a mount that does not contain the path must not change
        /// the answer. This is what keeps an unrelated entry appearing in the
        /// platform's mount list from perturbing the result.
        ///
        /// A drawn mount that does contain the path is pushed one component
        /// below it instead of being discarded, which turns it into a near
        /// miss — a child of one of the path's ancestors (or of the path
        /// itself) that the path does not pass through — rather than
        /// rejecting roughly a quarter of all cases.
        #[test]
        fn a_non_matching_mount_does_not_change_the_result(
            (path, mounts) in path_and_mounts_strategy(),
            extra in mount_point_strategy(),
            extra_bytes: u64,
        ) {
            let contains = |mount: &Path| {
                path_starts_with(&strip_verbatim_prefix(&path), &strip_verbatim_prefix(mount))
            };
            // `elsewhere` is outside the path alphabet, so this never matches.
            let extra = if contains(&extra) { extra.join("elsewhere") } else { extra };
            proptest::prop_assert!(!contains(&extra), "{} contains the path", extra.display());
            let before = select_mount(&path, &mounts);
            let mut widened = mounts;
            widened.push((extra, extra_bytes));
            proptest::prop_assert_eq!(select_mount(&path, &widened), before);
        }
    }

    /// Byte counts that actually visit the interesting regions.
    ///
    /// A uniform `u64` is useless on its own: almost every value drawn sits in
    /// the exabyte range, so the unit-boundary behaviour — the only place the
    /// scaling loop can go wrong — is never sampled. The naive version of this
    /// generator passed against a defect that was definitely present.
    ///
    /// So two more arms aim at the two edges of the contract:
    ///
    /// * Uniform within one unit's range, `[1024^k, 1024^(k+1))`, except
    ///   that the `B` range starts at 0 so zero is drawn too. About half
    ///   of each range lies below half of the next unit, so a loop that
    ///   promotes too early is caught on about half of the draws in every
    ///   range but the largest, where there is nothing left to promote to
    ///   — two fifths of this arm's draws, which is within a handful of
    ///   draws across the whole strategy.
    /// * A window just below each `1024^k` boundary. The window has to SCALE
    ///   with the boundary, because the band where `:.1` rounding pushes the
    ///   mantissa up to 1024.0 is itself proportional: it spans the top
    ///   `boundary / 20480` or so. A fixed-width window finds the defect at
    ///   the MiB boundary and misses it at TiB. `/ 16384` keeps that band
    ///   around three quarters of each window. The windows start at the MiB
    ///   boundary: at the KiB boundary `format_bytes` still prints a whole
    ///   number of bytes and never reaches `:.1`, so there is no band to find,
    ///   and the window there would hold only two values anyway.
    ///
    /// The generator is part of the specification; a careless one buys nothing
    /// but false confidence.
    fn byte_count_strategy() -> impl proptest::strategy::Strategy<Value = u64> {
        use proptest::prelude::*;
        prop_oneof![
            any::<u64>(),
            (0u32..=4).prop_flat_map(|exponent| {
                let low = if exponent == 0 {
                    0
                } else {
                    1024u64.pow(exponent)
                };
                low..1024u64.pow(exponent + 1)
            }),
            (2u32..=4).prop_flat_map(|exponent| {
                let boundary = 1024u64.pow(exponent);
                (boundary - boundary / 16384)..=(boundary + 1)
            }),
        ]
    }

    /// Payload sizes for the margin property. The first arm straddles the
    /// point where the proportional part overtakes the floor
    /// (`SPACE_MARGIN_MIN_BYTES * SPACE_MARGIN_DIVISOR`), which a uniform draw
    /// essentially never reaches; the second covers the rest of the range up
    /// to `u64::MAX / 2`, where even a 5% margin cannot saturate.
    fn margin_input_strategy() -> impl proptest::strategy::Strategy<Value = u64> {
        use proptest::prelude::*;
        prop_oneof![
            0..=SPACE_MARGIN_MIN_BYTES * SPACE_MARGIN_DIVISOR * 2,
            0..=u64::MAX / 2,
        ]
    }

    /// Absolute paths built from a small component alphabet, so independently
    /// drawn paths still collide now and then. `database` sits beside `data`
    /// so a text-prefix comparison would be caught.
    fn path_strategy() -> impl proptest::strategy::Strategy<Value = PathBuf> {
        use proptest::prelude::*;
        proptest::collection::vec(
            proptest::sample::select(vec!["home", "user", "data", "mnt", "var", "database"]),
            0..5,
        )
        .prop_map(|components| {
            let mut path = PathBuf::from(std::path::MAIN_SEPARATOR_STR);
            for component in components {
                path.push(component);
            }
            path
        })
        .boxed()
    }

    fn mount_point_strategy() -> impl proptest::strategy::Strategy<Value = PathBuf> {
        path_strategy()
    }

    /// A path together with a mount table to select it from.
    ///
    /// Independently drawn mounts rarely compete for the same path: most
    /// tables would hold no match, or only the bare root. So most entries are
    /// drawn from the path's own ancestors — with repeats, so candidates of
    /// different depth compete and one mount point can be listed twice — and
    /// the rest are independent paths that mostly do not match. The table is
    /// shuffled so a match can sit anywhere in it.
    fn path_and_mounts_strategy()
    -> impl proptest::strategy::Strategy<Value = (PathBuf, Vec<(PathBuf, u64)>)> {
        use proptest::prelude::*;
        path_strategy().prop_flat_map(|path| {
            let ancestors: Vec<PathBuf> = path.ancestors().map(Path::to_path_buf).collect();
            let ancestor_mounts = proptest::collection::vec(
                (proptest::sample::select(ancestors), any::<u64>()),
                0..4,
            );
            let other_mounts =
                proptest::collection::vec((mount_point_strategy(), any::<u64>()), 0..3);
            let table = (ancestor_mounts, other_mounts)
                .prop_map(|(mut mounts, others)| {
                    mounts.extend(others);
                    mounts
                })
                .prop_shuffle();
            (Just(path), table)
        })
    }

    #[test]
    fn nearest_existing_ancestor_walks_up_missing_components() {
        let temp = std::env::temp_dir();
        let missing = temp
            .join("rocm-cli-space-check-does-not-exist")
            .join("a/b/c");
        let resolved = nearest_existing_ancestor(&missing).expect("temp dir exists");
        assert!(resolved.exists(), "{} should exist", resolved.display());
    }

    #[test]
    fn insufficient_space_message_reports_required_available_and_shortfall() {
        let message = insufficient_space_message(
            "download the SDK tarball",
            Path::new("/cache/rocm.tar.gz"),
            8 * 1024 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
        );
        assert!(message.contains("8.0 GiB"), "{message}");
        assert!(message.contains("2.0 GiB"), "{message}");
        assert!(message.contains("Free up 6.0 GiB"), "{message}");
        assert!(message.contains("/cache/rocm.tar.gz"), "{message}");
    }

    #[test]
    fn check_space_classifies_against_a_known_available_amount() {
        // Exercise the comparison independently of the host filesystem.
        let sufficient = SpaceCheck::Sufficient {
            required: 10,
            available: 20,
        };
        assert!(!sufficient.is_insufficient());
        assert!(
            SpaceCheck::Insufficient {
                required: 20,
                available: 10
            }
            .is_insufficient()
        );
        assert!(!SpaceCheck::Unknown.is_insufficient());
    }

    #[test]
    fn unknown_space_never_blocks_a_nonzero_requirement() {
        // The whole fail-open design rests on this: when the filesystem cannot
        // be identified, a large requirement must still pass. A zero-byte
        // requirement would satisfy `available >= required` trivially and prove
        // nothing, so this uses the largest requirement there is.
        ensure_space(
            "download the SDK tarball",
            Path::new("/cache/rocm.tar.gz"),
            u64::MAX,
            None,
        )
        .expect("unknown free space must never block");
        assert_eq!(
            low_space_warning("extract the SDK", Path::new("/install"), u64::MAX, None),
            None
        );
    }

    #[test]
    fn a_failed_disk_enumeration_reports_unknown_space_and_never_blocks() {
        // sysinfo 0.40 made listing disks fallible. The failure must surface as
        // "no mounts", which `select_mount` cannot match and `classify_space`
        // reports as unknown, rather than as a panic or an invented figure. The
        // warning's claim that checks "report unknown space and do not block" is
        // asserted against that resulting state in this same test.
        let warned = AtomicBool::new(false);
        let mut lines = Vec::new();
        let mounts = mounts_reporting_to::<&str>(
            Err("the platform could not list disks"),
            &warned,
            |line| lines.push(line),
        );
        assert!(mounts.is_empty(), "{mounts:?}");
        let selected = select_mount(Path::new("/var/cache/rocm"), &mounts);
        assert_eq!(selected, None);
        assert!(matches!(
            classify_space(u64::MAX, selected.map(|(_, available)| available)),
            SpaceCheck::Unknown
        ));
        assert_eq!(
            lines,
            [
                "warning: could not list disks (the platform could not list disks); \
                 free-space checks report unknown space and do not block"
            ]
        );
    }

    #[test]
    fn a_repeated_disk_enumeration_failure_warns_only_once() {
        let warned = AtomicBool::new(false);
        let mut lines = Vec::new();
        for _ in 0..3 {
            let mounts =
                mounts_reporting_to::<&str>(Err("unsupported"), &warned, |line| lines.push(line));
            assert!(mounts.is_empty(), "{mounts:?}");
        }
        assert_eq!(lines.len(), 1, "{lines:?}");
    }

    #[test]
    fn insufficient_space_refuses_and_sufficient_space_allows() {
        // The refusal path itself, driven by a synthetic figure rather than
        // whatever the host filesystem happens to have free.
        let error = ensure_space("download it", Path::new("/cache/x"), 100, Some(10))
            .expect_err("a real shortfall must refuse");
        let text = format!("{error:#}");
        assert!(text.contains("not enough free disk space"), "{text}");
        assert!(text.contains("Free up 90 B"), "{text}");
        ensure_space("download it", Path::new("/cache/x"), 100, Some(100))
            .expect("exactly enough space must pass");
    }

    #[test]
    fn low_space_warning_fires_only_on_a_real_shortfall() {
        let warning = low_space_warning("extract the SDK", Path::new("/install"), 100, Some(10))
            .expect("a shortfall must warn");
        assert!(warning.starts_with("Warning:"), "{warning}");
        assert!(warning.contains("may fail partway through"), "{warning}");
        assert_eq!(
            low_space_warning("extract the SDK", Path::new("/install"), 100, Some(1_000)),
            None
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_mount_that_does_not_own_the_path_is_not_used_for_its_free_space() {
        // Regression guard for the dangerous case: sysinfo omits tmpfs, NFS and
        // CIFS mounts, so a path on one of them prefix-matches `/` and would
        // otherwise be reported with the root filesystem's free space. On this
        // host /dev/shm is tmpfs and is absent from the listed mounts.
        // `/proc` is a distinct filesystem on every Linux system and is never
        // reported by sysinfo, so it stands in for the tmpfs/NFS/CIFS mounts
        // that are invisible for the same reason — without depending on which
        // optional sysinfo features happen to be enabled.
        let unlisted = Path::new("/proc");
        let listed = listed_mounts();
        assert!(
            !listed.iter().any(|(mount, _)| mount == unlisted),
            "precondition: /proc must be absent from the reported mounts"
        );
        assert!(
            select_mount(unlisted, &listed).is_some(),
            "prefix matching alone still resolves a mount — that is the trap"
        );
        assert!(
            !mount_owns_path(unlisted, Path::new("/")),
            "/proc is not on the root filesystem"
        );
        assert_eq!(
            mount_for_path(&unlisted.join("rocm-sdk.tar.gz")),
            None,
            "a path on an unlisted filesystem must report unknown, not another mount's space"
        );
        // Failing open is the point: unknown space must not refuse the install.
        ensure_space_for(
            "download the SDK tarball",
            &unlisted.join("rocm-sdk.tar.gz"),
            u64::MAX,
        )
        .expect("an unresolvable filesystem must never block");
    }

    #[test]
    fn verbatim_windows_prefixes_are_stripped_before_matching() {
        // `canonicalize` yields `\\?\C:\...` on Windows, whose Prefix variant
        // never equals a mount point's `C:\`. Exercised as pure string handling
        // so the comparison is covered on every platform.
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\C:\Users\rocm")),
            PathBuf::from(r"C:\Users\rocm")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\UNC\server\share\rocm")),
            PathBuf::from(r"\\server\share\rocm")
        );
        // A path with no verbatim prefix is untouched, including on Unix.
        assert_eq!(
            strip_verbatim_prefix(Path::new("/home/user")),
            PathBuf::from("/home/user")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"C:\Users")),
            PathBuf::from(r"C:\Users")
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_mount_selection_matches_a_canonicalized_path() {
        // The end-to-end shape of #2: a canonicalized (verbatim) path against a
        // mount table spelled the way the platform reports it, plus the
        // case-insensitivity Windows volumes require.
        let mounts = vec![(PathBuf::from(r"C:\"), 42), (PathBuf::from(r"D:\Data"), 7)];
        assert_eq!(
            select_mount(Path::new(r"\\?\C:\Users\rocm\cache"), &mounts),
            Some((PathBuf::from(r"C:\"), 42))
        );
        assert_eq!(
            select_mount(Path::new(r"\\?\D:\data\rocm"), &mounts),
            Some((PathBuf::from(r"D:\Data"), 7))
        );
    }

    #[test]
    fn subprocess_enospc_output_is_recognized() {
        // `tar` failures arrive as stderr text, not an io::Error.
        assert!(output_reports_full_disk(
            "tar: /install/lib/libfoo.so: Cannot write: No space left on device"
        ));
        assert!(output_reports_full_disk("write error: ENOSPC"));
        assert!(output_reports_full_disk("tar: Disk quota exceeded"));
        assert!(!output_reports_full_disk(
            "tar: /cache/x.tar.gz: Cannot open: Permission denied"
        ));
    }

    #[test]
    fn subprocess_full_disk_error_replaces_only_enospc_failures() {
        let mapped = subprocess_full_disk_error(
            "tar: Cannot write: No space left on device",
            Path::new("/install/rocm"),
        )
        .expect("an ENOSPC subprocess failure must be recognized");
        let text = format!("{mapped:#}");
        assert!(text.contains("ran out of disk space"), "{text}");
        assert!(text.contains("/install/rocm"), "{text}");
        assert!(!text.contains("No space left on device"), "{text}");
        assert!(
            subprocess_full_disk_error("tar: Permission denied", Path::new("/install/rocm"))
                .is_none()
        );
    }

    #[test]
    fn map_write_error_explains_a_full_disk() {
        let error = std::io::Error::from(std::io::ErrorKind::StorageFull);
        let mapped = map_write_error(error, Path::new("/cache/rocm.tar.gz"));
        let text = format!("{mapped:#}");
        assert!(text.contains("ran out of disk space"), "{text}");
        assert!(text.contains("/cache/rocm.tar.gz"), "{text}");
        assert!(!text.contains("StorageFull"), "{text}");
    }

    #[test]
    fn map_write_error_passes_other_errors_through() {
        let error = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let mapped = map_write_error(error, Path::new("/cache/rocm.tar.gz"));
        let text = format!("{mapped:#}");
        assert!(
            text.contains("failed to write /cache/rocm.tar.gz"),
            "{text}"
        );
        assert!(!text.contains("ran out of disk space"), "{text}");
    }

    #[test]
    fn warn_if_low_space_returns_a_warning_not_an_error_for_huge_estimates() {
        // An absurd estimate on a real path either warns (space known) or is
        // silent (space unknown) — it must never be treated as fatal. The
        // per-branch assertions live in `low_space_warning_fires_only_on_a_real_shortfall`,
        // which drives both outcomes deterministically; this one guards the
        // signature: it returns rather than erroring.
        let temp = std::env::temp_dir();
        let warning = warn_if_low_space("extract the SDK", &temp, u64::MAX);
        assert_eq!(
            warning.is_some(),
            available_space_for_path(&temp).is_some(),
            "a resolvable filesystem must warn on a u64::MAX estimate, and an \
             unresolvable one must stay silent"
        );
    }
}
