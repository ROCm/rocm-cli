// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Best-effort directory sizing, shared by `rocm storage`'s report and the
//! uninstall review. It lives apart from both so neither has to depend on the
//! other: the uninstall plan is what `rocm storage` builds on, not the reverse.

use std::path::Path;

/// Result of walking one directory tree.
///
/// `complete` is false when any entry below the root could not be read. A
/// partial or failed measurement is never an error: a user who is out of disk
/// needs the rest of the report more than they need strictness (same tolerant
/// posture as `prune_old_logs`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Measurement {
    pub bytes: u64,
    pub complete: bool,
}

impl Measurement {
    /// Nothing was read: `measure_path` reports a root it could not open at all
    /// as an incomplete zero. A report must not word that as "0 bytes or more",
    /// which claims a reading it never had.
    pub(crate) const fn nothing_read(self) -> bool {
        !self.complete && self.bytes == 0
    }
}

/// Walk `path` and total the apparent size of every regular file below it.
///
/// Symlinks *below* the root are counted as their own (tiny) size and never
/// followed, so a symlinked-in model folder is not attributed to the runtime
/// that points at it. The root itself is resolved with `metadata` rather than
/// `symlink_metadata`: relocating a cache to a bigger disk by symlinking it is
/// normal, and measuring the link instead of its target reported a multi-gigabyte
/// cache as a few bytes, marked complete. This also keeps sizing consistent with
/// the `Path::exists` gates in `PathUsage::measure` and `build_report` in
/// `storage.rs`, which follow the link too.
pub(crate) fn measure_path(path: &Path) -> Measurement {
    let Ok(metadata) = std::fs::metadata(path) else {
        return Measurement {
            bytes: 0,
            complete: false,
        };
    };
    if !metadata.is_dir() {
        return Measurement {
            bytes: metadata.len(),
            complete: true,
        };
    }

    let mut total = 0_u64;
    let mut complete = true;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            complete = false;
            continue;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                complete = false;
                continue;
            };
            let Ok(metadata) = entry
                .metadata()
                .or_else(|_| entry.path().symlink_metadata())
            else {
                complete = false;
                continue;
            };
            if metadata.is_dir() && !metadata.is_symlink() {
                stack.push(entry.path());
            } else {
                total = total.saturating_add(metadata.len());
            }
        }
    }
    Measurement {
        bytes: total,
        complete,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measuring_a_missing_path_reports_an_incomplete_zero() {
        let measurement = measure_path(Path::new("definitely-not-here-rocm-storage"));
        assert_eq!(
            measurement,
            Measurement {
                bytes: 0,
                complete: false
            }
        );
    }

    /// A symlinked cache used to measure as the length of the link itself —
    /// about 17 bytes, reported as a complete measurement — which is exactly
    /// backwards for the caches this feature exists to surface.
    #[cfg(unix)]
    #[test]
    fn measuring_a_symlinked_directory_reports_the_target_size() {
        let root = crate::test_support::TestRoot::new("disk-usage-symlink");
        let target = root.join("real-cache");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("payload.bin"), vec![0_u8; 4096]).unwrap();
        let cache = root.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let link = cache.join("linked");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let measurement = measure_path(&link);

        assert!(
            measurement.bytes >= 4096,
            "a symlinked cache must measure its target, got {measurement:?}"
        );
        assert!(measurement.complete);

        // Symlinks *below* the root are still counted as themselves and never
        // followed, so a linked-in model folder is not attributed to the
        // runtime pointing at it.
        let runtime_root = root.join("runtime");
        std::fs::create_dir_all(&runtime_root).unwrap();
        std::os::unix::fs::symlink(&target, runtime_root.join("models")).unwrap();
        assert!(measure_path(&runtime_root).bytes < 4096);
    }
}
