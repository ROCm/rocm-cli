// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! One combinator for "try the common removal syscall, fall back to the one
//! Windows needs for a directory symlink or junction" — shared by
//! [`crate::uninstall_plan::remove_path`] and `crate::comfyui::source_swap`'s
//! `remove_path_io`, neither of which depends on the other: it lives apart
//! from both so a removal fix in one domain reaches the other too, instead of
//! each keeping its own copy.

use std::io;

/// Runs `first`, and only on failure runs `fallback`. If *both* fail, keeps
/// `first`'s own error rather than `fallback`'s. Both current callers pass
/// `fs::remove_file`/`fs::remove_dir`: `remove_file` unlinks a file or any
/// symlink on Unix, but on Windows it is `DeleteFileW`, which rejects a
/// directory symlink or junction — those need `remove_dir`
/// (`RemoveDirectoryW`) instead, and it removes only the link itself rather
/// than recursing into the target. Trying the common case first rather than
/// branching on OS means a double failure is possible, and on Unix the kept
/// error is almost always the real one: `remove_file` only reaches the
/// fallback on a genuine failure (permission, a missing parent), and
/// `remove_dir`'s second failure is usually just "not a directory" once the
/// first has already failed. On Windows, where the fallback exists at all
/// because `DeleteFileW` structurally rejects a directory symlink or
/// junction, a double failure instead surfaces that structural rejection
/// rather than whatever really stopped `remove_dir` (a sharing violation,
/// say) — a real, narrower tradeoff than the Unix case, accepted here for one
/// error from one call rather than combining both the way
/// `rocm_core::directory_link::combine_symlink_and_junction_errors` does for
/// its own double failure (that one is test-support for a fixture still being
/// planted, not a real removal already underway).
///
/// Kept generic over two closures rather than inlined at either call site so
/// a unit test can drive it with synthetic, distinguishable errors
/// (`double_failure_keeps_the_first_error`) instead of forcing a double
/// failure on a real filesystem: one common way to force one — a parent
/// directory with no write permission — denies `first`'s syscall (`unlink`)
/// and `fallback`'s (`rmdir`) alike, with the identical
/// `EACCES`/`PermissionDenied` (both need write and execute permission on the
/// parent directory, per POSIX), so a test that forced the double failure
/// that way could not tell a correct result from the bug it exists to catch
/// (swapping which side's error survives). `directory_link`'s own module doc
/// describes an analogous testability gap for a different reason — revoking
/// `SeCreateSymbolicLinkPrivilege` from a test process "is not something
/// `std` exposes" — and solves it the same way:
/// `combine_symlink_and_junction_errors` is a pure helper its own test drives
/// with synthetic errors rather than a real privilege-denied host.
pub(crate) fn first_then_on_failure(
    first: impl FnOnce() -> io::Result<()>,
    fallback: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    first().or_else(|error| fallback().map_err(|_| error))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keeps `first`'s own error when *both* `first` and `fallback` fail —
    /// the branch `uninstall_plan.rs`'s Windows link-removal test never
    /// reaches, because there `remove_file` (`first`) always fails and
    /// `remove_dir` (`fallback`) always succeeds, so only the fallback's own
    /// success is ever seen, not a double failure. Drives
    /// `first_then_on_failure` directly with two synthetic errors of
    /// different kinds, so the assertion actually distinguishes them.
    #[test]
    fn double_failure_keeps_the_first_error() {
        let result = first_then_on_failure(
            || {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "first failed",
                ))
            },
            || {
                Err(io::Error::new(
                    io::ErrorKind::NotADirectory,
                    "fallback failed",
                ))
            },
        );
        let error = result.expect_err("both first and fallback failed");
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(error.to_string(), "first failed");
    }

    /// Never calls `fallback` when `first` succeeds — the common case on
    /// every platform. A `fallback` that also happened to succeed would look
    /// the same from the outside, so only a `fallback` that panics (like this
    /// one) can tell the two apart.
    #[test]
    fn first_then_on_failure_does_not_call_fallback_on_success() {
        let result =
            first_then_on_failure(|| Ok(()), || panic!("fallback ran after first succeeded"));
        result.expect("first succeeded");
    }

    /// Recovers when `first` fails and `fallback` succeeds — the ROCMAI-709
    /// rescue itself (`remove_file` rejects a Windows directory symlink or
    /// junction, `remove_dir` then removes it), and the one branch neither
    /// test above exercises: both stay green if the whole function is
    /// replaced with `let _ = fallback; first()`, which drops the fallback
    /// and would make every Windows directory-link removal fail outright.
    #[test]
    fn first_then_on_failure_recovers_when_fallback_succeeds() {
        let result = first_then_on_failure(
            || {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "first failed",
                ))
            },
            || Ok(()),
        );
        result.expect("fallback should have recovered");
    }
}
