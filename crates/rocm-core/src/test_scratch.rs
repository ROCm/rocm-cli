// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! How tests name their scratch files and directories so no two calls collide.
//!
//! Shared by this crate's tests and by the tests of the crates that enable the
//! `test-support` feature, so the scheme is not copied into each.
//!
//! Compiled only for this crate's own tests and under the `test-support`
//! feature, which a dependent crate enables from its `[dev-dependencies]`
//! entry, so it is absent from every shipped build.

use crate::unix_time_millis;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// A name suffix no other call in this test process returns, shaped
/// `<pid>-<millis>-<counter>`.
///
/// Test scratch paths are named `<label>-<suffix>`. The pid separates
/// processes and the timestamp keeps names readable across runs, but neither
/// separates two tests in one process: `cargo test` runs them on parallel
/// threads, and two that start in the same millisecond with the same label got
/// the same root, so one test's cleanup deleted the other's files. The counter
/// is per-process and monotonic, so no two calls here can agree.
pub fn unique_suffix() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    format!(
        "{}-{}-{}",
        std::process::id(),
        unix_time_millis(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

/// The last `<this pid>-<number>-<number>` run that `text` holds as three
/// `-`-separated fields, the last number optionally followed by a
/// `.extension`, as `(pid, millis, counter)`. A [`unique_suffix`] has that
/// shape, and so does any other name built the same way.
fn embedded_suffix(text: &str) -> Option<(u32, u128, u64)> {
    let fields: Vec<&str> = text.split('-').collect();
    fields.windows(3).rev().find_map(|window| {
        let pid: u32 = window[0].parse().ok()?;
        let millis = window[1].parse().ok()?;
        let counter_field = window[2]
            .split_once('.')
            .map_or(window[2], |(head, _)| head);
        let counter = counter_field.parse().ok()?;
        (pid == std::process::id()).then_some((pid, millis, counter))
    })
}

/// The counter `embedded_suffix` reads from the last path component of `root`
/// that holds a run of that shape.
fn suffix_counter(root: &Path) -> Option<u64> {
    root.components()
        .rev()
        .filter_map(|component| component.as_os_str().to_str())
        .find_map(embedded_suffix)
        .map(|(_, _, counter)| counter)
}

/// Check that `make_root` gives every call its own root.
///
/// Called from many threads at once, no two roots may be equal. Called twice
/// on this thread, some path component of each root must hold a run shaped
/// like a [`unique_suffix`] from this process (as `embedded_suffix` reads it)
/// whose counter rises between the two.
///
/// The removal ignores errors, so a `make_root` that only names a path and
/// creates nothing can be checked too.
pub fn assert_each_call_gets_its_own_root(make_root: impl Fn() -> PathBuf + Sync) {
    const CALLERS: usize = 16;
    let start = std::sync::Barrier::new(CALLERS);
    let roots: Vec<PathBuf> = std::thread::scope(|scope| {
        let callers: Vec<_> = (0..CALLERS)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    make_root()
                })
            })
            .collect();
        callers
            .into_iter()
            // Re-raise a caller's own panic rather than `expect`, which the
            // workspace's `expect_used` lint rejects here: under the
            // `test-support` feature this module is built as library code.
            .map(|caller| {
                caller
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    for root in &roots {
        let _ = std::fs::remove_dir_all(root);
    }
    let distinct: std::collections::HashSet<_> = roots.iter().collect();
    assert_eq!(
        distinct.len(),
        CALLERS,
        "two calls with one label must not share a root"
    );

    let first = make_root();
    let second = make_root();
    let _ = std::fs::remove_dir_all(&first);
    let _ = std::fs::remove_dir_all(&second);
    let counter = |root: &Path| {
        suffix_counter(root).unwrap_or_else(|| {
            panic!(
                "no component of {} holds a <pid>-<number>-<number> run from this \
                 process, the shape of a unique_suffix()",
                root.display()
            )
        })
    };
    let (first_count, second_count) = (counter(&first), counter(&second));
    assert!(
        second_count > first_count,
        "the <pid>-<number>-<number> run's counter did not rise from {} to {}",
        first.display(),
        second.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_suffix_never_repeats_within_a_process() {
        const CALLERS: usize = 16;
        const CALLS_EACH: usize = 4;
        let start = std::sync::Barrier::new(CALLERS);
        let suffixes: Vec<String> = std::thread::scope(|scope| {
            let callers: Vec<_> = (0..CALLERS)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        (0..CALLS_EACH).map(|_| unique_suffix()).collect::<Vec<_>>()
                    })
                })
                .collect();
            callers
                .into_iter()
                .flat_map(|caller| caller.join().expect("a caller panicked"))
                .collect()
        });
        let distinct: std::collections::HashSet<_> = suffixes.iter().collect();
        assert_eq!(
            distinct.len(),
            CALLERS * CALLS_EACH,
            "two calls must never share a suffix"
        );
    }

    /// Each field of the suffix holds what it claims. The pid is what keeps two
    /// test processes apart, since the counter restarts in every process and
    /// nextest runs each test in a process of its own.
    #[test]
    fn unique_suffix_is_pid_then_current_millis_then_a_rising_counter() {
        let fields = |suffix: &str| {
            assert_eq!(
                suffix.split('-').count(),
                3,
                "a suffix has three fields: {suffix}"
            );
            embedded_suffix(suffix)
                .unwrap_or_else(|| panic!("{suffix} is not this process's pid, millis, counter"))
        };

        let before = unix_time_millis();
        let first = unique_suffix();
        let second = unique_suffix();
        let after = unix_time_millis();
        let (pid, millis, first_count) = fields(&first);
        let (_, _, second_count) = fields(&second);

        assert_eq!(pid, std::process::id(), "suffix: {first}");
        assert!(
            (before..=after).contains(&millis),
            "the second field of {first} is not the current time ({before}..={after})"
        );
        assert!(
            second_count > first_count,
            "the counter did not rise from {first} to {second}"
        );
    }

    #[test]
    fn assert_each_call_gets_its_own_root_accepts_the_suffix_on_a_parent_directory() {
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir()
                .join(format!("rocm-core-test-scratch-parent-{}", unique_suffix()))
                .join("file.toml")
        });
    }

    /// Distinct on every thread, so the concurrent part passes; the same on
    /// one thread, which only the deterministic part sees.
    #[test]
    #[should_panic(expected = "holds a <pid>-<number>-<number> run from this process")]
    fn assert_each_call_gets_its_own_root_fails_a_root_keyed_on_the_thread() {
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir().join(format!(
                "rocm-core-test-scratch-thread-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ))
        });
    }

    // The fixtures below, up to the shared-root one at the end, are distinct on
    // every thread, so the concurrent part always passes and each one tests a
    // branch of the deterministic part.

    /// The pid and a nanosecond clock, as roots were once named. The thread id
    /// after them keeps every thread's root distinct (nanoseconds alone
    /// repeated across threads in about 4% of runs, which panicked in the
    /// concurrent part with another message), and it is not a number, so no
    /// `<pid>-<number>-<number>` run is found: this pins that the counter
    /// field must parse.
    #[test]
    #[should_panic(expected = "holds a <pid>-<number>-<number> run from this process")]
    fn assert_each_call_gets_its_own_root_fails_a_pid_and_nanosecond_root() {
        assert_each_call_gets_its_own_root(|| {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos());
            std::env::temp_dir().join(format!(
                "rocm-core-test-scratch-nanos-{}-{nanos}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ))
        });
    }

    /// A rising counter after the pid, but a thread id where the middle number
    /// belongs: this pins that the middle field must parse.
    #[test]
    #[should_panic(expected = "holds a <pid>-<number>-<number> run from this process")]
    fn assert_each_call_gets_its_own_root_fails_a_non_numeric_middle_field() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir().join(format!(
                "rocm-core-test-scratch-middle-{}-{:?}-{}",
                std::process::id(),
                std::thread::current().id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ))
        });
    }

    /// A real suffix that does not change between calls on one thread: the
    /// counter must rise, not just be present.
    #[test]
    #[should_panic(expected = "counter did not rise")]
    fn assert_each_call_gets_its_own_root_fails_a_suffix_reused_on_a_thread() {
        thread_local! {
            static ONCE_PER_THREAD: String = unique_suffix();
        }
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir().join(format!(
                "rocm-core-test-scratch-reused-{}",
                ONCE_PER_THREAD.with(Clone::clone)
            ))
        });
    }

    /// Suffix-shaped and rising, but with another process's pid.
    #[test]
    #[should_panic(expected = "holds a <pid>-<number>-<number> run from this process")]
    fn assert_each_call_gets_its_own_root_fails_another_process_pid() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir().join(format!(
                "rocm-core-test-scratch-foreign-{}-{}-{}",
                std::process::id().wrapping_add(1),
                unix_time_millis(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ))
        });
    }

    /// The last suffix-shaped run in a component is the one read: an earlier,
    /// constant `<pid>-0-0` in the label does not count.
    #[test]
    fn assert_each_call_gets_its_own_root_reads_the_last_suffix_in_a_component() {
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir().join(format!(
                "rocm-core-test-scratch-numbered-{}-0-0-{}",
                std::process::id(),
                unique_suffix()
            ))
        });
    }

    /// The last component holding a suffix is the one read: a constant
    /// `<pid>-0-0` on a parent directory does not count.
    #[test]
    fn assert_each_call_gets_its_own_root_reads_the_last_component_with_a_suffix() {
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir()
                .join(format!(
                    "rocm-core-test-scratch-fixed-{}-0-0",
                    std::process::id()
                ))
                .join(format!("run-{}", unique_suffix()))
        });
    }

    /// A file name with an extension after the suffix.
    #[test]
    fn assert_each_call_gets_its_own_root_accepts_an_extension_after_the_suffix() {
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir().join(format!(
                "rocm-core-test-scratch-extension-{}.json",
                unique_suffix()
            ))
        });
    }

    #[test]
    #[should_panic(expected = "two calls with one label must not share a root")]
    fn assert_each_call_gets_its_own_root_fails_when_calls_share_a_root() {
        // Names a path and creates nothing, so the assertion's cleanup has
        // nothing to remove.
        assert_each_call_gets_its_own_root(|| {
            std::env::temp_dir().join("rocm-core-test-scratch-shared-root-never-created")
        });
    }
}
