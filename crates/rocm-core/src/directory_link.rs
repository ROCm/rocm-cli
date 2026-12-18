// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Test support: planting a Windows directory symlink or junction fixture.
//!
//! [`plant_directory_symlink_or_junction`] is the one place that knows how to
//! create the link a Windows uninstall test removes: a real directory
//! symlink where the host grants `SeCreateSymbolicLinkPrivilege`, falling
//! back to a junction (`mklink /J`) on *any* `symlink_dir` failure — most
//! often no privilege (common on self-hosted CI runners), but also a link
//! that already exists, a missing parent, or a target that is a file.
//! [`plant_directory_junction`] plants the junction unconditionally, so
//! junction removal stays covered even on a host where the symlink attempt
//! would have succeeded.
//!
//! Most Windows directory-link test fixtures in this repo plant their link
//! through one of these two functions: `apps/rocm`'s `uninstall_plan.rs`
//! unit tests, the `tests/e2e-cucumber` suite's `link_directory` (used both
//! by its own uninstall-scenario fixtures and, through `use_shared_runtimes`,
//! to opt a scenario into the shared managed-runtime tree) and the lemonade
//! engine's junction rejection test. The one known exception is
//! `tests/e2e-cucumber/src/shared_runtime.rs`'s `try_dir_symlink`, which
//! deliberately narrows to the no-privilege case and skips rather than
//! falls back to a junction — see its own doc comment for why. That is
//! stated as "most", not a fixed list of call sites: naming every caller
//! here would go stale the moment a new one is added in a change that does
//! not also edit this comment. Sharing it here, gated behind `test-support`
//! like the rest of this module's neighbors, means a change to how the
//! fallback behaves is made once rather than drifting between copies.
//!
//! Compiled only for this crate's own tests and under the `test-support`
//! feature, which a dependent crate enables from its `[dev-dependencies]`
//! entry (see that feature's doc comment in `Cargo.toml`), so it is absent
//! from every shipped build. The module itself already carries that gate
//! (`lib.rs`'s `pub mod directory_link;`), so the Windows-only functions
//! below need only `#[cfg(windows)]`.
//!
//! The one thing a unit test genuinely cannot force is the fallback arm's
//! usual *trigger*: revoking `SeCreateSymbolicLinkPrivilege` from a test
//! process is not something `std` exposes. What a unit test both can and
//! does cover is the arm's combined-error message on a double failure —
//! [`combine_symlink_and_junction_errors`] is kept pure and out from under
//! `#[cfg(windows)]` for exactly that, and its own test below drives it with
//! synthetic errors rather than a real privilege-denied host.

#[cfg(any(windows, test))]
use std::io;
#[cfg(windows)]
use std::path::Path;
#[cfg(windows)]
use std::process::Stdio;

/// Plants `link` as a directory symlink to `target`, falling back to a
/// junction when the symlink attempt fails.
///
/// The symlink attempt's own error is carried into the error returned when
/// the junction fallback *also* fails, so a double failure names the real
/// first cause (link already exists, parent missing, target is a file —
/// not only "no privilege") rather than only the junction command's exit
/// status.
#[cfg(windows)]
#[doc(hidden)]
pub fn plant_directory_symlink_or_junction(target: &Path, link: &Path) -> io::Result<()> {
    match std::os::windows::fs::symlink_dir(target, link) {
        Ok(()) => Ok(()),
        Err(symlink_error) => plant_directory_junction(target, link).map_err(|junction_error| {
            combine_symlink_and_junction_errors(symlink_error, junction_error)
        }),
    }
}

/// Plants `link` as a directory junction to `target` unconditionally, via
/// `mklink /J` — the one fallback [`plant_directory_symlink_or_junction`]
/// already uses, exposed on its own so a caller can force junction coverage
/// even on a host where the symlink attempt would have succeeded.
///
/// `cmd`'s stdin is nulled; stdout and stderr are both piped rather than
/// inherited or nulled, so planting a fixture does not spill `mklink`'s
/// "Junction created for ..." line into a test run's output on success, and
/// on failure both are folded into the returned error — `mklink` is a
/// `cmd.exe` built-in whose own error text is not documented to land on one
/// stream rather than the other, so capturing only one risked silently
/// losing it depending on which.
#[cfg(windows)]
#[doc(hidden)]
pub fn plant_directory_junction(target: &Path, link: &Path) -> io::Result<()> {
    let output = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    if output.status.success() {
        Ok(())
    } else {
        let mut said = String::from_utf8_lossy(&output.stdout).into_owned();
        said.push_str(&String::from_utf8_lossy(&output.stderr));
        let said = said.trim();
        Err(io::Error::other(if said.is_empty() {
            format!("mklink /J exited with {}", output.status)
        } else {
            format!("mklink /J exited with {}: {said}", output.status)
        }))
    }
}

/// Combines a failed `symlink_dir` attempt with a failed `mklink /J`
/// fallback into the one error [`plant_directory_symlink_or_junction`]
/// returns, naming both causes rather than only the junction command's exit
/// status. Plain string formatting over two [`io::Error`]s, callable without
/// `windows::fs::symlink_dir` so the test below runs on every host this
/// crate's own tests run on — but still `#[cfg(any(windows, test))]` rather
/// than unconditional: built as a normal `test-support` dependency for a
/// *downstream* crate's tests on a non-Windows host, this crate's own `test`
/// cfg is not set and [`plant_directory_symlink_or_junction`] (its only
/// caller there) does not exist either, so an unconditional definition would
/// be dead code in exactly that configuration.
#[cfg(any(windows, test))]
fn combine_symlink_and_junction_errors(
    symlink_error: io::Error,
    junction_error: io::Error,
) -> io::Error {
    io::Error::other(format!(
        "symlink_dir failed ({symlink_error}) and the mklink /J fallback also failed: {junction_error}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The double-failure message names both the symlink attempt's own
    /// error and the junction fallback's, each as the real first cause
    /// rather than only the junction command's exit status — the one
    /// property of `plant_directory_symlink_or_junction`'s fallback arm a
    /// unit test can force on any host, since forcing the arm itself needs a
    /// host that denies `SeCreateSymbolicLinkPrivilege`. Asserts the exact
    /// message, not merely that each fragment appears somewhere in it, so
    /// swapping which error is reported as the symlink's and which as the
    /// junction's — which two separate `.contains` checks would not catch —
    /// turns this red.
    #[test]
    fn combined_error_names_both_failures() {
        let symlink_error = io::Error::new(io::ErrorKind::AlreadyExists, "link already exists");
        let junction_error = io::Error::new(
            io::ErrorKind::PermissionDenied,
            "mklink /J exited with exit code: 1",
        );
        let combined = combine_symlink_and_junction_errors(symlink_error, junction_error);
        assert_eq!(
            combined.to_string(),
            "symlink_dir failed (link already exists) and the mklink /J fallback also failed: \
             mklink /J exited with exit code: 1"
        );
    }

    /// `plant_directory_junction` surfaces what `mklink` actually said on a
    /// real, deterministic failure, not only its exit status: a plain file
    /// already at `link` makes `mklink /J` refuse unconditionally, on any
    /// Windows host and whichever privileges it grants, so this does not
    /// need the one trigger (`SeCreateSymbolicLinkPrivilege` denied) a unit
    /// test cannot force. Asserted against the stable `mklink /J exited
    /// with` prefix and the presence of captured output, not against
    /// mklink's own refusal wording, which is localized and would not hold
    /// on a non-English Windows host. The captured-output check cannot be a
    /// plain "something follows the prefix": `{status}`'s own `Display` on
    /// Windows already renders as `exit code: N`, which is non-empty with or
    /// without any captured output. Instead this counts colons -- one from
    /// `{status}` itself, a second only from the `: {said}` separator the
    /// non-empty-`said` branch adds -- so two colons, with non-blank text
    /// after the last one, can only happen if `said` actually reached the
    /// message.
    #[cfg(windows)]
    #[test]
    fn plant_directory_junction_reports_what_mklink_said() {
        let root = crate::test_scratch::TestRoot::new("directory-link-mklink-said");
        let target = root.path().join("target");
        std::fs::create_dir_all(&target).unwrap();
        let link = root.path().join("link");
        // Already a plain file, not absent and not a directory: `mklink /J`
        // refuses rather than creating the junction, regardless of host
        // privilege, with Windows' own "Cannot create a file when that file
        // already exists." text.
        std::fs::write(&link, b"not a junction").unwrap();

        let error = plant_directory_junction(&target, &link).unwrap_err();
        let message = error.to_string();

        assert!(message.starts_with("mklink /J exited with"), "{message}");
        assert!(
            message.matches(':').count() >= 2,
            "expected both the exit status's own colon and the captured-output \
             separator's: {message}"
        );
        assert!(
            !message.rsplit(':').next().unwrap_or("").trim().is_empty(),
            "mklink's own diagnostic text was not captured and folded into the error: {message}"
        );
    }
}
