// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Subprocess and file-read helpers for the host probes.
//!
//! [`run`]/[`run_with_env`] run a command under a timeout and never panic, `which`
//! resolves a program on `PATH` without executing it (`which_in` is the same
//! lookup over a `PATH` the caller gives, and the one item here that the crate
//! root re-exports), and [`read_text`]/[`read_host_text`] read a file as a
//! possibly-empty string. They sit apart from [`crate::examine`] so `fix` and
//! `host_gpu` can reach them without importing the module that owns the
//! `Examination` document.
//!
//! The subprocess modules import in one direction: [`crate::command_capture`]
//! (the carrier) imports neither of the others, [`crate::process`] imports the
//! carrier, and this module imports both. Nothing in `process` or
//! `command_capture` imports this module; `xtask`'s `module_import_contract.rs`
//! keeps it so.

use crate::command_capture::{CommandCapture, CommandOutcome};
use crate::process::run_bounded;
use crate::runtime_is_windows;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// Run a command with a timeout and say how it ended.
///
/// A thin wrapper over [`run_bounded`]: the executor drains both pipes as bytes
/// (so one stray byte cannot empty a capture, which would read downstream as
/// "the command printed nothing") and bounds the wait. What comes back is its
/// [`CommandCapture`]: [`CommandCapture::outcome`] is how the run ended (a
/// program that is not there, a timeout and a failure to wait are each their own
/// [`CommandOutcome`]), [`CommandCapture::succeeded`] asks whether it exited `0`,
/// and the streams hold what arrived, a timeout's partial output included.
pub(crate) fn run(program: &str, args: &[&str], timeout: Duration) -> CommandCapture {
    run_with_env(program, args, &[], timeout)
}

/// [`run`] with extra environment variables overlaid on the inherited ones.
pub(crate) fn run_with_env(
    program: &str,
    args: &[&str],
    envs: &[(String, OsString)],
    timeout: Duration,
) -> CommandCapture {
    let mut command = Command::new(program);
    command
        .args(args)
        .envs(envs.iter().map(|(key, value)| (key, value)));
    run_bounded(command, timeout, "process")
}

/// The exit status the examination's `exited rc=N` and `error rc=N` notes have
/// always spelled for a finished run: the exit code when there is one, `-1` for
/// a child killed by a signal, `124` for a timeout or a failure to wait, and
/// `127` for a program that could not be started.
///
/// Only for the notes that print the number, so their text stays what it was; a
/// caller that decides on how a run ended reads [`CommandCapture::outcome`],
/// which tells a failure to wait from a timeout and a program that could not be
/// started from one that exited `127`.
#[must_use]
pub(crate) const fn reported_rc(outcome: CommandOutcome) -> i32 {
    match outcome {
        CommandOutcome::Exited(code) => code,
        CommandOutcome::Signaled(_) => -1,
        CommandOutcome::TimedOut | CommandOutcome::WaitFailed => 124,
        CommandOutcome::NotFound | CommandOutcome::SpawnFailed(_) => 127,
    }
}

/// Words for how a run that did not exit `0` ended, led by `program`'s name: a
/// timeout is a different fact from a non-zero exit, a failed wait or a program
/// that could not be started, and a probe that records any of them says which.
///
/// `timeout` is the limit the run was given, named only for a timeout.
///
/// The words are the ones the Linux fact probes' entries already used. `rocm fix`
/// words the same outcomes for a step that may have changed something
/// (`outcome_phrase` in `fix/consent.rs`: "timed out after 60s and was stopped",
/// "exited 3"), and its tests and the messages users see pin those, so the two do
/// not share one function.
#[must_use]
pub(crate) fn ended_phrase(program: &str, outcome: CommandOutcome, timeout: Duration) -> String {
    match outcome {
        CommandOutcome::TimedOut => format!("{program} timed out after {} s", timeout.as_secs()),
        CommandOutcome::WaitFailed => format!("{program} could not be waited for"),
        CommandOutcome::Signaled(_) => format!("{program} was killed by a signal"),
        CommandOutcome::NotFound | CommandOutcome::SpawnFailed(_) => {
            format!("{program} could not be started")
        }
        CommandOutcome::Exited(_) => format!("{program} returned non-zero"),
    }
}

/// Run a command whose output is UTF-16LE, as `wsl.exe`'s is, and return its
/// capture with the decoded stdout.
///
/// Decoding is by declaration, not detection. Sniffing the encoding cannot work
/// here: UTF-16LE text in a Latin or Cyrillic script is made entirely of bytes
/// below 0x80, so it is *valid UTF-8* and decodes without error straight into
/// mojibake — no NUL-density or validity test can tell the two apart. The one
/// reliable fact is which program produced the bytes.
///
/// The text is the only part of the capture the decoding changes, so it is
/// returned beside it. The capture's own `stdout` is those bytes read as UTF-8,
/// which for this program is not text: read the decoded string, and the capture
/// for [`CommandCapture::outcome`] and [`CommandCapture::incomplete_output_note`].
pub(crate) fn run_utf16le(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> (CommandCapture, String) {
    let capture = run(program, args, timeout);
    let text = decode_utf16le(&capture.stdout_raw);
    (capture, text)
}

pub(crate) fn decode_utf16le(bytes: &[u8]) -> String {
    let body = bytes.strip_prefix(&[0xFF, 0xFE]).unwrap_or(bytes);
    // `chunks_exact` drops a trailing odd byte rather than panicking on it.
    let units: Vec<u16> = body
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    String::from_utf16_lossy(&units)
}

pub(crate) fn read_text(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// [`read_text`] for an absolute host path, read where [`crate::host_path`]
/// says the host is.
pub(crate) fn read_host_text(path: &str) -> String {
    std::fs::read_to_string(crate::host_path(path)).unwrap_or_default()
}

/// Whether `program` is installed, by `PATH` lookup plus a few fixed Windows
/// locations (best-effort, no execution).
///
/// The one PATH lookup of the host probes: the examination stack's capability
/// checks and the summary stack's WSL facts both ask it, so a tool reads as
/// installed or not the same way in every part of `rocm examine`. It tries
/// each spelling [`tool_path_candidates`] gives, in each directory of `PATH`,
/// and answers `true` for the first one that is a file.
///
/// - An empty `PATH` entry is skipped, not read as the current directory as a
///   shell or `execvp` would. A file named like the tool in the directory the
///   CLI was started from therefore does not read as the tool being installed
///   through an empty entry, which matters for the checks that gate a
///   privileged step (`sudo`, `usermod`). An explicit `.` or other relative
///   entry is an ordinary directory and is searched. The cost is that a
///   program the CLI later starts by bare name can still resolve from the
///   current directory when `PATH` has an empty entry, because the operating
///   system resolves it, not this lookup.
/// - A `PATH` that is not valid Unicode is searched: it is split as an
///   `OsString`, and the entries that are not Unicode are looked in as they are.
/// - The directories are split the way [`std::env::split_paths`] splits them on
///   this platform, so on Windows an entry may be quoted to hold a `;`.
/// - On Windows a program without an extension is tried with every `PATHEXT`
///   entry in both cases. A name that already has an extension (`python3.11`,
///   `wsl.exe`) is tried as given and nothing else; the examination's old copy
///   also tried `.exe`, `.bat` and `.cmd` after it, and no caller passes a
///   dotted name that relied on that (`wsl.exe` is found as given).
/// - On Windows `cmd`, `pnputil` and `powershell` are also found at their fixed
///   System32 locations (`pwsh` has no fixed location: its only extra candidate
///   is the bare `pwsh.exe`). An absolute candidate is tested once as it is, not
///   joined onto each `PATH` directory, so it is found whether or not `PATH` is
///   set, on `PATH` or not: the lookup then agrees with what the capture runner,
///   which starts those locations, can run. No caller asks for those names
///   today; they stay in the shared candidate list because the runner needs
///   them and one list cannot drift from the other.
pub(crate) fn which(program: &str) -> bool {
    which_in(
        program,
        &std::env::var_os("PATH").unwrap_or_default(),
        Path::is_file,
    )
}

/// `which` over a given `PATH` value, with the caller deciding which candidate
/// counts as the tool.
///
/// For a caller outside this crate (the repository's `xtask` harness asks it
/// whether `docker` can be started) and for a test that must not set `PATH`:
/// everything `which` says about directories, empty entries, a `PATH` that is
/// not Unicode and the Windows spellings holds here, because `which` is this
/// function with the process's `PATH` and [`Path::is_file`]. `is_tool` is asked
/// about each candidate path, directories in order and within one the spellings
/// in order, and answers whether it is the tool, so a caller that needs more than
/// a file (an execute bit) says so without walking `PATH` itself.
pub fn which_in(program: &str, path: &OsStr, is_tool: impl Fn(&Path) -> bool) -> bool {
    found_in(&path_dirs(path), &tool_path_candidates(program), is_tool)
}

/// The directories of a `PATH` value, empty entries dropped.
fn path_dirs(path: &OsStr) -> Vec<PathBuf> {
    std::env::split_paths(path)
        .filter(|dir| !dir.as_os_str().is_empty())
        .collect()
}

/// Whether any of `candidates` is a file according to `is_file`.
///
/// A relative candidate is joined onto each of `dirs`: directories are tried in
/// order, and within a directory the candidates in order. An absolute candidate
/// names its own location, so it is tested once as it is, after the directories,
/// and does not depend on `dirs` at all. `is_file` is injected so a test can say
/// which files exist without a file system.
fn found_in(dirs: &[PathBuf], candidates: &[String], is_file: impl Fn(&Path) -> bool) -> bool {
    let in_a_dir = dirs.iter().any(|dir| {
        candidates
            .iter()
            .filter(|candidate| !Path::new(candidate).is_absolute())
            .any(|candidate| is_file(&dir.join(candidate)))
    });
    in_a_dir
        || candidates
            .iter()
            .map(Path::new)
            .filter(|candidate| candidate.is_absolute())
            .any(is_file)
}

/// The spellings of `program` to try, in the order to try them.
///
/// On Linux, just `program`. On Windows a program with no extension is also
/// spelled with each `PATHEXT` entry, in both cases, and `cmd`, `pnputil`,
/// `powershell` and `pwsh` add their fixed locations. Used by [`which`] and by
/// the capture runner, which starts each spelling in turn.
pub(crate) fn tool_path_candidates(program: &str) -> Vec<String> {
    path_candidates(
        program,
        runtime_is_windows(),
        std::env::var("PATHEXT").ok().as_deref(),
        &system_root_from_env(),
    )
}

/// `SystemRoot`, else `WINDIR`, else `C:\Windows`.
fn system_root_from_env() -> String {
    std::env::var("SystemRoot")
        .or_else(|_| std::env::var("WINDIR"))
        .unwrap_or_else(|_| r"C:\Windows".to_owned())
}

/// [`tool_path_candidates`] with the platform, `PATHEXT` (`None` when unset or
/// not Unicode) and system root passed in, so the Windows spellings can be
/// checked on every host.
fn path_candidates(
    program: &str,
    windows: bool,
    pathext: Option<&str>,
    system_root: &str,
) -> Vec<String> {
    if Path::new(program).extension().is_some() || !windows {
        return vec![program.to_owned()];
    }
    let mut names = vec![program.to_owned()];
    let pathext = pathext.unwrap_or(".COM;.EXE;.BAT;.CMD");
    for ext in pathext
        .split(';')
        .map(str::trim)
        .filter(|ext| !ext.is_empty())
    {
        names.push(format!("{program}{ext}"));
        names.push(format!("{program}{}", ext.to_ascii_lowercase()));
    }
    names.extend(windows_absolute_tool_candidates(program, system_root));
    names.sort();
    names.dedup();
    names
}

/// The fixed locations of the Windows tools the host probes run.
fn windows_absolute_tool_candidates(program: &str, system_root: &str) -> Vec<String> {
    let program = program.trim().to_ascii_lowercase();
    match program.as_str() {
        "cmd" | "cmd.exe" => vec![format!(r"{system_root}\System32\cmd.exe")],
        "pnputil" | "pnputil.exe" => vec![format!(r"{system_root}\System32\pnputil.exe")],
        "powershell" | "powershell.exe" => vec![
            format!(r"{system_root}\System32\WindowsPowerShell\v1.0\powershell.exe"),
            "powershell.exe".to_owned(),
        ],
        "pwsh" | "pwsh.exe" => vec!["pwsh.exe".to_owned()],
        _ => Vec::new(),
    }
}

pub(crate) const SHORT: Duration = Duration::from_secs(5);
pub(crate) const MEDIUM: Duration = Duration::from_secs(8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_output_that_is_not_utf8_is_kept_rather_than_dropped() {
        // `read_to_string` fails on invalid UTF-8, and the error was discarded --
        // so one stray byte emptied a whole capture, which every caller then read
        // as "the command printed nothing".
        let capture = run("printf", &["ok\\xffdone"], SHORT);
        if matches!(
            capture.outcome,
            CommandOutcome::NotFound | CommandOutcome::SpawnFailed(_)
        ) {
            return; // no `printf` binary on this host
        }
        let out = &capture.stdout;
        assert!(
            out.starts_with("ok") && out.ends_with("done"),
            "the undecodable byte must not take the rest of the output with it: {out:?}"
        );
    }

    fn capture_that(outcome: CommandOutcome, detail: Option<&str>) -> CommandCapture {
        CommandCapture::from_run(
            vec!["tool".to_owned()],
            outcome,
            None,
            b"out".to_vec(),
            b"err".to_vec(),
            detail.map(str::to_owned),
        )
    }

    #[test]
    fn a_finished_run_reports_the_rc_its_notes_have_always_spelled() {
        // Each outcome with the number the `rc=N` notes print for it. The number
        // is the whole translation; the bytes of the capture are not touched by it.
        let cases = [
            (CommandOutcome::Exited(0), 0),
            (CommandOutcome::Exited(3), 3),
            (CommandOutcome::Signaled(Some(9)), -1),
            (CommandOutcome::Signaled(None), -1),
            (CommandOutcome::TimedOut, 124),
            (CommandOutcome::WaitFailed, 124),
            (CommandOutcome::NotFound, 127),
            (
                CommandOutcome::SpawnFailed(std::io::ErrorKind::PermissionDenied),
                127,
            ),
        ];
        for (outcome, rc) in cases {
            assert_eq!(reported_rc(outcome), rc, "{outcome:?}");
            assert_eq!(
                capture_that(outcome, None).stdout_raw,
                b"out",
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn every_ending_has_its_own_words_led_by_the_program() {
        let limit = Duration::from_secs(7);
        let denied = std::io::ErrorKind::PermissionDenied;
        let cases = [
            (CommandOutcome::TimedOut, "tool timed out after 7 s"),
            (CommandOutcome::WaitFailed, "tool could not be waited for"),
            (
                CommandOutcome::Signaled(Some(9)),
                "tool was killed by a signal",
            ),
            (
                CommandOutcome::Signaled(None),
                "tool was killed by a signal",
            ),
            (CommandOutcome::NotFound, "tool could not be started"),
            (
                CommandOutcome::SpawnFailed(denied),
                "tool could not be started",
            ),
            (CommandOutcome::Exited(3), "tool returned non-zero"),
        ];
        for (outcome, words) in cases {
            assert_eq!(ended_phrase("tool", outcome, limit), words, "{outcome:?}");
        }
    }

    #[test]
    fn a_failure_to_wait_is_not_a_timeout_though_both_report_124() {
        // A real failure to wait cannot be provoked, so the captures are scripted.
        // The number the notes spell is the same for both, as it always was; the
        // outcome is what tells them apart, and only an exit with code 0 succeeded.
        let waited = capture_that(CommandOutcome::WaitFailed, None);
        let timed_out = capture_that(CommandOutcome::TimedOut, None);

        assert_ne!(waited.outcome, timed_out.outcome);
        assert_eq!(
            reported_rc(waited.outcome),
            reported_rc(timed_out.outcome),
            "the rc a note prints is unchanged"
        );
        assert!(!waited.succeeded() && !timed_out.succeeded());
        assert!(capture_that(CommandOutcome::Exited(0), None).succeeded());
    }

    #[test]
    fn a_pipe_that_failed_to_read_does_not_change_what_run_returns() {
        // The executor reports a read error in `detail` and keeps the bytes that
        // arrived with the child's real status, and `run` has always discarded the
        // error (`let _ = read_to_end`): the run still succeeded and has its bytes.
        let capture = capture_that(
            CommandOutcome::Exited(0),
            Some("failed to read the output: broken pipe"),
        );
        assert!(capture.succeeded());
        assert_eq!(
            (
                reported_rc(capture.outcome),
                capture.stdout_raw,
                capture.stderr_raw
            ),
            (0, b"out".to_vec(), b"err".to_vec())
        );
    }
}

/// The PATH lookup ([`which`]) and the spellings it tries
/// ([`tool_path_candidates`]), which the summary stack and the examination stack
/// share. Before they were one, each stack had its own copy and the copies
/// answered differently for an empty `PATH` entry, a `PATH` that is not Unicode
/// and the Windows spellings (see `docs/host-probing.md`, "PATH lookup"); the
/// tests here pin the one answer they now give.
///
/// The pure functions are tested on every host with the platform, `PATHEXT` and
/// the files that exist passed in. The lookup as a whole reads the process's own
/// `PATH`, and one case needs a different working directory, which a test thread
/// cannot change without disturbing every other test in the process (they spawn
/// children by bare name and call `which` themselves). So those cases run in a
/// child: this test binary again, started with the `PATH`, `PATHEXT` and working
/// directory the case needs and asked to run only
/// [`which_child_reports_its_answer`]. In a normal run that test finds no
/// program to ask about and passes without doing anything.
#[cfg(test)]
mod path_lookup_tests {
    use super::{found_in, path_candidates, path_dirs, tool_path_candidates, which, which_in};
    use std::cell::RefCell;
    use std::ffi::{OsStr, OsString};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const PROGRAM_ENV: &str = "ROCM_CORE_TEST_WHICH_PROGRAM";
    const ANSWER_PREFIX: &str = "which-answer:";
    /// A name no host has installed, so only the planted file can answer for it.
    const PROGRAM: &str = "rocm-core-which-tool";

    fn names(candidates: &[&str]) -> Vec<String> {
        candidates.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn candidates_off_windows_are_the_program_alone_whatever_pathext_says() {
        assert_eq!(
            path_candidates("tool", false, Some(".COM;.EXE"), r"C:\Windows"),
            names(&["tool"])
        );
    }

    #[test]
    fn candidates_on_windows_for_a_name_with_an_extension_are_the_name_alone() {
        // The early return also keeps the System32 spelling of `cmd.exe` out of
        // the list: only the extension-less `cmd` reaches it.
        assert_eq!(
            path_candidates("cmd.exe", true, Some(".COM;.EXE"), r"C:\Windows"),
            names(&["cmd.exe"])
        );
        assert_eq!(
            path_candidates("tool.ps1", true, Some(".PS1"), r"C:\Windows"),
            names(&["tool.ps1"])
        );
        // A dotted name is not a bare name with an unknown extension: PATHEXT is
        // not tried after it, so `python3.11` is looked for as `python3.11` only.
        // The examination's old copy also tried `.exe`, `.bat` and `.cmd`; no
        // caller passes such a name (they are all bare, or `wsl.exe`).
        assert_eq!(
            path_candidates(
                "python3.11",
                true,
                Some(".COM;.EXE;.BAT;.CMD"),
                r"C:\Windows"
            ),
            names(&["python3.11"])
        );
    }

    #[test]
    fn candidates_on_windows_try_every_pathext_entry_in_both_cases() {
        // Sorted as bytes, so the upper-case spelling of an extension comes
        // before its lower-case one, and the bare name before both. `.PS1` is
        // outside the old examination list (`.exe`, `.bat`, `.cmd`).
        assert_eq!(
            path_candidates("tool", true, Some(".COM;.EXE;.PS1"), r"C:\Windows"),
            names(&[
                "tool", "tool.COM", "tool.EXE", "tool.PS1", "tool.com", "tool.exe", "tool.ps1",
            ])
        );
    }

    #[test]
    fn candidates_on_windows_trim_pathext_entries_and_skip_empty_ones() {
        assert_eq!(
            path_candidates("tool", true, Some(" .BAT ;; ;.CMD;"), r"C:\Windows"),
            names(&["tool", "tool.BAT", "tool.CMD", "tool.bat", "tool.cmd"])
        );
    }

    #[test]
    fn candidates_on_windows_fall_back_to_the_default_pathext_when_it_is_unset() {
        assert_eq!(
            path_candidates("tool", true, None, r"C:\Windows"),
            names(&[
                "tool", "tool.BAT", "tool.CMD", "tool.COM", "tool.EXE", "tool.bat", "tool.cmd",
                "tool.com", "tool.exe",
            ])
        );
    }

    #[test]
    fn candidates_on_windows_add_the_fixed_system32_locations() {
        let root = r"C:\Win";
        // A `PATHEXT` without `.EXE`, so `powershell.exe` and `pwsh.exe` can only
        // come from the fixed list: with `.EXE` in it the expansion adds them
        // anyway and these assertions would not notice the list losing them.
        let with = |program: &str| path_candidates(program, true, Some(".BAT"), root);

        assert!(
            with("cmd").contains(&r"C:\Win\System32\cmd.exe".to_owned()),
            "{:?}",
            with("cmd")
        );
        assert!(with("pnputil").contains(&r"C:\Win\System32\pnputil.exe".to_owned()));
        let powershell = with("powershell");
        assert!(
            powershell
                .contains(&r"C:\Win\System32\WindowsPowerShell\v1.0\powershell.exe".to_owned())
        );
        assert!(powershell.contains(&"powershell.exe".to_owned()));
        assert!(with("pwsh").contains(&"pwsh.exe".to_owned()));
        // Matched without regard to case, like the file system.
        assert!(with("CMD").contains(&r"C:\Win\System32\cmd.exe".to_owned()));
        // The location comes first when it sorts first, which is the order the
        // capture runner starts them in.
        assert_eq!(
            with("cmd").first().map(String::as_str),
            Some(r"C:\Win\System32\cmd.exe")
        );
    }

    #[test]
    fn candidates_on_windows_for_other_tools_have_no_fixed_location() {
        assert_eq!(
            path_candidates("python", true, Some(".EXE"), r"C:\Win"),
            names(&["python", "python.EXE", "python.exe"])
        );
    }

    #[test]
    fn candidates_off_windows_never_name_a_system32_location() {
        assert_eq!(
            path_candidates("cmd", false, Some(".EXE"), r"C:\Win"),
            names(&["cmd"])
        );
    }

    #[test]
    fn path_dirs_drop_every_empty_entry() {
        let path = std::env::join_paths([
            OsStr::new(""),
            OsStr::new("first"),
            OsStr::new(""),
            OsStr::new("second"),
            OsStr::new(""),
        ])
        .expect("no entry holds a separator");
        assert_eq!(
            path_dirs(&path),
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
        assert!(path_dirs(OsStr::new("")).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn path_dirs_keep_an_entry_that_is_not_unicode() {
        use std::os::unix::ffi::OsStrExt as _;

        let odd = OsStr::from_bytes(b"/odd-\xff");
        let path = std::env::join_paths([OsStr::new("/usr/bin"), odd]).expect("no separator");
        assert_eq!(
            path_dirs(&path),
            vec![PathBuf::from("/usr/bin"), PathBuf::from(odd)]
        );
    }

    #[test]
    fn found_in_asks_each_candidate_in_each_directory_in_order_and_stops_at_the_first_file() {
        let dirs = [PathBuf::from("first"), PathBuf::from("second")];
        let candidates = names(&["tool", "tool.exe"]);
        let asked = RefCell::new(Vec::new());

        let found = found_in(&dirs, &candidates, |file| {
            asked.borrow_mut().push(file.to_owned());
            file == Path::new("second").join("tool")
        });

        assert!(found);
        assert_eq!(
            asked.into_inner(),
            vec![
                Path::new("first").join("tool"),
                Path::new("first").join("tool.exe"),
                Path::new("second").join("tool"),
            ]
        );
        assert!(!found_in(&dirs, &candidates, |_| false));
        assert!(!found_in(&[], &candidates, |_| true));
    }

    #[test]
    fn found_in_asks_about_an_absolute_candidate_once_as_it_is_whatever_the_directories() {
        // This is why a System32 location is found "without being on PATH", and
        // found even when PATH is unset or all empty: it is tested on its own,
        // once, not joined onto each directory.
        let absolute = std::env::temp_dir().join("rocm-core-absolute-candidate");
        let candidates = [absolute.to_string_lossy().into_owned()];

        for dirs in [
            Vec::new(),
            vec![PathBuf::from("anywhere")],
            vec![PathBuf::from("anywhere"), PathBuf::from("elsewhere")],
        ] {
            let asked = RefCell::new(Vec::new());
            let found = found_in(&dirs, &candidates, |file| {
                asked.borrow_mut().push(file.to_owned());
                true
            });
            // With directories listed the absolute candidate is never joined
            // onto them, so the only thing asked about is the candidate itself.
            assert!(found, "{} directories", dirs.len());
            assert_eq!(
                asked.into_inner(),
                vec![absolute.clone()],
                "{} directories",
                dirs.len()
            );
        }
        assert!(!found_in(&[], &candidates, |_| false));
    }

    #[test]
    fn found_in_still_tries_relative_candidates_in_directories_beside_an_absolute_one() {
        let absolute = std::env::temp_dir().join("rocm-core-absolute-candidate");
        let candidates = [
            absolute.to_string_lossy().into_owned(),
            "tool.exe".to_owned(),
        ];
        let dirs = [PathBuf::from("first")];

        assert!(found_in(&dirs, &candidates, |file| file
            == Path::new("first").join("tool.exe")));
        assert!(!found_in(&[], &candidates, |file| file
            == Path::new("first").join("tool.exe")));
    }

    /// The child's side of [`ask_for`]: print the answer for the program named in
    /// the environment. Does nothing in a normal test run.
    #[test]
    fn which_child_reports_its_answer() {
        let Some(program) = std::env::var_os(PROGRAM_ENV) else {
            return;
        };
        println!("{ANSWER_PREFIX} {}", which(&program.to_string_lossy()));
    }

    /// Run [`which`] for `program` in a child whose `PATH` is `path` (unset when
    /// `None`), working directory is `cwd` and extra environment is `env`.
    fn ask_for(program: &str, path: Option<&OsStr>, cwd: &Path, env: &[(&str, &str)]) -> bool {
        let this_test = module_path!()
            .split_once("::")
            .expect("module path has a crate prefix")
            .1;
        let mut child = Command::new(std::env::current_exe().expect("path of the test binary"));
        child
            .args([
                "--exact",
                &format!("{this_test}::which_child_reports_its_answer"),
                "--nocapture",
                "--test-threads=1",
            ])
            .env(PROGRAM_ENV, program)
            .current_dir(cwd);
        match path {
            Some(path) => child.env("PATH", path),
            None => child.env_remove("PATH"),
        };
        for (key, value) in env {
            child.env(key, value);
        }
        let output = child.output().expect("start the test binary again");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let answer = stdout
            .lines()
            .find_map(|line| line.split_once(ANSWER_PREFIX).map(|(_, answer)| answer))
            .unwrap_or_else(|| {
                panic!(
                    "the child printed no answer (status {}):\n{stdout}\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                )
            });
        answer.trim() == "true"
    }

    fn ask(path: Option<&OsStr>, cwd: &Path) -> bool {
        ask_for(PROGRAM, path, cwd, &[])
    }

    fn join(dirs: &[&Path]) -> OsString {
        std::env::join_paths(dirs).expect("no directory name holds a path separator")
    }

    /// Create `name` under `parent`, holding a file called `file_name`.
    fn dir_holding(parent: &Path, name: &OsStr, file_name: &str) -> PathBuf {
        let dir = parent.join(name);
        std::fs::create_dir_all(&dir).expect("create the planted directory");
        crate::fake_executable::write_fake_executable(&dir.join(file_name), "#!/bin/sh\n")
            .expect("plant the program");
        dir
    }

    fn empty_dir(parent: &Path, name: &str) -> PathBuf {
        let dir = parent.join(name);
        std::fs::create_dir_all(&dir).expect("create the empty directory");
        dir
    }

    #[test]
    fn which_finds_a_program_in_a_path_directory_and_not_otherwise() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let present = dir_holding(scratch.path(), OsStr::new("present"), PROGRAM);
        let absent = empty_dir(scratch.path(), "absent");
        let cwd = empty_dir(scratch.path(), "cwd");

        assert!(
            ask(Some(&join(&[&absent, &present])), &cwd),
            "a program in the second PATH directory is found"
        );
        assert!(
            !ask(Some(&join(&[&absent])), &cwd),
            "a PATH without the program finds nothing"
        );
        assert!(!ask(None, &cwd), "an unset PATH finds nothing");
    }

    #[test]
    fn which_does_not_take_a_directory_named_like_the_program_for_the_program() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let bin = empty_dir(scratch.path(), "bin");
        std::fs::create_dir_all(bin.join(PROGRAM)).expect("plant a directory with the name");
        assert!(!ask(Some(&join(&[&bin])), scratch.path()));
    }

    #[test]
    fn which_in_searches_the_path_it_is_given_and_not_the_process_s() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let present = dir_holding(scratch.path(), OsStr::new("present"), PROGRAM);
        let absent = empty_dir(scratch.path(), "absent");

        assert!(which_in(
            PROGRAM,
            &join(&[&absent, &present]),
            Path::is_file
        ));
        assert!(!which_in(PROGRAM, &join(&[&absent]), Path::is_file));
        assert!(
            !which_in(PROGRAM, OsStr::new(""), Path::is_file),
            "an empty PATH finds nothing, as an unset one does for `which`"
        );
    }

    #[test]
    fn which_in_lets_the_caller_decide_which_candidate_is_the_tool() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let first = dir_holding(scratch.path(), OsStr::new("first"), PROGRAM);
        let second = dir_holding(scratch.path(), OsStr::new("second"), PROGRAM);
        let path = join(&[&first, &second]);

        // `PROGRAM` has no extension, so on Windows it is also spelled with each
        // `PATHEXT` entry and a directory holds several candidates; the spellings
        // are whatever the lookup itself uses, so the expectation holds on both hosts.
        let spellings = tool_path_candidates(PROGRAM);
        assert_eq!(spellings.first().map(String::as_str), Some(PROGRAM));
        assert!(
            spellings
                .iter()
                .all(|spelling| !Path::new(spelling).is_absolute()),
            "an absolute spelling would not be joined onto the directories: {spellings:?}"
        );

        let asked = RefCell::new(Vec::new());
        assert!(which_in(PROGRAM, &path, |candidate| {
            asked.borrow_mut().push(candidate.to_path_buf());
            candidate.starts_with(&second)
        }));
        let in_first = spellings.iter().map(|spelling| first.join(spelling));
        let expected: Vec<PathBuf> = in_first.chain([second.join(&spellings[0])]).collect();
        assert_eq!(
            *asked.borrow(),
            expected,
            "every spelling in the first directory is rejected, then the first spelling in the \
             second is accepted and nothing after it is asked about"
        );
        assert!(
            !which_in(PROGRAM, &path, |_| false),
            "a file the caller rejects is not the tool, however many directories hold it"
        );
    }

    /// The decision this lookup was merged on: an empty `PATH` entry is skipped,
    /// so a file in the directory the CLI runs from is not "installed". The
    /// summary stack's old copy read the entry as the current directory and
    /// answered `true` here; the control below shows the same file does count
    /// once a real entry names its directory.
    #[cfg(unix)]
    #[test]
    fn which_does_not_read_an_empty_path_entry_as_the_current_directory() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let cwd = dir_holding(scratch.path(), OsStr::new("cwd"), PROGRAM);
        let bin = empty_dir(scratch.path(), "bin");
        let bin_text = bin.to_str().expect("UTF-8 scratch path");

        for (shape, path) in [
            ("leading", format!(":{bin_text}")),
            ("middle", format!("{bin_text}::{bin_text}")),
            ("trailing", format!("{bin_text}:")),
            ("the whole PATH", String::new()),
        ] {
            assert!(
                !ask(Some(OsStr::new(&path)), &cwd),
                "an empty entry ({shape}) must not read the current directory"
            );
        }
        assert!(
            ask(Some(&join(&[&cwd])), &cwd),
            "the same file is found when a PATH entry names its directory"
        );
    }

    /// The other half of the decision: a `PATH` that is not valid Unicode is
    /// still searched. The examination stack's old copy read `PATH` with
    /// `std::env::var`, which fails on it, and answered `false` for every tool.
    #[cfg(unix)]
    #[test]
    fn which_searches_a_path_that_is_not_unicode() {
        use std::os::unix::ffi::OsStrExt as _;

        let scratch = tempfile::tempdir().expect("scratch directory");
        let cwd = empty_dir(scratch.path(), "cwd");
        let valid = dir_holding(scratch.path(), OsStr::new("valid"), PROGRAM);
        // A directory whose own name is not Unicode (it holds the byte 0xff).
        let odd = dir_holding(scratch.path(), OsStr::from_bytes(b"odd-\xff"), PROGRAM);
        let missing_odd = scratch.path().join(OsStr::from_bytes(b"missing-\xff"));

        assert!(
            ask(Some(&join(&[&odd])), &cwd),
            "the program sits in a directory whose name is not Unicode"
        );
        assert!(
            ask(Some(&join(&[&missing_odd, &valid])), &cwd),
            "a Unicode directory after an entry that is not Unicode is still searched"
        );
        assert!(
            !ask(Some(&join(&[&missing_odd])), &cwd),
            "a PATH that is not Unicode does not find a program that is not on it"
        );
    }

    /// A `.ps1` listed in `PATHEXT` is found, where the examination stack's old
    /// copy tried only `.exe`, `.bat`, `.cmd` and the bare name.
    #[cfg(windows)]
    #[test]
    fn which_tries_a_pathext_extension_outside_exe_bat_and_cmd() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let ps1 = dir_holding(scratch.path(), OsStr::new("ps1"), &format!("{PROGRAM}.ps1"));
        let pathext = [("PATHEXT", ".COM;.EXE;.BAT;.CMD;.PS1")];
        assert!(ask_for(
            PROGRAM,
            Some(&join(&[&ps1])),
            scratch.path(),
            &pathext
        ));
    }

    /// An entry in quotes keeps a `;` inside it, as `std::env::split_paths`
    /// reads it on Windows; the examination stack's old copy split on every `;`.
    #[cfg(windows)]
    #[test]
    fn which_searches_a_quoted_path_entry_that_holds_a_semicolon() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let dir = dir_holding(
            scratch.path(),
            OsStr::new("semi;colon"),
            &format!("{PROGRAM}.exe"),
        );
        let quoted = format!("\"{}\"", dir.display());
        assert!(ask(Some(OsStr::new(&quoted)), scratch.path()));
    }

    /// `cmd` is found at its System32 location without being on `PATH`, as the
    /// summary stack's old copy found it; the examination stack's did not.
    #[cfg(windows)]
    #[test]
    fn which_finds_cmd_at_its_system32_location_without_it_being_on_path() {
        let scratch = tempfile::tempdir().expect("scratch directory");
        let empty = empty_dir(scratch.path(), "empty");
        assert!(ask_for("cmd", Some(&join(&[&empty])), scratch.path(), &[]));
        // And with no PATH at all, as the capture runner could still start it.
        assert!(ask_for("cmd", None, scratch.path(), &[]));
    }
}
