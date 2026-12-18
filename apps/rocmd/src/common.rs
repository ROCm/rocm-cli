// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Small helpers for running the `rocm` binary and reading payload strings.
//!
//! `run_rocm_capture_for_paths` runs the `rocm` binary that `DaemonHost` names, with the
//! `ROCM_CLI_*_DIR` variables of the given `AppPaths` set on the child, through
//! `rocm_core::run_program_capture_with_env`. The module also holds the read-only `rocm update`
//! message text and `payload_string`, which reads a trimmed, non-empty string from a JSON payload.

use crate::daemon_host::DaemonHost;
use anyhow::Result;
use rocm_core::{AppPaths, CommandCapture};
use serde_json::Value;
use std::time::Duration;

pub(crate) fn update_check_message(status: &str) -> &'static str {
    match status {
        "repair_available" => {
            "ran read-only `rocm update`; a ROCm runtime repair is available because its package composition changed; no updates were applied"
        }
        "update_available" => {
            "ran read-only `rocm update`; a ROCm runtime update is available; no updates were applied"
        }
        "error" => "read-only `rocm update` failed; no updates were applied",
        _ => "ran read-only `rocm update`; no updates were applied",
    }
}

/// Run `rocm` on `paths`' config/data/cache roots.
///
/// The `rocm` binary is the one [`DaemonHost::rocm_binary`] names. It is not
/// [`rocm_core::run_rocm_capture_with_env`]'s, which runs the current
/// executable: that is `rocmd` when the daemon is not embedded in `rocm`, and
/// the commands this runs (`examine`, `update`, `install`, ...) are `rocm`'s,
/// not `rocmd`'s.
pub(crate) fn run_rocm_capture_for_paths(
    paths: &AppPaths,
    args: &[&str],
    timeout: Duration,
) -> Result<CommandCapture> {
    run_rocm_capture_on(&DaemonHost::detect()?, paths, args, timeout)
}

/// [`run_rocm_capture_for_paths`] on a given host.
fn run_rocm_capture_on(
    host: &DaemonHost,
    paths: &AppPaths,
    args: &[&str],
    timeout: Duration,
) -> Result<CommandCapture> {
    let rocm = host.rocm_binary()?;
    rocm_core::run_program_capture_with_env(&rocm, args, &paths.env_vars(), timeout)
}

pub(crate) fn payload_string(payload: &Value, key: &str) -> Option<String> {
    payload
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::temp_app_paths;
    use std::fs;

    /// The capture a stand-in script gives, with the one retry the first exec of a
    /// new file needs: it can lose a race with an unrelated fork (ETXTBSY), the
    /// spawn then fails at once, and one more try is enough.
    #[cfg(target_os = "linux")]
    fn capture_on(host: &DaemonHost, paths: &AppPaths, args: &[&str]) -> Result<CommandCapture> {
        let mut outcome = Err(anyhow::anyhow!("not attempted"));
        for _ in 0..10 {
            outcome = run_rocm_capture_on(host, paths, args, Duration::from_secs(30));
            match &outcome {
                Err(error) if format!("{error:#}").contains("Text file busy") => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                _ => break,
            }
        }
        outcome
    }

    /// The `examine` tool used to answer "unrecognized subcommand 'examine'": under
    /// the `rocmd` binary the capture ran the current executable, which is `rocmd`.
    /// It runs the `rocm` beside `rocmd`, with the roots it was given, and never
    /// the `rocmd` itself.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_rocmd_host_runs_the_rocm_beside_it_and_not_itself() -> Result<()> {
        use crate::test_support::{lock_script_tests, script_tools, write_executable_script};

        let _serial = lock_script_tests();
        let tools = script_tools();
        let (root, paths) = temp_app_paths("capture-on-rocmd-host");
        let rocmd_ran = root.join("rocmd-ran.txt");
        write_executable_script(
            &root.join("rocm"),
            &tools,
            "printf 'rocm ran: %s\\n' \"$*\"\nprintf 'config: %s\\n' \"$ROCM_CLI_CONFIG_DIR\"\n",
        )?;
        write_executable_script(
            &root.join("rocmd"),
            &tools,
            &format!("echo ran > '{}'\n", rocmd_ran.display()),
        )?;

        let capture = capture_on(
            &DaemonHost::new(root.join("rocmd"), false),
            &paths,
            &["examine", "--verbose"],
        );
        let rocmd_was_run = rocmd_ran.exists();
        let config_dir = paths.config_dir.display().to_string();
        fs::remove_dir_all(&root).ok();
        let capture = capture?;

        assert!(!rocmd_was_run, "the capture ran the `rocmd` binary");
        assert_eq!(capture.exit_status, 0, "{capture:?}");
        assert_eq!(
            capture.argv,
            [
                root.join("rocm").display().to_string(),
                "examine".to_owned(),
                "--verbose".to_owned()
            ]
        );
        assert_eq!(
            capture.stdout.lines().collect::<Vec<_>>(),
            [
                "rocm ran: examine --verbose".to_owned(),
                format!("config: {config_dir}")
            ],
            "the stand-in `rocm` got the arguments and the roots"
        );
        Ok(())
    }

    /// Embedded in `rocm` (`rocm daemon`), the current executable is the `rocm`
    /// to run, whatever it is called, with no `rocm` beside it to look for.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_embedded_host_runs_its_own_executable() -> Result<()> {
        use crate::test_support::{lock_script_tests, script_tools, write_executable_script};

        let _serial = lock_script_tests();
        let tools = script_tools();
        let (root, paths) = temp_app_paths("capture-on-embedded-host");
        let own = root.join("renamed-rocm");
        write_executable_script(&own, &tools, "printf 'embedded rocm ran: %s\\n' \"$*\"\n")?;

        let capture = capture_on(&DaemonHost::new(own.clone(), true), &paths, &["update"]);
        fs::remove_dir_all(&root).ok();
        let capture = capture?;

        assert_eq!(
            capture.argv,
            [own.display().to_string(), "update".to_owned()]
        );
        assert_eq!(capture.stdout.trim(), "embedded rocm ran: update");
        Ok(())
    }

    /// With no `rocm` beside `rocmd` the capture fails and says what it looked
    /// for, instead of running a command `rocmd` does not have.
    #[test]
    fn a_rocmd_host_with_no_rocm_beside_it_names_what_it_looked_for() {
        let (root, paths) = temp_app_paths("capture-on-rocmd-host-no-rocm");
        let error = run_rocm_capture_on(
            &DaemonHost::new(root.join("rocmd"), false),
            &paths,
            &["examine", "--verbose"],
            Duration::from_secs(30),
        )
        .expect_err("no rocm to run");
        fs::remove_dir_all(&root).ok();

        let text = format!("{error:#}");
        assert!(text.contains("no engine commands"), "{text}");
        assert!(
            text.contains("unable to locate sibling binary rocm"),
            "{text}"
        );
    }
}
