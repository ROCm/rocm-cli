// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Tests of the host checks in `e2e/host_guard.rs`, which this file includes.
//!
//! The Windows install scenarios must refuse a Linux/WSL host before any CLI
//! call, even when an explicit cucumber filter bypasses the platform tags: this
//! file checks the actual step wiring without ever invoking a driver installer,
//! and that the check refuses Linux and WSL. It also checks, the same way, that
//! the KFD topology step runs its bare-metal Linux check before it can return
//! early or read sysfs. Including `host_guard.rs` also runs its own test of
//! that check, which refuses any host but bare-metal Linux.

// This file calls no step, so the checks only steps call are unused here. The
// allow sits on this declaration rather than on those functions so the `e2e`
// target, which does call them, still warns if a call is dropped.
#[path = "e2e/host_guard.rs"]
#[allow(dead_code)]
mod host_guard;

#[test]
fn windows_driver_install_steps_check_the_native_host_before_running_the_cli() {
    // A Windows checkout may use CRLF line endings, so match on LF text.
    let source = include_str!("e2e/driver_steps.rs").replace("\r\n", "\n");
    for name in [
        "ask_windows_driver_install",
        "approve_windows_driver_install",
    ] {
        let start = source
            .find(&format!("async fn {name}("))
            .expect("the Windows install step exists");
        let body = source[start..]
            .split_once("\n}")
            .expect("the step has a closing brace")
            .0;
        let command = body.find("crate::run_rocm").expect("the step runs the CLI");
        // The helper panics unless the build is native Windows (WSL included
        // in the refusal). Pin the call before the CLI runs in the real step.
        // Comment lines are dropped first, so a comment naming the call cannot
        // satisfy the check.
        let code_before_cli: String = body[..command]
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            code_before_cli.contains("require_native_windows();"),
            "{name} must require native Windows before invoking the CLI:\n{body}"
        );
    }
}

#[test]
fn the_kfd_topology_step_checks_for_bare_metal_linux_before_reading_sysfs() {
    // A Windows checkout may use CRLF line endings, so match on LF text.
    let source = include_str!("e2e/examine_steps.rs").replace("\r\n", "\n");
    let start = source
        .find("async fn assert_gpus_match_kfd_nodes(")
        .expect("the KFD topology step exists");
    let body = source[start..]
        .split_once("\n}")
        .expect("the step has a closing brace")
        .0;
    // Comment lines are dropped first, so a comment naming the call cannot
    // satisfy the check. The token the call returns is what the sysfs read
    // takes, but this pins the order too: the check runs before the step can
    // return early, which is the vacuous pass it exists to prevent.
    let code: String = body
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let check = code
        .find("this_host_is_bare_metal_linux()")
        .unwrap_or_else(|| panic!("the step must check for bare-metal Linux:\n{body}"));
    for later in ["kfd_gpu_node_versions(", "return"] {
        let at = code
            .find(later)
            .unwrap_or_else(|| panic!("the step no longer contains `{later}`:\n{body}"));
        assert!(
            check < at,
            "the bare-metal Linux check must come before `{later}`:\n{body}"
        );
    }
}

#[test]
fn the_host_check_accepts_only_windows_and_refuses_linux_and_wsl() {
    host_guard::require_os_is_windows("windows");
    for os in ["linux", "macos", ""] {
        assert!(
            std::panic::catch_unwind(|| host_guard::require_os_is_windows(os)).is_err(),
            "{os:?} must be refused"
        );
    }
}
