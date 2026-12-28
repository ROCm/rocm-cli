// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Run a command whose stdin is a terminal while its stdout and stderr are pipes.
//!
//! A scenario run through `Command::output` has no terminal on any stream, and one
//! run through `TuiSession` has a terminal on all three. The shell that pipes a
//! command's output into another (`rocm fix ... | tee log`) leaves the one
//! combination neither reaches: a person at a terminal whose command's output goes
//! somewhere else.

use std::io::{self, Write as _};
use std::process::{Command, Output, Stdio};

/// Ctrl-D, the terminal's default end-of-input character.
const END_OF_INPUT: u8 = 0x04;

/// `command`'s output with a pseudo-terminal as its stdin. Its stdout and stderr
/// are captured, so neither is a terminal.
///
/// The terminal's other end is held open until the command exits, so the command
/// never sees a hangup on its stdin. The only thing sent on it is end-of-input
/// (Ctrl-D), so a command that does stop to read an answer gets none and ends,
/// where it would otherwise wait for a person who is not there.
pub fn output_with_terminal_stdin(command: &mut Command) -> io::Result<Output> {
    use std::os::fd::{FromRawFd as _, OwnedFd};

    let mut master: libc::c_int = -1;
    let mut slave: libc::c_int = -1;
    #[allow(unsafe_code)] // libc FFI
    // SAFETY: both out-pointers are valid for a write, and the name, termios and
    // window-size arguments may be null.
    let opened = unsafe {
        libc::openpty(
            &raw mut master,
            &raw mut slave,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if opened != 0 {
        return Err(io::Error::last_os_error());
    }
    #[allow(unsafe_code)] // libc FFI
    // SAFETY: `openpty` returned two descriptors that nothing else owns.
    let (master, slave) = unsafe { (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
    let mut master = std::fs::File::from(master);
    master.write_all(&[END_OF_INPUT])?;
    let output = command.stdin(Stdio::from(slave)).output();
    drop(master);
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The helper's whole promise, read from inside the command: stdin is a
    /// terminal and neither output stream is.
    #[test]
    fn stdin_is_a_terminal_and_the_captured_outputs_are_not() {
        let output = output_with_terminal_stdin(Command::new("sh").args([
            "-c",
            "if [ -t 0 ]; then echo stdin-tty; fi; \
             if [ -t 1 ]; then echo stdout-tty; fi; \
             if [ -t 2 ]; then echo stderr-tty; fi",
        ]))
        .expect("sh runs");
        assert_eq!(String::from_utf8_lossy(&output.stdout), "stdin-tty\n");
        assert!(output.status.success());
    }

    /// What stops a command that asks anyway from waiting on nobody.
    #[test]
    fn a_command_that_reads_an_answer_gets_end_of_input() {
        let output = output_with_terminal_stdin(Command::new("sh").args([
            "-c",
            "if read -r answer; then echo got-answer; else echo end-of-input; fi",
        ]))
        .expect("sh runs");
        assert_eq!(String::from_utf8_lossy(&output.stdout), "end-of-input\n");
    }
}
