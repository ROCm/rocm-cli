// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The commands of the `rocm` binary under test, read from its own help.
//!
//! The command-coverage report measures what the suite ran against this list
//! (`command_surface` in `platform.json`), so the denominator is the real
//! command tree of the binary that was tested, not a copy of it kept beside the
//! report. Reading the help is the one way to get the tree from the binary alone:
//! the harness drives `rocm` as a program and cannot link its command definitions.

use std::path::Path;
use std::process::{Command, Stdio};

/// How deep the walk follows a command group before it stops, so a help page
/// that lists itself cannot make it run forever. Deeper than any tree `rocm` has.
const MAX_DEPTH: usize = 8;

/// The subcommands a clap help page lists, in the order it lists them.
///
/// Reads the `Commands:` section: an entry is a line indented by exactly two
/// spaces, and a longer indent is the wrapped rest of the entry above. clap's own
/// `help` subcommand is left out; it prints help and is no command of `rocm`'s.
/// A command the CLI hides is not in its help, so it is not here either.
#[must_use]
pub fn listed_subcommands(help: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut in_commands = false;
    for line in help.lines() {
        if line.trim_end() == "Commands:" {
            in_commands = true;
            continue;
        }
        if !in_commands {
            continue;
        }
        // The section ends at the first line that is not indented (the next
        // heading) or is blank.
        if !line.starts_with("  ") {
            in_commands = false;
            continue;
        }
        if line.starts_with("   ") {
            continue;
        }
        if let Some(name) = line.split_whitespace().next()
            && name != "help"
        {
            names.push(name.to_owned());
        }
    }
    names
}

/// The leaf commands under the root, each as `rocm <words>`, sorted.
///
/// `help_of` returns the help page of the command at the given path (empty for
/// the root), or `None` when it cannot. A command whose page lists subcommands is
/// a group and is not itself in the result; one whose page lists none, or whose
/// page cannot be read, is a command. No page for the root gives an empty list:
/// nothing is known about the tree, which is not the same as a tree with no
/// commands.
pub fn leaf_commands(help_of: &mut dyn FnMut(&[String]) -> Option<String>) -> Vec<String> {
    fn walk(
        path: &mut Vec<String>,
        help_of: &mut dyn FnMut(&[String]) -> Option<String>,
        leaves: &mut Vec<String>,
    ) {
        let subcommands = if path.len() < MAX_DEPTH {
            help_of(path).map(|help| listed_subcommands(&help))
        } else {
            None
        }
        .unwrap_or_default();
        if subcommands.is_empty() {
            if !path.is_empty() {
                leaves.push(format!("rocm {}", path.join(" ")));
            }
            return;
        }
        for name in subcommands {
            path.push(name);
            walk(path, help_of, leaves);
            path.pop();
        }
    }

    let mut leaves = Vec::new();
    if help_of(&[]).is_none() {
        return leaves;
    }
    walk(&mut Vec::new(), help_of, &mut leaves);
    leaves.sort();
    leaves.dedup();
    leaves
}

/// The leaf commands of the `rocm` at `binary`, read by running its `--help`.
///
/// The CLI is given empty state directories of its own, because starting it
/// creates its logging directory even for a help page, and that belongs in no
/// lane's real one. An empty list when the binary cannot be run.
#[must_use]
pub fn of_binary(binary: &Path) -> Vec<String> {
    let Ok(state) = tempfile::tempdir() else {
        return Vec::new();
    };
    leaf_commands(&mut |path| {
        let output = Command::new(binary)
            .args(path)
            .arg("--help")
            .env("ROCM_CLI_CONFIG_DIR", state.path().join("config"))
            .env("ROCM_CLI_DATA_DIR", state.path().join("data"))
            .env("ROCM_CLI_CACHE_DIR", state.path().join("cache"))
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
    })
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;

    /// A help page as clap renders one: a wrapped entry, a hidden command that is
    /// absent, the built-in `help`, and a heading after the section.
    const ROOT_HELP: &str = "\
ROCm AI Command Center CLI.

Usage: rocm [COMMAND]

Commands:
  config       Show or change saved settings
  diagnose     Check this machine against a closed catalog of known failure
               modes
  help         Print this message or the help of the given subcommand(s)
  version      Print the version

Options:
  -h, --help
          Print help (see a summary with '-h')

EXAMPLES:
  rocm examine                      Check GPU and ROCm install
";

    #[test]
    fn the_listed_subcommands_are_the_entries_of_the_commands_section() {
        // The wrapped line is not a command, `help` is not one of `rocm`'s, and
        // the examples after the section are not read.
        assert_eq!(
            listed_subcommands(ROOT_HELP),
            ["config", "diagnose", "version"]
        );
    }

    #[test]
    fn a_page_without_a_commands_section_lists_none() {
        assert!(listed_subcommands("Usage: rocm version\n\nOptions:\n  -h, --help\n").is_empty());
    }

    /// A tree as pages: `config` is a group of two, `diagnose` and `version` are
    /// leaves, and the group's page can be asked for by its path.
    fn tree(path: &[String]) -> Option<String> {
        let page = |names: &[&str]| {
            let mut text = String::from("Commands:\n");
            for name in names {
                writeln!(text, "  {name}   about {name}").unwrap();
            }
            text.push_str("\nOptions:\n  -h, --help\n");
            Some(text)
        };
        match path {
            [] => page(&["config", "diagnose", "version", "help"]),
            [one] if one == "config" => page(&["show", "set-engine", "help"]),
            _ => Some("Usage: rocm leaf\n\nOptions:\n  -h, --help\n".to_owned()),
        }
    }

    #[test]
    fn the_leaves_are_the_commands_and_a_group_is_not_one() {
        assert_eq!(
            leaf_commands(&mut tree),
            [
                "rocm config set-engine",
                "rocm config show",
                "rocm diagnose",
                "rocm version",
            ]
        );
    }

    #[test]
    fn a_listed_command_whose_page_cannot_be_read_is_still_a_command() {
        let mut broken_group = |path: &[String]| {
            if path == ["diagnose"] {
                None
            } else {
                tree(path)
            }
        };
        assert!(leaf_commands(&mut broken_group).contains(&"rocm diagnose".to_owned()));
    }

    #[test]
    fn a_tree_whose_root_page_cannot_be_read_is_unknown_not_empty_of_commands() {
        assert!(leaf_commands(&mut |_| None).is_empty());
    }

    #[test]
    fn a_page_that_lists_itself_ends_the_walk() {
        let mut calls = 0;
        let leaves = leaf_commands(&mut |_| {
            calls += 1;
            Some("Commands:\n  again   lists itself\n".to_owned())
        });
        assert_eq!(leaves.len(), 1, "{leaves:?}");
        assert!(calls <= MAX_DEPTH + 2, "{calls} pages read");
    }

    #[test]
    fn a_binary_that_cannot_be_run_has_no_commands() {
        assert!(of_binary(Path::new("/nonexistent/rocm-for-the-command-surface-test")).is_empty());
    }
}
