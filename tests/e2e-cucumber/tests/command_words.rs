// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Drift guard: the step files take their command words from
//! `src/command_words.rs` and do not spell one as a string literal.
//!
//! A command spelled out in a step file is a word a rename has to find, and the
//! words (`list`, `stop`, `status`) also mean other things there. The module is
//! the one place that holds them, so this test fails on an argument list in a
//! step file whose command or subcommand is a literal that the module has a
//! constant for.
//!
//! What it reads is a text scan, which catches the common shapes and proves
//! nothing beyond them. An argument list is an array literal (`&[...]`,
//! `vec![...]`, `.args([...])`) whose first element is a command word, or whose
//! first element is `"rocm"`/`"rocmd"` and second one is, or whose element
//! after a `cmd::NAME` is a subcommand of that command (module `name`); `.arg("word")`
//! counts too. An array after `for x in` is a list to loop over, not an argument
//! list, and is not read. A word built in another way (a `format!`, a `match`
//! arm, a loop variable) is not seen, and neither are the commands a scenario's
//! expected output names: those are what the CLI prints, which a rename of the
//! command changes through the CLI's own text.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration-test crate: its helpers sit outside `#[test]` fns, and a failure must fail the test"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// The words of `src/command_words.rs`: the top-level ones, and for each module
/// the subcommands it lists.
#[derive(Debug, Default)]
struct Words {
    commands: BTreeSet<String>,
    subcommands: BTreeMap<String, BTreeSet<String>>,
}

/// Reads the constants out of the module's source: `pub const NAME: &str =
/// "word";` outside any module is a command, inside `pub mod group { ... }` a
/// subcommand of `group`.
fn words_of(module_source: &str) -> Words {
    let mut words = Words::default();
    let mut group: Option<String> = None;
    for line in module_source.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix("pub mod ")
            .and_then(|rest| rest.strip_suffix(" {"))
        {
            group = Some(name.to_owned());
        } else if line == "}" {
            group = None;
        } else if let Some(word) = line
            .strip_prefix("pub const ")
            .and_then(|rest| rest.split_once(": &str = \""))
            .and_then(|(_, rest)| rest.strip_suffix("\";"))
        {
            match &group {
                Some(group) => words
                    .subcommands
                    .entry(group.clone())
                    .or_default()
                    .insert(word.to_owned()),
                None => words.commands.insert(word.to_owned()),
            };
        }
    }
    words
}

/// The text of a string literal element (`"word"`), without its quotes.
fn literal(element: &str) -> Option<&str> {
    element
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .filter(|inner| !inner.contains(['"', '\\']))
}

/// The group a `cmd::NAME` element opens: `NAME` in lower case.
fn group_of(element: &str) -> Option<String> {
    let name = element.strip_prefix("cmd::")?;
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_uppercase() || c == '_'))
        .then(|| name.to_ascii_lowercase())
}

/// The elements of the array whose text is `array` (`[` to `]`), split on its
/// top-level commas.
fn elements(array: &str) -> Vec<&str> {
    let inner = &array[1..array.len() - 1];
    let (mut parts, mut start, mut depth, mut in_string) = (Vec::new(), 0, 0_i32, false);
    let mut chars = inner.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '\\' if in_string => {
                chars.next();
            }
            '"' => in_string = !in_string,
            '(' | '[' | '{' if !in_string => depth += 1,
            ')' | ']' | '}' if !in_string => depth -= 1,
            ',' if !in_string && depth == 0 => {
                parts.push(inner[start..at].trim());
                start = at + 1;
            }
            _ => {}
        }
    }
    if !inner[start..].trim().is_empty() {
        parts.push(inner[start..].trim());
    }
    parts
}

/// Where each array literal that opens with a string literal or a `cmd::`
/// path starts and ends in `line`: `[`, then the text up to its matching `]`.
/// An index (`record["status"]`) is not an array literal, and neither is an array
/// after `for x in`.
fn arrays(line: &str) -> Vec<&str> {
    let mut found = Vec::new();
    for (at, _) in line.match_indices('[') {
        let before = &line[..at];
        let indexes = before
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | ')' | ']' | '>'));
        let loops_over = before
            .trim_end()
            .rsplit_once("for ")
            .is_some_and(|(_, rest)| {
                rest.trim_end().ends_with(" in") && !rest.contains(['(', '[', '='])
            });
        if indexes || loops_over {
            continue;
        }
        let mut depth = 0_i32;
        let mut in_string = false;
        let mut chars = line[at..].char_indices();
        while let Some((offset, c)) = chars.next() {
            match c {
                '\\' if in_string => {
                    chars.next();
                }
                '"' => in_string = !in_string,
                '[' if !in_string => depth += 1,
                ']' if !in_string => {
                    depth -= 1;
                    if depth == 0 {
                        found.push(&line[at..=at + offset]);
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    found
}

/// What in `source` spells a command word that the module has, with the line.
///
/// An argument list can run over several lines, so the source is read as one
/// text per statement: comment lines are dropped and the rest joined.
fn spelled_words(source: &str, words: &Words) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    let code: Vec<(usize, &str)> = source
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim_start().starts_with("//"))
        .map(|(n, line)| (n + 1, line))
        .collect();
    for (index, (n, line)) in code.iter().enumerate() {
        // An array that opens on this line may close on a later one.
        let mut text = (*line).to_owned();
        let mut next = index + 1;
        while text.matches('[').count() > text.matches(']').count() && next < code.len() {
            text.push(' ');
            text.push_str(code[next].1.trim());
            next += 1;
        }
        for array in arrays(&text) {
            let parts = elements(array);
            for (position, element) in parts.iter().enumerate() {
                let Some(word) = literal(element) else {
                    continue;
                };
                let after_program =
                    position == 1 && matches!(literal(parts[0]), Some("rocm" | "rocmd"));
                let after_group = position > 0
                    && group_of(parts[position - 1])
                        .and_then(|group| words.subcommands.get(&group))
                        .is_some_and(|subcommands| subcommands.contains(word));
                let is_command = (position == 0 || after_program) && words.commands.contains(word);
                if is_command || after_group {
                    found.push((*n, array.to_owned()));
                    break;
                }
            }
        }
        for (at, _) in line.match_indices(".arg(\"") {
            let rest = &line[at + ".arg(\"".len()..];
            if rest
                .split_once('"')
                .is_some_and(|(word, _)| words.commands.contains(word))
            {
                found.push((*n, line.trim().to_owned()));
            }
        }
    }
    found
}

/// The sources the guard reads: every step file, the harness that holds their
/// helpers, and the library module that builds `rocm serve` arguments for them.
fn sources(root: &Path) -> Vec<(String, String)> {
    let mut files: Vec<_> = std::fs::read_dir(root.join("tests/e2e"))
        .expect("tests/e2e is readable")
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rs"))
        .collect();
    files.push(root.join("tests/e2e.rs"));
    files.push(root.join("src/serve_args.rs"));
    files.sort();
    files
        .into_iter()
        .map(|path| {
            let text = std::fs::read_to_string(&path).expect("a source file is readable");
            let name = path
                .strip_prefix(root)
                .expect("under the crate")
                .to_string_lossy()
                .replace('\\', "/");
            (name, text)
        })
        .collect()
}

#[test]
fn step_files_spell_no_command_word_that_the_module_has() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let words = words_of(&std::fs::read_to_string(root.join("src/command_words.rs")).unwrap());
    assert!(
        words.commands.len() > 10 && words.subcommands.len() > 5,
        "read no command words from src/command_words.rs: {words:?}"
    );
    let mut report = String::new();
    for (name, text) in sources(root) {
        for (line, code) in spelled_words(&text, &words) {
            let _ = writeln!(report, "  {name}:{line}: {code}");
        }
    }
    assert!(
        report.is_empty(),
        "a step file spells a command word as a literal; take it from \
         `e2e_cucumber::command_words` (`use e2e_cucumber::command_words as cmd;`), \
         and add a constant there for a command it does not have yet:\n{report}"
    );
}

/// A module `name` holds the subcommands of the command `NAME`, so every module
/// but the one for `rocmd`'s own commands has its command at the top.
#[test]
fn every_group_of_subcommands_belongs_to_a_command() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let words = words_of(&std::fs::read_to_string(root.join("src/command_words.rs")).unwrap());
    for group in words.subcommands.keys().filter(|group| *group != "rocmd") {
        assert!(
            words.commands.contains(group.as_str()),
            "`pub mod {group}` lists subcommands of a command that has no constant"
        );
    }
}

const MODULE: &str = r#"
pub const SERVICES: &str = "services";
pub const MCP_CALL: &str = "mcp-call";
pub const VERSION: &str = "version";

pub mod services {
    pub const LIST: &str = "list";
    pub const STOP: &str = "stop";
}

pub mod rocmd {
    pub const RUN: &str = "run";
}
"#;

fn spelled(source: &str) -> Vec<String> {
    spelled_words(source, &words_of(MODULE))
        .into_iter()
        .map(|(_, code)| code)
        .collect()
}

#[test]
fn the_module_is_read_as_commands_and_their_subcommands() {
    let words = words_of(MODULE);
    assert_eq!(
        words
            .commands
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["mcp-call", "services", "version"]
    );
    assert_eq!(
        words.subcommands["services"]
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["list", "stop"]
    );
    assert!(words.subcommands["rocmd"].contains("run"));
}

#[test]
fn a_command_spelled_in_an_argument_list_is_found() {
    for source in [
        r#"run_rocm(world, &["services", cmd::services::LIST]);"#,
        r#"run_rocm(world, &[cmd::SERVICES, "list"]);"#,
        r#"let args = vec!["version"];"#,
        r#"command.args(["rocm", "services", "--help"]);"#,
        r#"command.arg("mcp-call");"#,
        "run_rocm(\n    world,\n    &[\n        cmd::SERVICES,\n        \"stop\",\n    ],\n);",
    ] {
        assert_eq!(spelled(source).len(), 1, "{source}");
    }
}

#[test]
fn words_from_the_module_and_other_programs_are_not_found() {
    for source in [
        "run_rocm(world, &[cmd::SERVICES, cmd::services::LIST, \"--json\"]);",
        "run_rocm(world, &[cmd::SERVICES, SERVICE_ID, \"list\"]);",
        // Another program's words, a value, a flag and a word the module lacks.
        "docker(&[\"run\", \"-d\", \"services\"]);",
        "exec(&[\"tailscale\", \"serve\", \"status\"]);",
        "run_rocm(world, &[cmd::SERVICES, cmd::services::LIST, \"stop\"]);",
        "run_rocm(world, &[cmd::VERSION, \"services\"]);",
        // An index, a loop over words, and a comment are not argument lists.
        "assert_eq!(record[\"version\"], \"1\");",
        "for sub in [\"services\", \"version\"] {",
        "// run_rocm(world, &[\"services\", \"list\"]);",
        "serde_json::json!({ \"args\": [cmd::SERVICES] })",
    ] {
        assert!(
            spelled(source).is_empty(),
            "{source}: {:?}",
            spelled(source)
        );
    }
}
