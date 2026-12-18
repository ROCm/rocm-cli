// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Test-only check that every bare `--flag` the rocm-doctor skill names is a
//! flag the CLI has.
//!
//! [`advised_commands`](super::advised_commands) already parses each
//! backticked span that starts with `rocm`, so `rocm diagnose --top 3` is held
//! to the clap tree. The skill also names flags without a command: "`--top N`
//! limits the text report", "refuse `--json` with an id". Those spans start with
//! the flag, so that check never sees them, and a flag the CLI renamed or
//! removed stays in the prose, telling an agent to pass an argument that exits 2.
//!
//! This reads `skills/rocm-doctor/reference.md` and `SKILL.md`. In
//! `reference.md` a flag under a `###` heading that starts with `rocm <command>` must be one of
//! that command's own (or a global one); elsewhere in it, and anywhere in
//! `SKILL.md`, which has no per-command sections, it must be a flag of some
//! command. `FOREIGN_FLAGS` names the flags of other tools the skill mentions,
//! each with its owner, and a test holds each of those to a mention in the skill
//! so the list cannot outlive its reason.
//!
//! One further test holds the KV cache types `reference.md` lists for
//! `--kv-cache-type` to the possible values of that argument in the clap tree.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::cli_command;

/// Flags the skill names that belong to a tool other than `rocm`, with whose
/// they are. The skill tells an agent about that tool's own option, so it is not
/// held to the clap tree.
const FOREIGN_FLAGS: &[(&str, &str)] = &[
    ("n-gpu-layers", "llama.cpp"),
    // `fix-27-llamacpp-backend-crash` names the two arguments the backend test
    // run gives llama.cpp's own server when it runs it. `--version` happens to
    // be a `rocm` flag too, so only this one needs the exemption.
    ("list-devices", "llama.cpp"),
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("apps/rocm sits two levels below the repo root")
        .to_path_buf()
}

/// The long flags of each top-level command, descendants included, plus the
/// flags every command takes (the globals, which clap copies onto each).
struct FlagTable {
    by_command: BTreeMap<String, BTreeSet<String>>,
    everywhere: BTreeSet<String>,
}

fn long_flags(command: &clap::Command, into: &mut BTreeSet<String>) {
    for arg in command.get_arguments() {
        into.extend(arg.get_long().map(str::to_string));
        into.extend(
            arg.get_all_aliases()
                .into_iter()
                .flatten()
                .map(str::to_string),
        );
    }
    for sub in command.get_subcommands() {
        long_flags(sub, into);
    }
}

fn flag_table() -> FlagTable {
    let mut root = cli_command();
    root.build();
    let mut by_command = BTreeMap::new();
    let mut everywhere = BTreeSet::new();
    for sub in root.get_subcommands() {
        let mut flags = BTreeSet::new();
        long_flags(sub, &mut flags);
        everywhere.extend(flags.iter().cloned());
        by_command.insert(sub.get_name().to_string(), flags);
    }
    // `help` and `version` are on every command, whatever the heading says.
    let mut globals = BTreeSet::new();
    for arg in root.get_arguments() {
        globals.extend(arg.get_long().map(str::to_string));
    }
    for flags in by_command.values_mut() {
        flags.extend(globals.iter().cloned());
    }
    everywhere.extend(globals);
    FlagTable {
        by_command,
        everywhere,
    }
}

/// The flag a backticked span names when it starts with one: `--top N` is
/// `top`, `--symptom=` is `symptom`, `--model <ref>` is `model`.
fn flag_of(span: &str) -> Option<&str> {
    let rest = span.strip_prefix("--")?;
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
        .unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}

/// One bare flag mention and the command section it sits in, if any.
struct Mention {
    flag: String,
    command: Option<String>,
    at: String,
}

/// The command a `###` heading that starts with `rocm <command>` introduces.
fn heading_command(line: &str) -> Option<&str> {
    line.strip_prefix("### `rocm ")?.split([' ', '`']).next()
}

/// The flag spans of one paragraph, as mentions at `at` under `command`.
fn paragraph_mentions(
    file: &str,
    at: usize,
    paragraph: &str,
    command: Option<&str>,
    out: &mut Vec<Mention>,
) {
    for span in paragraph.split('`').skip(1).step_by(2) {
        if let Some(flag) = flag_of(span) {
            out.push(Mention {
                flag: flag.to_string(),
                command: command.map(str::to_string),
                at: format!("{file}:{at}"),
            });
        }
    }
}

/// Every flag span in `text`, with the command section it sits in when
/// `by_section`. A span can wrap across lines, so a paragraph is read as one
/// string: pairing backticks line by line would miss a flag whose span is cut by
/// a line break, and a stray one would misalign every span after it.
fn mentions(file: &str, text: &str, by_section: bool) -> Vec<Mention> {
    let mut out = Vec::new();
    let mut command: Option<String> = None;
    let mut in_fence = false;
    let mut paragraph = String::new();
    let mut started_at = 0;
    for (number, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        let fence = trimmed.starts_with("```");
        // A blank line, a heading, a fence, a list item or a table row ends the
        // paragraph before it.
        let breaks = fence
            || trimmed.is_empty()
            || line.starts_with('#')
            || trimmed.starts_with("- ")
            || trimmed.starts_with("* ")
            || trimmed.starts_with('|');
        if breaks {
            paragraph_mentions(file, started_at, &paragraph, command.as_deref(), &mut out);
            paragraph.clear();
        }
        if fence {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if by_section {
            if line.starts_with("## ") {
                command = None;
            }
            if let Some(name) = heading_command(line) {
                command = Some(name.to_string());
            }
        }
        // A heading's own backticked synopsis is the section's definition, not a
        // mention in it; `advised_commands` already parses it.
        if line.starts_with('#') || trimmed.is_empty() {
            continue;
        }
        if paragraph.is_empty() {
            started_at = number + 1;
        } else {
            paragraph.push(' ');
        }
        paragraph.push_str(trimmed);
    }
    paragraph_mentions(file, started_at, &paragraph, command.as_deref(), &mut out);
    out
}

fn skill_files() -> [(&'static str, String, bool); 2] {
    let dir = repo_root().join("skills").join("rocm-doctor");
    let read = |name: &str| {
        std::fs::read_to_string(dir.join(name))
            .unwrap_or_else(|e| panic!("failed to read skills/rocm-doctor/{name}: {e}"))
    };
    [
        (
            "skills/rocm-doctor/reference.md",
            read("reference.md"),
            true,
        ),
        ("skills/rocm-doctor/SKILL.md", read("SKILL.md"), false),
    ]
}

fn violations(table: &FlagTable, files: &[(&str, String, bool)]) -> Vec<String> {
    let mut bad = Vec::new();
    for (file, text, by_section) in files {
        for mention in mentions(file, text, *by_section) {
            if FOREIGN_FLAGS.iter().any(|(flag, _)| *flag == mention.flag) {
                continue;
            }
            let (known, scope) = match &mention.command {
                Some(command) => (
                    table
                        .by_command
                        .get(command)
                        .is_some_and(|flags| flags.contains(&mention.flag)),
                    format!("`rocm {command}`"),
                ),
                None => (
                    table.everywhere.contains(&mention.flag),
                    "any `rocm` command".to_string(),
                ),
            };
            if !known {
                bad.push(format!(
                    "{}: `--{}` is not a flag of {scope}",
                    mention.at, mention.flag
                ));
            }
        }
    }
    bad
}

/// Every bare flag the skill names is one the CLI has, on the command whose
/// section names it.
#[test]
fn every_flag_the_skill_names_exists() {
    let bad = violations(&flag_table(), &skill_files());
    assert!(
        bad.is_empty(),
        "the rocm-doctor skill names flags the CLI does not have. Fix the skill, or the CLI \
         if the flag was removed by mistake:\n{}",
        bad.join("\n")
    );
}

/// The list of other tools' flags must not outlive its reason: an entry the
/// skill no longer mentions is dropped, and `rocm` growing a flag of the same
/// name means the entry would hide a real check.
#[test]
fn foreign_flags_are_still_named_by_the_skill_and_are_not_rocms() {
    let table = flag_table();
    let named: BTreeSet<String> = skill_files()
        .iter()
        .flat_map(|(file, text, by_section)| mentions(file, text, *by_section))
        .map(|m| m.flag)
        .collect();
    for (flag, owner) in FOREIGN_FLAGS {
        assert!(
            named.contains(*flag),
            "`--{flag}` ({owner}) is in FOREIGN_FLAGS but the skill no longer names it"
        );
        assert!(
            !table.everywhere.contains(*flag),
            "`rocm` now has `--{flag}`: drop it from FOREIGN_FLAGS so the skill's mentions              of it are checked"
        );
    }
}

/// `reference.md` lists the KV cache types `rocm diagnose --kv-cache-type`
/// accepts. What the command accepts is clap's own list for that argument
/// (`KvCacheTypeArg` in `diagnose_model.rs`), not the estimator's `KvCacheType`:
/// a value added to the argument and mapped onto an existing estimator type
/// changes what the CLI accepts and leaves the estimator's list as it was.
#[test]
fn the_kv_cache_types_listed_are_the_ones_the_cli_accepts() {
    let mut root = cli_command();
    root.build();
    let accepted: BTreeSet<String> = root
        .find_subcommand("diagnose")
        .expect("`rocm diagnose` exists")
        .get_arguments()
        .find(|arg| arg.get_long() == Some("kv-cache-type"))
        .expect("`rocm diagnose` has --kv-cache-type")
        .get_possible_values()
        .iter()
        .filter(|value| !value.is_hide_set())
        .map(|value| value.get_name().to_string())
        .collect();
    assert!(
        !accepted.is_empty(),
        "--kv-cache-type has no possible values; the parser found nothing"
    );
    let reference = skill_files()[0]
        .1
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let start = reference
        .find("--kv-cache-type ")
        .expect("marker missing: `--kv-cache-type ` is no longer in reference.md")
        + "--kv-cache-type ".len();
    let end = reference[start..]
        .find(']')
        .expect("marker missing: no `]` follows `--kv-cache-type ` in reference.md");
    let listed: BTreeSet<String> = reference[start..start + end]
        .split('|')
        .map(|name| name.trim().to_string())
        .collect();
    assert_eq!(
        listed, accepted,
        "reference.md's KV cache types differ from what `rocm diagnose --kv-cache-type` accepts"
    );
}

/// The checker catches what it is for: a flag under the wrong command's
/// heading, one that exists nowhere, and the section scoping itself.
#[test]
fn the_checker_rejects_a_flag_the_command_lacks() {
    let table = flag_table();
    let reference = |body: &str| {
        vec![(
            "reference.md",
            format!("## CLI commands\n\n### `rocm diagnose [--json]`\n\n{body}\n"),
            true,
        )]
    };
    assert!(violations(&table, &reference("`--top N` limits it.")).is_empty());
    assert_eq!(
        violations(&table, &reference("`--no-such-flag` limits it.")).len(),
        1
    );
    // A flag that exists, but on another command: `rocm diagnose` has no
    // `--yes`, so under its heading the mention is wrong although the CLI has the
    // flag elsewhere.
    assert!(table.everywhere.contains("yes"));
    assert_eq!(
        violations(&table, &reference("Pass `--yes` to apply.")).len(),
        1
    );
    // Outside a command section the same flag is accepted.
    assert!(
        violations(
            &table,
            &[("SKILL.md", "Pass `--yes` to apply.\n".to_string(), false)]
        )
        .is_empty()
    );
}
