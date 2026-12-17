// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Static contract test: some modules must not import others in production code.
//!
//! Each rule in `RULES` names files and the modules they must not reach, and why.
//! A rule exists where an import in one direction closes a module cycle that was
//! broken on purpose, and `cargo xtask check-crate-edges` cannot see it because
//! it compares crates, not modules inside one crate:
//!
//! * `chat.rs` calls the freeform planner (`plan_freeform_request_with_context`),
//!   so a planner that also imported `chat` would be a cycle. It was broken by
//!   moving what the planner used from `chat.rs` into leaf modules
//!   (`prompt_text.rs`, `rocm_argv.rs`, `tool_policy.rs`) that import nothing from
//!   either side.
//! * In `rocm-core` the subprocess runners import in one direction only: the
//!   carrier `command_capture.rs` imports neither `process` nor `probe_exec`, and
//!   `process` imports `command_capture` but not `probe_exec`. The order was
//!   restored by moving `truncate_to_chars` into `process/bounded.rs` and
//!   `run_rocm_capture_with_env` into `rocm_capture.rs`, which imports both
//!   `process` and `command_capture`, so neither of those imports it back.
//!
//! Without this test a later change can put an import back and nothing fails.
//!
//! The scan is on `use` paths, not on the word `chat`: modules in this crate are
//! full of identifiers such as `chat_cli_arg_value` and of prose about the chat
//! assistant, and neither is an import. What it flags in production code is a
//! forbidden module (`chat` below) reached as a module: `crate::chat`,
//! `super::chat` or `self::chat` as a path (a `use`, or an inline call such as
//! `crate::chat::f()`), `chat` as a member of a `use crate::{..}` group, and
//! `mod chat`. A raw identifier (`r#chat`) is the same name and is flagged the
//! same way.
//!
//! Test code is exempt, one way only: a `#[cfg(test)] mod name { .. }` block
//! (or `mod name;`, with any attributes and a visibility between the gate and
//! `mod`) is removed before the scan, by matching brackets over text from which
//! comments and literals have already been blanked by [`crate::rust_source`]'s
//! `strip_literals_and_comments`, so a brace inside a string cannot move where
//! the block appears to end. A `#[cfg(test)]` on anything else (a `use`, a
//! function, a field, a variant, an expression) exempts nothing: what it covers
//! is scanned like production code, which fails toward a false alarm rather
//! than a missed import. A test that needs a forbidden module goes in the test
//! module.
//!
//! Known limits, stated rather than hidden:
//!
//! * Only `#[cfg(test)]` exactly is recognised as a test gate. `#[cfg(all(test,
//!   ..))]` reads as production code, which fails toward a false alarm.
//! * The scan covers the files a rule lists, not the modules they import. A
//!   module a listed file depends on that imports the forbidden module would
//!   re-form the cycle one step away; add it to the rule if that ever needs
//!   pinning. A rule that lists a directory covers every `.rs` file under it.
//! * A module is found only as a path segment after `crate::`, `super::` or
//!   `self::`, as a member of a group opened by one of those, or as `mod name`.
//!   A route that never writes that path is not seen: an alias (`use crate as
//!   root; root::chat::f()`), a glob (`use crate::*;` then `chat::f()`) or a
//!   `#[path = ".."] mod` that points at the file. None is used in the listed
//!   files. `super::` is treated like `crate::` whatever the file's depth, so a
//!   file under a directory that writes `super::probe_exec` is flagged even
//!   though that path names a child of its parent module and not the crate-level
//!   `probe_exec`: a false alarm, not a miss.
//!
//! When a listed file needs something that lives in a module it must not import,
//! move it to the lower module or a leaf module and import it from there.

#[cfg(test)]
mod tests {
    use crate::rust_source::strip_literals_and_comments;
    use std::path::Path;

    /// One rule: modules that a set of files must not reach in production code.
    struct Rule {
        /// The cycle the rule keeps from re-forming, for the failure message.
        cycle: &'static str,
        /// Paths relative to the repository root. One ending in `/` is a
        /// directory: every `.rs` file under it is covered, so a file added
        /// there later is guarded without an edit here.
        paths: &'static [&'static str],
        /// The modules the files must not reach, by their name in the crate.
        forbidden: &'static [&'static str],
        /// What to do instead, for the failure message.
        advice: &'static str,
    }

    /// The rules. The real-tree test fails if a listed path no longer exists, so
    /// a rename has to update this table rather than quietly dropping the file
    /// out of the guard.
    ///
    /// The first rule lists the freeform planner, then the leaf modules it
    /// reaches the shared tool policy, argv helpers and prompt text through. The
    /// other three are the `rocm-core` subprocess runners, whose order is
    /// `command_capture` (the carrier), then `process`, then `probe_exec`, with
    /// `rocm_capture` above `process` and the carrier.
    const RULES: &[Rule] = &[
        Rule {
            cycle: "`chat` -> freeform planner -> `chat`",
            paths: &[
                "apps/rocm/src/freeform_planner.rs",
                "apps/rocm/src/prompt_text.rs",
                "apps/rocm/src/rocm_argv.rs",
                "apps/rocm/src/tool_policy.rs",
            ],
            forbidden: &["chat"],
            advice: "Move whatever the module needs from `chat.rs` into a leaf module \
                     (`prompt_text.rs`, `rocm_argv.rs` or `tool_policy.rs`, or a new one \
                     that does not import `chat`) and import it from there.",
        },
        Rule {
            cycle: "`command_capture` -> `process` or `probe_exec` -> `command_capture`",
            paths: &["crates/rocm-core/src/command_capture.rs"],
            forbidden: &["process", "probe_exec"],
            advice: "`command_capture.rs` is the carrier every runner returns, so it \
                     imports no runner. Code that runs a child belongs in a module above \
                     it, as `rocm_capture.rs` does.",
        },
        Rule {
            cycle: "`process` -> `probe_exec` -> `process`",
            paths: &[
                "crates/rocm-core/src/process.rs",
                "crates/rocm-core/src/process/",
            ],
            forbidden: &["probe_exec"],
            advice: "`probe_exec.rs` imports `process::run_bounded`, so `process` and \
                     what is under it import nothing from `probe_exec.rs`. Move the \
                     helper to the lower module, as `truncate_to_chars` was moved into \
                     `process/bounded.rs`.",
        },
        Rule {
            cycle: "`rocm_capture` -> `command_capture` or `process` -> `rocm_capture`",
            paths: &[
                "crates/rocm-core/src/command_capture.rs",
                "crates/rocm-core/src/process.rs",
                "crates/rocm-core/src/process/",
            ],
            forbidden: &["rocm_capture"],
            advice: "`rocm_capture.rs` imports `process::run_with_timeout` and the \
                     `command_capture` carrier, so neither imports it back. Code they \
                     need from it belongs in the lower module.",
        },
    ];

    /// The reserved words, strict and future. Only these keep their `r#` in
    /// [`tokenize`]; any other raw identifier is the plain name.
    const KEYWORDS: &[&str] = &[
        "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "crate",
        "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl",
        "in", "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub",
        "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "try",
        "type", "typeof", "unsafe", "unsized", "use", "virtual", "where", "while", "yield",
    ];

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Tok {
        Ident(String),
        /// `::`
        PathSep,
        Punct(char),
    }

    #[derive(Clone, Debug)]
    struct Token {
        tok: Tok,
        line: usize,
    }

    /// A production-code import of a forbidden module.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Offense {
        line: usize,
        /// What was found, for the failure message.
        what: String,
    }

    /// Split already-stripped source into identifiers, `::` and single
    /// punctuation characters, keeping the 1-based line of each.
    fn tokenize(stripped: &str) -> Vec<Token> {
        let chars: Vec<char> = stripped.chars().collect();
        let mut tokens = Vec::new();
        let mut line = 1;
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c == '\n' {
                line += 1;
                i += 1;
            } else if c.is_whitespace() {
                i += 1;
            } else if c == 'r'
                && chars.get(i + 1) == Some(&'#')
                && chars
                    .get(i + 2)
                    .is_some_and(|next| next.is_alphabetic() || *next == '_')
            {
                // A raw identifier, `r#chat`: one token that names `chat`.
                let start = i + 2;
                i = start;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let name: String = chars[start..i].iter().collect();
                // `r#type` is a name that happens to spell a keyword, so it
                // keeps its prefix and cannot be mistaken for the keyword.
                let name = if KEYWORDS.contains(&name.as_str()) {
                    format!("r#{name}")
                } else {
                    name
                };
                tokens.push(Token {
                    tok: Tok::Ident(name),
                    line,
                });
            } else if c.is_alphanumeric() || c == '_' {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                tokens.push(Token {
                    tok: Tok::Ident(chars[start..i].iter().collect()),
                    line,
                });
            } else if c == ':' && chars.get(i + 1) == Some(&':') {
                tokens.push(Token {
                    tok: Tok::PathSep,
                    line,
                });
                i += 2;
            } else {
                tokens.push(Token {
                    tok: Tok::Punct(c),
                    line,
                });
                i += 1;
            }
        }
        tokens
    }

    fn is_punct(tokens: &[Token], index: usize, wanted: char) -> bool {
        tokens
            .get(index)
            .is_some_and(|t| t.tok == Tok::Punct(wanted))
    }

    fn is_ident(tokens: &[Token], index: usize, wanted: &str) -> bool {
        tokens
            .get(index)
            .is_some_and(|t| matches!(&t.tok, Tok::Ident(name) if name == wanted))
    }

    /// The length of a `#[cfg(test)]` attribute starting at `index`, if one does.
    fn cfg_test_attribute_len(tokens: &[Token], index: usize) -> Option<usize> {
        let matches = is_punct(tokens, index, '#')
            && is_punct(tokens, index + 1, '[')
            && is_ident(tokens, index + 2, "cfg")
            && is_punct(tokens, index + 3, '(')
            && is_ident(tokens, index + 4, "test")
            && is_punct(tokens, index + 5, ')')
            && is_punct(tokens, index + 6, ']');
        matches.then_some(7)
    }

    /// The index just past the `(`, `[` or `{` at `open`, once its matching
    /// closer has been consumed (the end of the input when it has none).
    fn past_balanced(tokens: &[Token], open: usize) -> usize {
        let mut depth = 0usize;
        let mut i = open;
        while i < tokens.len() {
            match tokens[i].tok {
                Tok::Punct('(' | '[' | '{') => depth += 1,
                Tok::Punct(')' | ']' | '}') => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return i + 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        tokens.len()
    }

    /// The first token of what a gate covers: past any attributes stacked under
    /// the gate and a `pub` or `pub(..)` visibility.
    fn first_token_gated(tokens: &[Token], mut index: usize) -> usize {
        loop {
            if is_punct(tokens, index, '#') && is_punct(tokens, index + 1, '[') {
                index = past_balanced(tokens, index + 1);
            } else if is_ident(tokens, index, "pub") {
                index += 1;
                if is_punct(tokens, index, '(') {
                    index = past_balanced(tokens, index);
                }
            } else {
                return index;
            }
        }
    }

    /// The index just past the `#[cfg(test)] mod name { .. }` (or `mod name;`)
    /// whose gate ends just before `start`, or `None` when the gate is on
    /// anything else.
    fn past_test_module(tokens: &[Token], start: usize) -> Option<usize> {
        let module = first_token_gated(tokens, start);
        if !is_ident(tokens, module, "mod") {
            return None;
        }
        let after_name = module + 2;
        if is_punct(tokens, after_name, '{') {
            Some(past_balanced(tokens, after_name))
        } else if is_punct(tokens, after_name, ';') {
            Some(after_name + 1)
        } else {
            None
        }
    }

    /// The tokens left once every `#[cfg(test)] mod` block is removed. A gate on
    /// anything else removes nothing, so what it covers is scanned as the
    /// production code it may be.
    fn without_test_modules(tokens: &[Token]) -> Vec<Token> {
        let mut kept = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            if let Some(len) = cfg_test_attribute_len(tokens, i)
                && let Some(end) = past_test_module(tokens, i + len)
            {
                i = end;
                continue;
            }
            kept.push(tokens[i].clone());
            i += 1;
        }
        kept
    }

    fn is_path_root(tokens: &[Token], index: usize) -> bool {
        ["crate", "super", "self"]
            .iter()
            .any(|root| is_ident(tokens, index, root))
    }

    /// [`module_imports_in_production_code`] for the `chat` module, which most
    /// of the fixtures below are written around.
    fn chat_imports_in_production_code(source: &str) -> Vec<Offense> {
        module_imports_in_production_code(source, "chat")
    }

    /// Every place `source` reaches the module `module` outside test code.
    ///
    /// Takes the raw file text, so a caller (the real-tree test, the fixtures)
    /// cannot forget to strip comments and literals first.
    fn module_imports_in_production_code(source: &str, module: &str) -> Vec<Offense> {
        let tokens = without_test_modules(&tokenize(&strip_literals_and_comments(source)));
        let mut offenses = Vec::new();
        // One entry per open `{`: whether it directly follows `crate::`,
        // `super::` or `self::`, so its members are children of the root.
        let mut groups: Vec<bool> = Vec::new();
        for (i, token) in tokens.iter().enumerate() {
            match &token.tok {
                Tok::Punct('{') => {
                    let after_root =
                        i >= 2 && tokens[i - 1].tok == Tok::PathSep && is_path_root(&tokens, i - 2);
                    groups.push(after_root);
                }
                Tok::Punct('}') => {
                    groups.pop();
                }
                Tok::Ident(name) if name == module => {
                    let after_root_path =
                        i >= 2 && tokens[i - 1].tok == Tok::PathSep && is_path_root(&tokens, i - 2);
                    let group_member = groups.last() == Some(&true)
                        && (is_punct(&tokens, i - 1, '{') || is_punct(&tokens, i - 1, ','));
                    let module_decl = i >= 1 && is_ident(&tokens, i - 1, "mod");
                    let what = if after_root_path {
                        Some(format!(
                            "a path through `crate::{module}` (or `super::`/`self::`)"
                        ))
                    } else if group_member {
                        Some(format!(
                            "`{module}` as a member of a `use crate::{{..}}` group"
                        ))
                    } else if module_decl {
                        Some(format!("a `mod {module}` declaration"))
                    } else {
                        None
                    };
                    if let Some(what) = what {
                        offenses.push(Offense {
                            line: token.line,
                            what,
                        });
                    }
                }
                _ => {}
            }
        }
        offenses
    }

    /// One failure line per offense, locating it as `file:line`.
    fn report(file: &str, offenses: &[Offense]) -> Vec<String> {
        offenses
            .iter()
            .map(|o| format!("{file}:{}: {}", o.line, o.what))
            .collect()
    }

    fn repository_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
    }

    /// Every `.rs` file under `dir`, as paths from `root` with `/` separators.
    fn collect_rust_files(root: &Path, dir: &Path, found: &mut Vec<String>) {
        let entries = std::fs::read_dir(dir)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", dir.display()));
        for entry in entries {
            let entry = entry
                .unwrap_or_else(|err| panic!("cannot read an entry of {}: {err}", dir.display()));
            let path = entry.path();
            if path.is_dir() {
                collect_rust_files(root, &path, found);
            } else if path.extension().is_some_and(|ext| ext == "rs")
                && let Ok(relative) = path.strip_prefix(root)
            {
                found.push(relative.to_string_lossy().replace('\\', "/"));
            }
        }
    }

    /// The files a rule covers, relative to the repository root, sorted: its
    /// listed files, and every `.rs` file under each directory it lists.
    ///
    /// Fails when a listed path is missing or a listed directory holds no
    /// source, so a rename updates `RULES` rather than dropping the file out of
    /// the guard.
    fn files_of(rule: &Rule) -> Vec<String> {
        let root = repository_root();
        let mut files = Vec::new();
        for path in rule.paths {
            if let Some(dir) = path.strip_suffix('/') {
                let before = files.len();
                collect_rust_files(root, &root.join(dir), &mut files);
                assert!(
                    files.len() > before,
                    "{path} holds no Rust source. If the directory moved or was renamed, \
                     update RULES in xtask/src/module_import_contract.rs so it stays guarded."
                );
            } else {
                assert!(
                    root.join(path).is_file(),
                    "cannot find {path}. If the module moved or was renamed, update RULES \
                     in xtask/src/module_import_contract.rs so it stays guarded."
                );
                files.push((*path).to_owned());
            }
        }
        files.sort();
        files.dedup();
        files
    }

    fn read(relative: &str) -> String {
        std::fs::read_to_string(repository_root().join(relative))
            .unwrap_or_else(|err| panic!("cannot read {relative}: {err}"))
    }

    #[test]
    fn the_guarded_modules_never_import_what_closes_a_cycle() {
        // Every rule is checked before the test fails, so one run names every
        // broken edge and not only the first rule's.
        let mut messages = Vec::new();
        for rule in RULES {
            let mut failures = Vec::new();
            for relative in files_of(rule) {
                let source = read(&relative);
                for module in rule.forbidden {
                    failures.extend(report(
                        &relative,
                        &module_imports_in_production_code(&source, module),
                    ));
                }
            }
            if !failures.is_empty() {
                messages.push(format!(
                    "these files import {} in non-test code, which closes the cycle {} \
                     again:\n  {}\n{} A forbidden module may be referenced from a \
                     `#[cfg(test)]` item.",
                    rule.forbidden
                        .iter()
                        .map(|module| format!("`{module}`"))
                        .collect::<Vec<_>>()
                        .join(" or "),
                    rule.cycle,
                    failures.join("\n  "),
                    rule.advice,
                ));
            }
        }
        assert!(messages.is_empty(), "{}", messages.join("\n\n"));
    }

    #[test]
    fn the_guard_finds_an_import_in_every_real_guarded_source() {
        // Liveness: the fixtures below prove the scan on small strings; this
        // proves it on each real file a rule covers (the planner, the carrier
        // `command_capture.rs`, `process/bounded.rs`), whose test items and
        // braces it has to get past before it reaches the production code.
        for rule in RULES {
            for relative in files_of(rule) {
                let source = read(&relative);
                for module in rule.forbidden {
                    // Counted against the file's own result, so this stays a
                    // statement about the scanner when the real-tree test above
                    // is red.
                    let baseline = module_imports_in_production_code(&source, module).len();
                    let with_import = format!("use crate::{module};\n{source}");
                    let hits = module_imports_in_production_code(&with_import, module);
                    assert_eq!(hits.len(), baseline + 1, "{relative}: {hits:?}");
                    assert_eq!(hits[0].line, 1, "{relative}: {hits:?}");
                    let at_the_end = format!("{source}\nfn late() {{ crate::{module}::f(); }}\n");
                    let hits = module_imports_in_production_code(&at_the_end, module);
                    assert_eq!(
                        hits.len(),
                        baseline + 1,
                        "{relative}: a call appended after the file's `mod tests` is \
                         production code: {hits:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_listed_directory_is_covered_to_any_depth() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let nested = tmp.path().join("guarded/one/two");
        std::fs::create_dir_all(&nested).expect("create nested directories");
        for file in [
            "guarded/top.rs",
            "guarded/one/mid.rs",
            "guarded/one/two/deep.rs",
        ] {
            std::fs::write(tmp.path().join(file), "").expect("write a source file");
        }
        std::fs::write(nested.join("notes.txt"), "").expect("write a non-source file");

        let mut found = Vec::new();
        collect_rust_files(tmp.path(), &tmp.path().join("guarded"), &mut found);
        found.sort();

        assert_eq!(
            found,
            [
                "guarded/one/mid.rs",
                "guarded/one/two/deep.rs",
                "guarded/top.rs"
            ]
        );
    }

    #[test]
    fn the_runner_rules_cover_the_files_that_hold_the_old_back_edges() {
        // The two imports that made `command_capture`, `process` and `probe_exec`
        // a cycle lived in these files, so a rule that stopped listing them would
        // guard nothing.
        let covered = |name: &str| RULES.iter().flat_map(files_of).any(|file| file == name);
        assert!(covered("crates/rocm-core/src/command_capture.rs"));
        assert!(covered("crates/rocm-core/src/process.rs"));
        assert!(covered("crates/rocm-core/src/process/bounded.rs"));
    }

    #[test]
    fn the_runner_modules_are_matched_by_name_not_by_a_std_path() {
        let forbids = |source: &str, module: &str| {
            !module_imports_in_production_code(source, module).is_empty()
        };
        for (source, module, expected) in [
            ("use crate::process::run_with_timeout;\n", "process", true),
            (
                "use crate::{binary_paths::p, process::run};\n",
                "process",
                true,
            ),
            (
                "use crate::probe_exec::truncate_to_chars;\n",
                "probe_exec",
                true,
            ),
            ("use crate::{probe_exec, host_path};\n", "probe_exec", true),
            (
                "fn f() { crate::probe_exec::which(\"x\"); }\n",
                "probe_exec",
                true,
            ),
            // `std::process` is the standard library's, not this crate's.
            (
                "use std::process::{Command, ExitStatus};\n",
                "process",
                false,
            ),
            (
                "use std::{io, process};\nfn f() { process::exit(1); }\n",
                "process",
                false,
            ),
            ("// use crate::probe_exec::which;\n", "probe_exec", false),
            (
                "/// [`crate::process::run_with_timeout`]\nfn f() {}\n",
                "process",
                false,
            ),
            // The other direction is allowed: `process` may import the carrier.
            (
                "use crate::command_capture::{self, CommandCapture};\n",
                "probe_exec",
                false,
            ),
            ("use crate::process::run_bounded;\n", "probe_exec", false),
        ] {
            assert_eq!(forbids(source, module), expected, "{source:?} / {module}");
        }
    }

    fn lines_of(source: &str) -> Vec<usize> {
        chat_imports_in_production_code(source)
            .iter()
            .map(|o| o.line)
            .collect()
    }

    #[test]
    fn a_plain_use_of_chat_is_reported_with_its_line() {
        let source = "use anyhow::Result;\n\nuse crate::chat;\n";
        let offenses = chat_imports_in_production_code(source);
        assert_eq!(offenses.len(), 1, "{offenses:?}");
        assert_eq!(
            report("apps/rocm/src/freeform_planner.rs", &offenses),
            vec![
                "apps/rocm/src/freeform_planner.rs:3: \
                 a path through `crate::chat` (or `super::`/`self::`)"
                    .to_string()
            ]
        );
    }

    #[test]
    fn every_spelling_of_the_import_is_reported() {
        for (source, line) in [
            ("use crate::chat::any_substring;\n", 1),
            ("use crate::chat as c;\n", 1),
            ("use super::chat::ensure_flag;\n", 1),
            ("use self::chat;\n", 1),
            ("use crate::{Cli, chat, providers};\n", 1),
            ("use crate::{Cli, providers, chat};\n", 1),
            ("use crate::{\n    Cli,\n    chat,\n    providers,\n};\n", 3),
            ("use crate::{chat::any_substring, Cli};\n", 1),
            ("fn f() {\n    let _ = crate::chat::f();\n}\n", 2),
            ("mod chat;\n", 1),
            ("#[cfg(not(test))]\nuse crate::chat;\n", 2),
            // A re-export, and the shape the cycle had before the leaf modules:
            // `chat` in the import group, then bare `chat::f()` calls.
            ("pub use crate::chat::any_substring;\n", 1),
            ("pub(crate) use crate::chat::{A, B};\n", 1),
            (
                "use crate::{Cli, chat, providers};\nfn f() { chat::any_substring(); }\n",
                1,
            ),
        ] {
            assert_eq!(lines_of(source), vec![line], "{source:?}");
        }
    }

    #[test]
    fn a_chat_import_inside_a_test_module_is_allowed() {
        for source in [
            "fn prod() {}\n\n#[cfg(test)]\nmod tests {\n    use crate::chat;\n    use crate::{Cli, chat as c};\n    #[test]\n    fn t() {\n        crate::chat::f();\n    }\n}\n",
            "#[cfg(test)]\n#[allow(dead_code)]\npub(crate) mod helpers {\n    pub fn f() -> bool {\n        crate::chat::f()\n    }\n}\n",
            "#[cfg(test)]\n#[path = \"planner_tests.rs\"]\nmod tests;\n",
        ] {
            assert!(
                chat_imports_in_production_code(source).is_empty(),
                "{source:?}"
            );
        }
    }

    #[test]
    fn production_code_around_a_test_module_is_still_scanned() {
        let source = "use crate::chat::A;\n\
                      #[cfg(test)]\nmod tests {\n    use crate::chat::B;\n}\n\
                      use crate::chat::C;\n\
                      #[cfg(test)]\nmod more {\n    fn f() { crate::chat::D; }\n}\n\
                      fn prod() {\n    crate::chat::E;\n}\n";
        assert_eq!(lines_of(source), vec![1, 6, 12]);
    }

    #[test]
    fn a_test_module_ends_at_its_own_closing_brace_not_at_a_brace_in_a_literal() {
        // The `use` between the two literals is test code and stays exempt: a
        // `}` read out of the first literal would close the item before it.
        let source = "#[cfg(test)]\nmod tests {\n    const S: &str = \"}\";\n    use crate::chat;\n    const T: &str = \"{\";\n}\n\nuse crate::chat;\n";
        assert_eq!(lines_of(source), vec![8]);
    }

    #[test]
    fn mentions_of_chat_that_are_not_imports_are_ignored() {
        for source in [
            "// use crate::chat;\n",
            "/// Moved out of `crate::chat` so the planner never imports it.\n",
            "/* use crate::chat; */\n",
            "const NOTE: &str = \"crate::chat::f\";\n",
            "use crate::rocm_argv::chat_cli_arg_value;\n",
            "use crate::{providers, tool_policy};\nfn f() { chat_tool_call_is_read_only(); }\n",
            "fn f() {\n    let chat = 1;\n    let _ = chat;\n}\n",
            "use crate::providers::chat;\n",
            "use crate::{providers::{chat}, Cli};\n",
            "use crate::{a::{b, chat}};\n",
            "fn f(s: &str) -> bool {\n    s.contains(\"chat\")\n}\n",
        ] {
            assert!(
                chat_imports_in_production_code(source).is_empty(),
                "{source:?}"
            );
        }
    }

    #[test]
    fn a_raw_identifier_spelling_of_chat_is_reported() {
        // `r#chat` names the same module as `chat`, so every form above has a
        // raw twin that must fail the guard too.
        for (source, line) in [
            ("use crate::r#chat;\n", 1),
            ("use crate::{r#chat};\n", 1),
            ("use crate::{Cli, r#chat, providers};\n", 1),
            ("use crate::{Cli, r#chat as c};\n", 1),
            ("use crate::{\n    Cli,\n    r#chat,\n};\n", 3),
            ("use crate::{r#chat::any_substring, Cli};\n", 1),
            ("use super::r#chat::ensure_flag;\n", 1),
            ("use self::r#chat;\n", 1),
            ("mod r#chat;\n", 1),
            ("pub mod r#chat;\n", 1),
            ("fn f() {\n    let _ = crate::r#chat::f();\n}\n", 2),
            ("#[cfg(not(test))]\nuse crate::r#chat;\n", 2),
        ] {
            assert_eq!(lines_of(source), vec![line], "{source:?}");
        }
    }

    #[test]
    fn raw_identifiers_that_are_not_the_chat_module_are_ignored() {
        for source in [
            "use crate::providers::r#chat;\n",
            "use crate::r#chat_cli_arg_value;\n",
            "fn f() {\n    let r#chat = 1;\n    let _ = r#chat;\n}\n",
            "use crate::{providers::{r#chat}, Cli};\n",
            "struct S {\n    r#type: u8,\n}\n",
        ] {
            assert!(
                chat_imports_in_production_code(source).is_empty(),
                "{source:?}"
            );
        }
    }

    #[test]
    fn a_raw_identifier_is_one_token_and_a_raw_keyword_stays_distinct() {
        let names = |source: &str| -> Vec<String> {
            tokenize(source)
                .into_iter()
                .filter_map(|t| match t.tok {
                    Tok::Ident(name) => Some(name),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(names("r#chat"), vec!["chat"]);
        assert_eq!(names("crate::r#chat::f"), vec!["crate", "chat", "f"]);
        // `r#type` is a field or variable called `type`, not the keyword that
        // starts a type alias, so it must not read as one.
        assert_eq!(names("r#type"), vec!["r#type"]);
        assert_eq!(names("r#match r#fn"), vec!["r#match", "r#fn"]);
        // An `r` that is only the start of an ordinary identifier is untouched.
        assert_eq!(names("r rest #[x]"), vec!["r", "rest", "x"]);
    }

    #[test]
    fn a_test_gate_on_anything_but_a_module_exempts_nothing() {
        // Only a `#[cfg(test)] mod` block is exempt. A gate on a `use`, a
        // function, a field, a variant, a parameter or an expression covers
        // nothing the scan skips, so it cannot hide what follows it either:
        // this is the shape that let a comparison `<` inside a gated element
        // swallow the production elements after it when the scan tried to find
        // where each such gate ends. Every line below must still be reported.
        for (source, lines) in [
            ("#[cfg(test)]\nuse crate::chat::any_substring;\n", &[2][..]),
            (
                "#[cfg(test)]\nfn only_in_tests() {\n    crate::chat::f();\n}\n",
                &[3],
            ),
            (
                "struct S {\n    #[cfg(test)]\n    m: crate::chat::T,\n    n: crate::chat::U,\n}\n",
                &[3, 4],
            ),
            (
                "fn f() -> S {\n    S {\n        #[cfg(test)]\n        a: x < 1,\n        b: crate::chat::B,\n    }\n}\n",
                &[5],
            ),
            (
                "fn f(x: u8) {\n    match x {\n        #[cfg(test)]\n        0 => crate::chat::f(),\n        _ => crate::chat::g(),\n    }\n}\n",
                &[4, 5],
            ),
            ("#[cfg(all(test, unix))]\nuse crate::chat;\n", &[2]),
        ] {
            assert_eq!(lines_of(source), lines, "{source:?}");
        }
    }
}
